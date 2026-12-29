import dataclasses
import functools
import logging
import platform
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import jax
import jax.numpy as jnp
import optax
import tqdm_loggable.auto as tqdm
import wandb

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.initialization as initialization
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders


def init_logging():
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        logging.basicConfig()
    logger.handlers[0].setFormatter(formatter)


def init_teacher(
    config: _config.TrainConfig, mesh: jax.sharding.Mesh
) -> tuple[nnx.GraphDef, nnx.State, Any]:
    """Load teacher model from checkpoint. Returns (graphdef, params, sharding)."""
    assert config.distill_config is not None, "distill_config must be set to use distillation training"

    rng = jax.random.key(0)

    def make_teacher_state():
        m = config.model.create(rng)
        m.eval()
        return nnx.state(m)

    teacher_params_shape = jax.eval_shape(make_teacher_state)
    teacher_sharding = sharding.fsdp_sharding(teacher_params_shape, mesh)

    loader = _weight_loaders.CheckpointWeightLoader(config.distill_config.teacher_checkpoint)
    loaded = initialization.load_weights_and_validate(loader, teacher_params_shape.to_pure_dict())

    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    teacher_params = jax.jit(make_teacher_state, out_shardings=teacher_sharding)()

    def replace_params(params, loaded_dict):
        params.replace_by_pure_dict(loaded_dict)
        return params

    teacher_params = jax.jit(
        replace_params,
        in_shardings=(teacher_sharding, replicated),
        out_shardings=teacher_sharding,
        donate_argnums=(0,),
    )(teacher_params, loaded)

    m = config.model.create(rng)
    m.eval()
    teacher_def = nnx.graphdef(m)

    return teacher_def, teacher_params, teacher_sharding


@at.typecheck
def distill_train_step(
    config: _config.TrainConfig,
    teacher_def: nnx.GraphDef,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions, at.Bool[at.Array, " b"]],
    teacher_params: nnx.State,
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    teacher = nnx.merge(teacher_def, jax.lax.stop_gradient(teacher_params))
    teacher.eval()

    @at.typecheck
    def loss_fn(
        model: _model.BaseModel,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
        gt_mask: at.Bool[at.Array, " b"],
    ):
        dc = config.distill_config
        return model.compute_distill_loss(
            rng,
            observation,
            actions,
            teacher,
            gt_mask=gt_mask,
            vit_weight=dc.vit_weight,
            llm_weight=dc.llm_weight,
            flow_weight=dc.flow_weight,
            gt_weight=dc.gt_weight,
            train=True,
        )

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions, gt_mask = batch

    diff_state = nnx.DiffState(0, config.trainable_filter)
    (loss, loss_dict), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(
        model, train_rng, observation, actions, gt_mask
    )

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new,
                state.ema_params,
                new_params,
            ),
        )

    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    info = {
        "loss": loss,
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
        **loss_dict,
    }
    return new_state, info


def main(config: _config.TrainConfig):
    init_logging()
    logging.info(f"Running on: {platform.node()}")

    assert config.distill_config is not None, "distill_config must be set in TrainConfig for distillation training"

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )

    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    with checkpoint_manager:
        initialization.init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

        data_loader = _data_loader.create_data_loader(
            config,
            sharding=data_sharding,
            shuffle=True,
            include_distill_metadata=True,
        )
        data_iter = iter(data_loader)
        batch = next(data_iter)
        logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

        with sharding.set_mesh(mesh):
            teacher_def, teacher_params, teacher_sharding = init_teacher(config, mesh)
        logging.info("Loaded teacher model from checkpoint")

        train_state, train_state_sharding = initialization.init_train_state(config, init_rng, mesh, resume=resuming)
        jax.block_until_ready(train_state)
        logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}")

        if resuming:
            train_state = _checkpoints.restore_state(
                checkpoint_manager,
                train_state,
                data_loader,
            )

        pdistill_step = jax.jit(
            functools.partial(distill_train_step, config, teacher_def),
            in_shardings=(replicated_sharding, train_state_sharding, data_sharding, teacher_sharding),
            out_shardings=(train_state_sharding, replicated_sharding),
            donate_argnums=(1,),
        )

        start_step = int(train_state.step)
        pbar = tqdm.tqdm(
            range(start_step, config.num_train_steps),
            initial=start_step,
            total=config.num_train_steps,
            dynamic_ncols=True,
        )

        infos = []
        for step in pbar:
            with sharding.set_mesh(mesh):
                train_state, info = pdistill_step(train_rng, train_state, batch, teacher_params)
            infos.append(info)
            if step % config.log_interval == 0:
                stacked_infos = common_utils.stack_forest(infos)
                reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
                info_str = ", ".join(f"{k}={float(v):.4f}" for k, v in reduced_info.items())
                pbar.write(f"Step {step}: {info_str}")
                wandb.log(reduced_info, step=step)
                infos = []
            batch = next(data_iter)

            if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
                _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)

        logging.info("Waiting for checkpoint manager to finish")
        checkpoint_manager.wait_until_finished()


if __name__ == "__main__":
    main(_config.cli())
