<div align="center">
  <h1>TILDE: Teacher-in-the-Loop Distillation from Embodied Foundation Models</h1>
  <p align="center">
    <strong><a href="https://innovator-zero.github.io/">Yuxiang Lu</a><sup>*</sup></strong>
    &nbsp;&nbsp;
    <strong><a href="https://www.linkedin.com/in/yantong-liu-10aa7734b/">Yantong Liu</a><sup>*</sup></strong>
    &nbsp;&nbsp;
    <strong><a href="https://scholar.google.com/citations?user=aoqtBAsAAAAJ&amp;hl=en">Jinghua Hou</a></strong>
    &nbsp;&nbsp;
    <strong><a href="https://www.linkedin.com/in/xueli-sun-69b9182b6/">Xueli Sun</a></strong>
    <br>
    <strong><a href="https://hanruihua.github.io/">Ruihua Han</a></strong>
    &nbsp;&nbsp;
    <strong><a href="https://happinesslz.github.io/">Zhe Liu</a></strong>
    &nbsp;&nbsp;
    <strong><a href="https://i.cs.hku.hk/~hszhao/">Hengshuang Zhao</a></strong>
  </p>

  <p align="center">
    The University of Hong Kong
    <br>
    <sup>*</sup> Equal contribution
  </p>

  <p align="center">
    <a href="https://arxiv.org/abs/2610.25376"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2610.25376-b31b1b.svg"></a>
    <a href="https://hku-sail.github.io/TILDE/"><img alt="Project Page" src="https://img.shields.io/badge/Project_Page-82B366.svg"></a>
  </p>
</div>

## TL;DR

Can we transfer the capabilities of pretrained embodied foundation models without repeating expensive action pretraining? **TILDE** addresses this challenge by distilling teacher knowledge across **demonstrations, student-induced rollouts, and teacher-executed recovery trajectories**. At its core, **AutoDAgger enables autonomous data collection** by monitoring student execution and triggering teacher intervention, efficiently gathering recovery experience without human monitoring or manual control.

[▶ Watch the demo video](https://hku-sail.github.io/TILDE/static/videos/Demo.mp4)

## 📰 News

- **Dec 29 2026**: Code released.
- **Oct 20 2026**: Paper released.

## ✨ Abstract

Large-scale action pretraining equips Embodied Foundation Models (EFMs) with strong manipulation capabilities, including generalization and closed-loop robustness, but requires substantial robot data and computation. We introduce **TILDE** (**T**eacher-**I**n-the-**L**oop **D**istillation from **E**FMs), a framework that transfers these capabilities to student policies without robot action pretraining. TILDE combines teacher supervision at student-visited states with learning from teacher-executed recovery trajectories, complementing offline human demonstrations. This exposes the student to both corrective action targets and the subsequent states reached during teacher recovery. To collect this experience, we propose **AutoDAgger**, an autonomous data aggregation pipeline that uses a robotic reward model to monitor task progress and an execution manager to trigger teacher takeover. By automating monitoring and intervention, AutoDAgger improves collection throughput while reducing reliance on human oversight and teleoperation. Experiments on real-world manipulation tasks and LIBERO benchmark demonstrate significantly improved student performance and effective cross-architecture transfer.

## ⚙️ Setup

> This guide uses AgileX Piper arms to illustrate a real-world robot setup. Both the teacher and the student use the JAX implementation of $\pi_{0.5}$.

```bash
git clone --recurse-submodules https://github.com/hku-sail/TILDE.git

# Or if you already cloned the repo:
git submodule update --init --recursive
```

Use a separate Python environment for each of the four components.

| Environment      | Purpose               | Setup                                                                                                                                                    |
| ---------------- | --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| openpi (uv)      | Training, inference   | Follow the [installation guide](openpi/README.md#installation).                                                                                          |
| piperaio (conda) | AutoDAgger collection | Follow the [installation guide](https://github.com/innovator-zero/piper-aio#installation), then install the client from `openpi/packages/openpi-client`. |
| robometer (uv)   | AutoDAgger collection | Follow the [installation guide](https://github.com/robometer/robometer#install-main-env).                                                                |
| lerobot (conda)  | Data conversion       | Use the [conversion environment](https://github.com/innovator-zero/piper-aio#create-python-environments) in `piper-aio/lerobot/`.                        |

Set `HF_LEROBOT_HOME` to the directory where you want to store your LeRobot datasets. Export the same value in every shell you use for data conversion or `openpi` training.

```bash
export HF_LEROBOT_HOME=/path/to/lerobot_datasets
```

## 🚀 Usage

### Prepare human demonstrations

[Collect teleoperated demonstrations](https://github.com/innovator-zero/piper-aio#collect-data) and [convert them to LeRobot v2.1](https://github.com/innovator-zero/piper-aio#convert-data-to-lerobot). The commands below use `task_demo` as the dataset ID. Save the dataset in `$HF_LEROBOT_HOME/task_demo` with `collect="teleop"`. Use the same task instruction across all datasets.

### Train the initial policies

Train the teacher by fine-tuning pretrained $\pi_{0.5}$. Initialize the student with weights from the PaliGemma VLM. Set `repo_id="task_demo"` for both training configurations in [config.py](openpi/src/openpi/training/config.py).

| Policy          | Configuration     | Initial weights        |
| --------------- | ----------------- | ---------------------- |
| Teacher         | `pi05_agilex`     | Pretrained $\pi_{0.5}$ |
| Initial student | `pi05_vlm_agilex` | PaliGemma              |

**The teacher and student share the same normalization statistics.** In `pi05_agilex`, `pi05_vlm_agilex`, and `pi05_tilde_agilex`, set `data.assets.asset_id` to the same task name (`task_name`). Use `pi05_agilex` to compute the statistics once from the demonstrations, then share them through symbolic links.

```bash
cd openpi
uv run scripts/compute_norm_stats.py --config-name pi05_agilex # Output: openpi/assets/pi05_agilex/task_name

cd assets
ln -s pi05_agilex pi05_vlm_agilex
ln -s pi05_agilex pi05_tilde_agilex
```

Then train both policies.

```bash
cd openpi
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_agilex --exp-name=teacher
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_vlm_agilex --exp-name=student
```

### Collect AutoDAgger data

Run the student, teacher, and Robometer in separate terminals. The examples use three GPUs on one Linux host. Adjust the GPU IDs and ports for your setup. For remote services, use SSH tunnels or a trusted private network and set the addresses in `piper-aio/autodagger/config.json`.

#### Start the student and teacher

Serve each policy with the configuration used to train it. Set `--policy.dir` to a checkpoint step directory containing `params/` and `assets/`, such as `checkpoints/pi05_agilex/teacher/40000`.

```bash
# Terminal 1
cd openpi
CUDA_VISIBLE_DEVICES=0 uv run scripts/serve_policy.py --port=8000 policy:checkpoint \
  --policy.config=pi05_vlm_agilex --policy.dir=/path/to/student/step
```

```bash
# Terminal 2
cd openpi
CUDA_VISIBLE_DEVICES=1 uv run scripts/serve_policy.py --port=8001 policy:checkpoint \
  --policy.config=pi05_agilex --policy.dir=/path/to/teacher/step
```

#### Start the Robometer server

```bash
# Terminal 3
cd robometer
CUDA_VISIBLE_DEVICES=2 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  uv run robometer/evals/eval_server.py \
  model_path=robometer/Robometer-4B server_url=127.0.0.1 server_port=8002 \
  num_gpus=1 max_workers=1
```

#### Prepare the collector

Define your task in `piper-aio/inference/task_configs.yaml` by specifying its `language_instruction`, initial poses (`left0` and `right0`), and gripper rules. In `piper-aio/autodagger/config.json`, set `task` to the same task name, add a matching entry under `profiles`, and configure the service addresses. Use `--config PATH` to select a different JSON file.

| Setting                                               | Default or purpose                                                                             |
| ----------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `student.host` and `student.port`                     | Student WebSocket server at `127.0.0.1:8000`                                                   |
| `teacher.host` and `teacher.port`                     | Teacher WebSocket server at `127.0.0.1:8001`                                                   |
| `robometer.host` and `robometer.port`                 | HTTP scoring server at `127.0.0.1:8002`                                                        |
| `profiles.<task>.output`                              | HDF5 data output directory.                                                                    |
| `student.dashboard_port` and `teacher.dashboard_port` | Local dashboards on ports `8080` and `8081`. Set either port to `0` to disable that dashboard. |

#### Record recoveries

Activate the Piper environment, source the ROS workspaces, and start the [three cameras](https://github.com/innovator-zero/piper-aio#start-cameras) and [follower arms in mode 1](https://github.com/innovator-zero/piper-aio#start-arms).

> [!WARNING]
> Before launching the collector, follow the safety instructions, verify that the emergency stop works, and clear both workspaces. Check the paths to `left0` and `right0`, including during resets.

```bash
# Terminal 4
cd piper-aio
conda activate piperaio
python autodagger/collect.py
```

After warm-up, press **Enter** to begin the episode. The student acts first. If it stalls, the collector holds the arms in place, clears the action queue, and hands control to the teacher. The teacher starts with a fresh scoring history, and the recording retains the student’s actions.

Watch the [student](http://127.0.0.1:8080/) and [teacher](http://127.0.0.1:8081/) dashboards on the collector host. Press **Space** to pause. Then press `c` to continue, `r` to discard and reset, or `q` to discard and quit.

| Outcome                                                                                    | Recording                 |
| ------------------------------------------------------------------------------------------ | ------------------------- |
| The student succeeds on its own                                                            | Discarded                 |
| The student stalls and the teacher succeeds                                                | Saved as `episode_N.hdf5` |
| The teacher stalls, the step limit is reached, or the operator resets or quits mid-attempt | Discarded                 |

<details>
<summary>Monitoring thresholds and control timing</summary>

The settings below use dotted paths from [config.json](https://github.com/innovator-zero/piper-aio/blob/main/autodagger/config.json). All durations and intervals are in seconds.

The collector samples up to `monitor.max_frames` (default: 8) frames uniformly from the active policy’s history. The frames come from the camera specified by `monitor.camera` (default: cam_high). It waits at least `monitor.monitor_interval` (default: 1.0) between requests to Robometer and keeps only the most recent pending request. It checks for results every `collection.robometer_poll_interval` (default: 0.05). Each request times out after `monitor.timeout` (default: 120.0).

- **Progress.** The stall timer starts with the first score. It resets when progress exceeds the previous best by more than `monitor.progress_epsilon` (default: 0.05) or the success probability exceeds `monitor.success_threshold` (default: 0.5).
- **Stall.** If the latest success probability is at or below `monitor.success_threshold`, the collector flags a stall when the timer reaches `student.failure_timeout` (default: 8) for the student or `teacher.failure_timeout` (default: 14) for the teacher.
- **Success.** Consecutive scores above `monitor.success_threshold` (default: 0.5) must span at least `student.success_duration` (default: 5) for the student or `teacher.success_duration` (default: 5) for the teacher. Repeated checks of the same score do not count. A score at or below the threshold, a dashboard reset, or a policy change restarts the window.

Both the teacher and the student use asynchronous ensemble inference. See [piper-aio](https://github.com/innovator-zero/piper-aio#asynchronous-ensemble-inference) for details on configuring `chunk_size`, `exec_horizon`, `delay`, and `min_smooth_steps`.

</details>

<details>
<summary>HDF5 recording format</summary>

Each file contains one episode with `T` recorded steps. Robometer scores remain in memory.

| HDF5 path                                                        | Shape and type                | Contents                                                         |
| ---------------------------------------------------------------- | ----------------------------- | ---------------------------------------------------------------- |
| `/observations/images/{cam_high,cam_left_wrist,cam_right_wrist}` | Each `(T, 480, 640, 3)` uint8 | Head and wrist RGB images                                        |
| `/observations/qpos`                                             | `(T, 14)` float32             | Joint and gripper positions, left arm first                      |
| `/observations/eef_pose`                                         | `(T, 14)` float32             | End-effector poses and gripper positions, left arm first         |
| `/action`                                                        | `(T, 14)` float32             | Commands sent to the arms                                        |
| `/collect`                                                       | `(T,)` UTF-8 strings          | `rollout` for student actions and `teacher` for recovery actions |

</details>

#### Convert to LeRobot

If `profiles.<task>.output` is `/path/to/data/task_autodagger`, pass the parent directory (`/path/to/data`) to `--src_path` and the folder name (`task_autodagger`) to `--repo_ids`. Use the `language_instruction` from your task configuration in place of `<task instruction>`. The converter writes a new LeRobot v2.1 dataset to `$HF_LEROBOT_HOME/task_autodagger` at 30 FPS.

```bash
cd piper-aio
conda activate lerobot
python convert_data/convert_to_lerobot.py \
  --src_path "/path/to/data" --repo_ids task_autodagger \
  --tgt_path "$HF_LEROBOT_HOME" --save_repoid task_autodagger \
  --instruction "<task instruction>"
```

### Distill the student

Edit the `pi05_tilde_agilex` configuration in [config.py](openpi/src/openpi/training/config.py).

| Field                               | Example                            |
| ----------------------------------- | ---------------------------------- |
| `data.repo_id`                      | `["task_demo", "task_autodagger"]` |
| `distill_config.teacher_checkpoint` | `"/path/to/teacher/step/params"`   |
| `data.base_config.collect_labels`   | `("teleop", "rollout", "teacher")` |

The trainer initializes a new student with PaliGemma weights and feeds the same normalized batch to both the student and the frozen teacher.

The defaults are `batch_size=128` and `fsdp_devices=2`. Choose a batch size divisible by the number of visible GPUs. The number of GPUs must also be a multiple of `fsdp_devices`. For single-GPU training, set `fsdp_devices=1` and adjust the batch size so that both models and the student’s optimizer fit in GPU memory.

```bash
cd openpi
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train_distill.py pi05_tilde_agilex --exp-name=tilde
```

Check the logs for the path to the shared normalization statistics, teacher initialization, `flow_loss`, `gt_loss`, and `rollout_fraction`. By default, the loader shuffles all eligible frames together, so larger datasets contribute more samples. To control the mix, set `dataset_weights` in `LeRobotAgilexDataConfig` so that the weights follow the order of the datasets listed in `repo_id`.

## 📖 Citation

```bibtex
@article{lu2026tilde,
  title={TILDE: Teacher-in-the-Loop Distillation from Embodied Foundation Models},
  author={Yuxiang Lu and Yantong Liu and Jinghua Hou and Xueli Sun and Ruihua Han and Zhe Liu and Hengshuang Zhao},
  year={2026},
  journal={arXiv preprint arXiv:2610.25376},
}
```

## 🙏 Acknowledgements

We thank the contributors to the following projects for their work.

- [openpi](https://github.com/Physical-Intelligence/openpi)
- [piper-aio](https://github.com/innovator-zero/piper-aio)
- [robometer](https://github.com/robometer/robometer)
