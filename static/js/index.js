/* TILDE project page — interactive charts, switchers, AutoDAgger state machine, film theater, and scroll polish */

var CONFIG = {
  timing: {
    baseline: 71.8,
    items: [
      { label: "Offline", full: "Offline Distill", sr: 71.8, group: "base" },
      { label: "s_AD−50", full: "s_AD − 50", sr: 75.8, group: "rel" },
      { label: "s_AD−20", full: "s_AD − 20", sr: 79.0, group: "rel" },
      { label: "s_AD", full: "AutoDAgger (s_AD)", sr: 80.8, group: "ours" },
      { label: "s_AD+20", full: "s_AD + 20", sr: 79.2, group: "rel" },
      { label: "s_AD+50", full: "s_AD + 50", sr: 76.2, group: "rel" },
      { label: "Fix 50", full: "Fixed 50", sr: 77.8, group: "fix" },
      { label: "Fix 100", full: "Fixed 100", sr: 73.2, group: "fix" },
      { label: "Fix 200", full: "Fixed 200", sr: 73.8, group: "fix" },
      { label: "Random", full: "Random (0, 520)", sr: 77.2, group: "fix" }
    ]
  }
};

function feature(name, fn) {
  try {
    fn();
  } catch (e) {
    if (window.console) console.warn("index.js: feature \"" + name + "\" skipped — " + (e && e.message ? e.message : e));
  }
}

(function () {
  "use strict";

  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
  var GLYPH = {
    pause: "M4 2.5h3.4v13H4zM10.6 2.5H14v13h-3.4z",
    play: "M5 2.5v13l11-6.5z"
  };

  /* ---------- Scroll Reveal ---------- */
  feature("reveal", function () {
    var rvs = document.querySelectorAll(".rv");
    if ("IntersectionObserver" in window && !reduce.matches) {
      var ro = new IntersectionObserver(function (entries) {
        entries.forEach(function (e) {
          if (e.isIntersecting) {
            e.target.classList.add("in");
            ro.unobserve(e.target);
          }
        });
      }, { rootMargin: "0px 0px -6% 0px" });
      rvs.forEach(function (el) { ro.observe(el); });
    } else {
      rvs.forEach(function (el) { el.classList.add("in"); });
    }
  });

  /* ---------- Floating Nav Explore Menu ---------- */
  feature("explore menu", function () {
    var exBtn = document.getElementById("exploreBtn");
    var exMenu = document.getElementById("exploreMenu");
    if (!exBtn || !exMenu) return;

    function setMenu(open) {
      exMenu.hidden = !open;
      exBtn.setAttribute("aria-expanded", String(open));
    }
    exBtn.addEventListener("click", function (e) {
      e.stopPropagation();
      setMenu(exMenu.hidden);
      if (!exMenu.hidden) {
        var first = exMenu.querySelector("a");
        if (first) first.focus();
      }
    });
    exMenu.addEventListener("click", function (e) {
      if (e.target.closest("a")) setMenu(false);
    });
    document.addEventListener("click", function (e) {
      if (!exMenu.hidden && !e.target.closest(".explore")) setMenu(false);
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && !exMenu.hidden) {
        setMenu(false);
        exBtn.focus();
      }
    });
  });

  /* ---------- Full-Screen Film Player Dialog ---------- */
  feature("film player", function () {
    var film = document.getElementById("film");
    var filmV = document.getElementById("filmV");
    var filmX = document.getElementById("filmX");
    var heroV = document.getElementById("heroDemoVideo");
    if (!film || !filmV || !filmX) return;

    function filmClose() {
      if (film.open) film.close();
    }
    filmV.addEventListener("ended", filmClose);
    film.addEventListener("close", function () {
      filmV.pause();
      filmV.removeAttribute("src");
      filmV.load();
      document.documentElement.style.overflow = "";
    });
    filmX.addEventListener("click", filmClose);
    film.addEventListener("click", function (e) {
      if (e.target === film) filmClose();
    });
    Array.prototype.forEach.call(document.querySelectorAll("[data-film]"), function (trigger) {
      trigger.addEventListener("click", function (e) {
        if (typeof film.showModal !== "function") return;
        e.preventDefault();
        if (heroV && !heroV.paused) heroV.pause();
        film.showModal();
        document.documentElement.style.overflow = "hidden";
        filmV.setAttribute("src", filmV.getAttribute("data-src"));
        var p = filmV.play();
        if (p && p.catch) p.catch(function () {});
        filmX.focus();
      });
    });
  });

  /* ---------- Device Frame Subtle Scroll Scale ---------- */
  feature("device frame", function () {
    var frame = document.getElementById("frame");
    if (!frame) return;
    var fq = false;
    function paintFrame() {
      fq = false;
      if (reduce.matches) {
        frame.style.transform = "none";
        return;
      }
      var r = frame.getBoundingClientRect();
      var vh = window.innerHeight;
      var p = Math.max(0, Math.min(1, (vh - r.top) / (vh * 0.85)));
      frame.style.transform = "scale(" + (0.93 + 0.07 * p).toFixed(4) + ")";
    }
    window.addEventListener("scroll", function () {
      if (!fq) {
        fq = true;
        requestAnimationFrame(paintFrame);
      }
    }, { passive: true });
    window.addEventListener("resize", paintFrame);
    paintFrame();
  });

  /* ---------- Video Switchers (AutoDAgger & Real-World) ---------- */
  feature("video switchers", function () {
    document.querySelectorAll("[data-video-switcher]").forEach(function (switcher) {
      var key = switcher.getAttribute("data-video-switcher");
      var externalControls = document.querySelector('[data-video-controls-for="' + key + '"]');
      var root = externalControls || switcher;
      var tabs = Array.prototype.slice.call(root.querySelectorAll("[data-video-tab]"));
      var videos = Array.prototype.slice.call(switcher.querySelectorAll("[data-video-panel]"));
      var playBtn = switcher.querySelector("[data-switcher-play]");
      var playPath = playBtn ? playBtn.querySelector("path") : null;
      var activeIdx = 0;
      var userWantsPlay = !reduce.matches;
      var inView = false;

      if (!videos.length) return;

      function paintPlayBtn() {
        if (!playBtn || !playPath) return;
        var v = videos[activeIdx];
        var paused = !v || v.paused || v.ended;
        playPath.setAttribute("d", GLYPH[paused ? "play" : "pause"]);
        playBtn.setAttribute("aria-label", paused ? "Play video" : "Pause video");
      }

      function syncPlayback() {
        videos.forEach(function (v, idx) {
          if (idx !== activeIdx) {
            if (!v.paused) v.pause();
            return;
          }
          if (userWantsPlay && inView && !document.hidden) {
            var p = v.play();
            if (p && p.catch) p.catch(function () { paintPlayBtn(); });
          } else if (!v.paused) {
            v.pause();
          }
        });
        paintPlayBtn();
      }

      function selectTab(idx) {
        activeIdx = idx;
        tabs.forEach(function (btn, i) {
          btn.setAttribute("aria-pressed", String(i === idx));
        });
        videos.forEach(function (v, i) {
          var isAct = i === idx;
          v.classList.toggle("is-active", isAct);
          if (!isAct && !v.paused) v.pause();
          if (isAct) {
            try { v.currentTime = 0; } catch (e) {}
          }
        });
        syncPlayback();
      }

      tabs.forEach(function (btn) {
        btn.addEventListener("click", function () {
          selectTab(Number(btn.getAttribute("data-video-tab")));
        });
      });

      if (playBtn) {
        playBtn.addEventListener("click", function () {
          var v = videos[activeIdx];
          userWantsPlay = v.paused || v.ended;
          inView = true;
          syncPlayback();
        });
      }

      videos.forEach(function (v) {
        ["play", "pause", "ended"].forEach(function (ev) {
          v.addEventListener(ev, paintPlayBtn);
        });
      });

      if ("IntersectionObserver" in window) {
        new IntersectionObserver(function (entries) {
          inView = entries[0].isIntersecting;
          syncPlayback();
        }, { threshold: 0.35 }).observe(switcher);
      } else {
        inView = true;
        syncPlayback();
      }
      document.addEventListener("visibilitychange", syncPlayback);
      paintPlayBtn();
    });
  });

  /* ---------- Tabbed Metric Card (Table 4) ---------- */
  feature("tabbed cards", function () {
    document.querySelectorAll("[data-tab-card]").forEach(function (card) {
      var btns = Array.prototype.slice.call(card.querySelectorAll("[data-tab-btn]"));
      var panels = Array.prototype.slice.call(card.querySelectorAll("[data-tab-panel]"));
      btns.forEach(function (btn) {
        btn.addEventListener("click", function () {
          var idx = btn.getAttribute("data-tab-btn");
          btns.forEach(function (b) { b.setAttribute("aria-pressed", String(b === btn)); });
          panels.forEach(function (p) {
            var active = p.getAttribute("data-tab-panel") === idx;
            p.hidden = !active;
            p.classList.toggle("is-active", active);
          });
        });
      });
    });
  });

  /* ---------- SVG Charts (Intervention Timing) ---------- */
  feature("svg charts", function () {
    var NS = "http://www.w3.org/2000/svg";
    var BLUE = "var(--blue)", INK = "var(--ink)", INK2 = "var(--ink2)";

    function E(tag, at, parent) {
      var el = document.createElementNS(NS, tag);
      for (var k in at) if (at[k] != null) el.setAttribute(k, at[k]);
      if (parent) parent.appendChild(el);
      return el;
    }
    function rd(v) { return Math.round(v * 10) / 10; }
    function cr(v) { return Math.round(v - 0.5) + 0.5; }
    function S(d0, d1, r0, r1) {
      return function (v) { return r0 + (v - d0) / (d1 - d0) * (r1 - r0); };
    }
    function txt(g, x, y, s, cls, anchor, col) {
      var t = E("text", { x: rd(x), y: rd(y), "class": cls || null, "text-anchor": anchor || null }, g);
      if (col) t.style.fill = col;
      t.textContent = s;
      return t;
    }
    function seg(g, x1, y1, x2, y2, cls) {
      return E("line", { x1: rd(x1), y1: rd(y1), x2: rd(x2), y2: rd(y2), "class": cls }, g);
    }

    var charts = {};

    /* Intervention Timing bar visual */
    charts.timing = function (g, W, H) {
      var items = CONFIG.timing.items;
      var sm = W < 560;
      var L = sm ? 34 : 42;
      var R = W - (sm ? 6 : 10);
      var T = 24;
      var B = H - (sm ? 54 : 34);
      var yMin = 68, yMax = 83;
      var sy = S(yMin, yMax, B, T);
      var n = items.length;
      var step = (R - L) / n;
      var bw = Math.min(44, step * (sm ? 0.56 : 0.58));

      /* Horizontal guides */
      [70, 75, 80].forEach(function (v) {
        var y = cr(sy(v));
        seg(g, L, y, R, y, "ax");
        var lbl = txt(g, L - 7, y, v + "%", null, "end");
        lbl.setAttribute("dy", ".35em");
        if (sm) lbl.style.fontSize = "10px";
      });

      /* Offline distill dashed reference */
      var by = cr(sy(CONFIG.timing.baseline));
      var baseLine = E("line", { x1: L, x2: R, y1: by, y2: by, "stroke-width": 1.3, "stroke-dasharray": "4 4" }, g);
      baseLine.style.stroke = INK2;

      items.forEach(function (it, i) {
        var cx = L + step * (i + 0.5);
        var x = cx - bw / 2;
        var y = sy(it.sr);
        var h = Math.max(4, B - y);
        var rect = E("rect", { x: rd(x), y: rd(y), width: rd(bw), height: rd(h), rx: sm ? 4 : 6 }, g);
        if (it.group === "ours") rect.style.fill = BLUE;
        else if (it.group === "rel") rect.style.fill = "var(--blue-30)";
        else if (it.group === "base") rect.style.fill = "var(--grey4)";
        else rect.style.fill = "#d8d8df";

        var val = txt(g, cx, y - 6, it.sr.toFixed(1), it.group === "ours" ? "lb" : null, "middle", it.group === "ours" ? BLUE : INK);
        if (sm) val.style.fontSize = it.group === "ours" ? "10.5px" : "9px";

        var lx = cx;
        var ly = B + (sm ? 14 : 18);
        var xLbl = E("text", {
          x: rd(lx),
          y: rd(ly),
          "text-anchor": sm ? "end" : "middle",
          transform: sm ? ("rotate(-40 " + rd(lx) + " " + rd(ly) + ")") : null
        }, g);
        xLbl.style.fill = it.group === "ours" ? INK : INK2;
        if (sm) xLbl.style.fontSize = "10px";
        if (it.group === "ours") xLbl.style.fontWeight = "600";

        if (it.label.indexOf("s_AD") === 0) {
          var rest = it.label.slice(4);
          xLbl.appendChild(document.createTextNode("s"));
          var sub = E("tspan", { dy: "2.5", "font-size": sm ? "7.2" : "8.5" }, xLbl);
          sub.textContent = "AD";
          if (rest) {
            var tail = E("tspan", { dy: "-2.5" }, xLbl);
            tail.textContent = rest;
          }
        } else {
          xLbl.textContent = it.label;
        }
      });
    };

    var slots = Array.prototype.slice.call(document.querySelectorAll(".cx[data-chart]"));
    function render(force) {
      slots.forEach(function (el) {
        var W = el.clientWidth;
        var H = el.clientHeight;
        if (!W || !H || (!force && el._w === W && el._h === H)) return;
        el._w = W;
        el._h = H;
        var svg = el.querySelector("svg");
        if (!svg) svg = E("svg", { "aria-hidden": "true", focusable: "false" }, el);
        while (svg.firstChild) svg.removeChild(svg.firstChild);
        svg.setAttribute("width", W);
        svg.setAttribute("height", H);
        svg.setAttribute("viewBox", "0 0 " + W + " " + H);
        var fn = charts[el.getAttribute("data-chart")];
        if (fn) fn(svg, W, H);
      });
    }
    render(true);
    var rafQ = false;
    window.addEventListener("resize", function () {
      if (!rafQ) {
        rafQ = true;
        requestAnimationFrame(function () {
          rafQ = false;
          render(false);
        });
      }
    });
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(function () { render(true); });
    }
  });

  /* ---------- Interactive AutoDAgger State Machine ---------- */
  feature("autodagger demo", function () {
    document.querySelectorAll("[data-autodagger-demo]").forEach(function (demo) {
      var buttons = Array.prototype.slice.call(demo.querySelectorAll("[data-autodagger-scenario]"));
      var nodes = {};
      demo.querySelectorAll("[data-ad-node]").forEach(function (n) { nodes[n.dataset.adNode] = n; });
      var links = {};
      demo.querySelectorAll("[data-ad-link]").forEach(function (l) { links[l.dataset.adLink] = l; });
      var eventBox = demo.querySelector("[data-ad-event]");
      var eventText = demo.querySelector("[data-ad-event-text]");
      var studentLabel = demo.querySelector("[data-ad-student-label]");
      var monitorLabel = demo.querySelector("[data-ad-monitor-label]");
      var teacherLabel = demo.querySelector("[data-ad-teacher-label]");
      var teacherMonitorLabel = demo.querySelector("[data-ad-teacher-monitor-label]");
      var studentManagerLabel = demo.querySelector("[data-ad-student-manager-label]");
      var teacherManagerLabel = demo.querySelector("[data-ad-teacher-manager-label]");
      var outcomeTitle = demo.querySelector("[data-ad-outcome-title]");
      var outcomeLabel = demo.querySelector("[data-ad-outcome-label]");
      var trajectoryResult = demo.querySelector("[data-ad-trajectory-result]");
      var frameStrip = demo.querySelector("[data-ad-frame-strip]");
      var stage = demo.querySelector(".autodagger-stage");
      var reducedMotion = reduce.matches;
      var scenarioOrder = ["student-success", "teacher-success", "teacher-failure"];
      var timers = [];
      var currentScenario = "teacher-success";
      var inViewport = false;

      var scenarios = {
        "student-success": {
          frames: ["student", "student", "student", "student", "student", "student", "student", "student", "student"],
          result: "Discarded",
          discarded: true,
          finalPhase: {
            event: "Student success · trajectory discarded",
            successEvent: true,
            active: ["studentManager"],
            complete: ["student", "monitor"],
            links: ["student-monitor", "monitor-student-manager", "student-manager-outcome"],
            studentManagerLabel: "Student success",
            outcome: "failure"
          },
          outcomeTitle: "Discard Trajectory",
          outcomeLabel: "No teacher recovery",
          teacherLabel: "Waiting"
        },
        "teacher-success": {
          frames: ["student", "student", "student", "intervention", "teacher", "teacher", "teacher", "teacher", "teacher"],
          result: "Saved for training",
          finalPhase: {
            event: "Teacher success · combined trajectory retained",
            successEvent: true,
            active: ["teacherManager"],
            complete: ["student", "monitor", "studentManager", "teacher", "teacherMonitor"],
            links: ["student-monitor", "monitor-student-manager", "student-manager-teacher", "teacher-teacher-monitor", "teacher-monitor-teacher-manager", "teacher-manager-outcome"],
            studentManagerLabel: "Teacher takeover",
            teacherLabel: "Attempting recovery",
            teacherMonitorLabel: "Tracking execution",
            teacherManagerLabel: "Teacher success",
            outcome: "success"
          },
          outcomeTitle: "Retain Trajectory",
          outcomeLabel: "Student rollout + teacher recovery",
          teacherLabel: "Attempting recovery"
        },
        "teacher-failure": {
          frames: ["student", "student", "student", "intervention", "teacher", "teacher", "teacher", "teacher", "failure"],
          result: "Discarded",
          discarded: true,
          finalPhase: {
            event: "Teacher failure · trajectory discarded",
            alert: true,
            failureDecision: true,
            active: ["teacherManager"],
            complete: ["student", "monitor", "studentManager", "teacher", "teacherMonitor"],
            links: ["student-monitor", "monitor-student-manager", "student-manager-teacher", "teacher-teacher-monitor", "teacher-monitor-teacher-manager", "teacher-manager-outcome"],
            studentManagerLabel: "Teacher takeover",
            teacherLabel: "Attempting recovery",
            teacherMonitorLabel: "Tracking execution",
            teacherManagerLabel: "Teacher failure",
            outcome: "failure"
          },
          outcomeTitle: "Discard Trajectory",
          outcomeLabel: "Teacher recovery unsuccessful",
          teacherLabel: "Attempting recovery"
        }
      };

      function updateConnectorGeometry() {
        if (!stage) return;
        var straightLinkKeys = [
          "student-monitor",
          "monitor-student-manager",
          "student-manager-outcome",
          "teacher-teacher-monitor",
          "teacher-monitor-teacher-manager",
          "teacher-manager-outcome"
        ];
        var specialLinks = [
          links["student-manager-student"],
          links["teacher-manager-teacher"],
          links["student-manager-teacher"]
        ].filter(Boolean);

        if (window.matchMedia("(max-width: 768px)").matches) {
          straightLinkKeys.forEach(function (key) {
            if (!links[key]) return;
            var svg = links[key].querySelector("svg");
            var p = links[key].querySelector("path");
            if (svg) svg.setAttribute("viewBox", "0 0 10 100");
            if (p) p.setAttribute("d", "M 5 0 V 100");
          });
          specialLinks.forEach(function (el) {
            ["left", "right", "top", "bottom", "width", "height"].forEach(function (prop) {
              el.style.removeProperty(prop);
            });
          });
          var tk = links["student-manager-teacher"];
          if (tk) {
            var tkSvg = tk.querySelector("svg");
            var tkPath = tk.querySelector("path");
            if (tkSvg) tkSvg.setAttribute("viewBox", "0 0 10 100");
            if (tkPath) tkPath.setAttribute("d", "M 5 0 V 100");
          }
          return;
        }

        straightLinkKeys.forEach(function (key) {
          if (!links[key]) return;
          var svg = links[key].querySelector("svg");
          var p = links[key].querySelector("path");
          if (svg) svg.setAttribute("viewBox", "0 0 100 10");
          if (p) p.setAttribute("d", "M 0 5 H 100");
        });

        var stageRect = stage.getBoundingClientRect();
        function setBox(el, left, top, width, height) {
          if (!el) return;
          el.style.left = left + "px";
          el.style.right = "auto";
          el.style.top = top + "px";
          el.style.bottom = "auto";
          el.style.width = Math.max(0, width) + "px";
          el.style.height = Math.max(0, height) + "px";
        }
        function centerX(el) {
          var rect = el.getBoundingClientRect();
          return rect.left + rect.width / 2 - stageRect.left;
        }

        var studentRect = nodes.student.getBoundingClientRect();
        var studentManagerRect = nodes.studentManager.getBoundingClientRect();
        var studentX = centerX(nodes.student);
        var studentManagerX = centerX(nodes.studentManager);
        var shortLoopHeight = 26;
        var studentLoop = links["student-manager-student"];
        var studentLoopWidth = studentManagerX - studentX;

        setBox(
          studentLoop,
          studentX,
          demo.dataset.scenario === "student-success"
            ? studentRect.bottom - stageRect.top
            : studentRect.top - stageRect.top - shortLoopHeight,
          studentLoopWidth,
          shortLoopHeight
        );
        if (studentLoop) {
          studentLoop.querySelector("svg").setAttribute("viewBox", "0 0 " + studentLoopWidth + " " + shortLoopHeight);
          studentLoop.querySelector("path").setAttribute(
            "d",
            demo.dataset.scenario === "student-success"
              ? "M " + studentLoopWidth + " 0 V 18 Q " + studentLoopWidth + " " + shortLoopHeight + " " + (studentLoopWidth - 8) + " " + shortLoopHeight + " H 8 Q 0 " + shortLoopHeight + " 0 18 V 0"
              : "M " + studentLoopWidth + " " + shortLoopHeight + " V 8 Q " + studentLoopWidth + " 0 " + (studentLoopWidth - 8) + " 0 H 8 Q 0 0 0 8 V " + shortLoopHeight
          );
        }

        if (nodes.teacher.offsetParent !== null) {
          var teacherRect = nodes.teacher.getBoundingClientRect();
          var teacherX = centerX(nodes.teacher);
          var teacherManagerX = centerX(nodes.teacherManager);
          var teacherLoop = links["teacher-manager-teacher"];
          var teacherLoopWidth = teacherManagerX - teacherX;
          setBox(teacherLoop, teacherX, teacherRect.bottom - stageRect.top, teacherLoopWidth, shortLoopHeight);
          if (teacherLoop) {
            teacherLoop.querySelector("svg").setAttribute("viewBox", "0 0 " + teacherLoopWidth + " " + shortLoopHeight);
            teacherLoop.querySelector("path").setAttribute(
              "d",
              "M " + teacherLoopWidth + " 0 V 18 Q " + teacherLoopWidth + " " + shortLoopHeight + " " + (teacherLoopWidth - 8) + " " + shortLoopHeight + " H 8 Q 0 " + shortLoopHeight + " 0 18 V 0"
            );
          }

          var takeoverLink = links["student-manager-teacher"];
          var takeoverWidth = studentManagerX - teacherX;
          var takeoverHeight = teacherRect.top - studentManagerRect.bottom;
          setBox(takeoverLink, teacherX, studentManagerRect.bottom - stageRect.top, takeoverWidth, takeoverHeight);
          if (takeoverLink) {
            var bendY = takeoverHeight / 2;
            var radius = Math.min(8, takeoverWidth / 4, takeoverHeight / 4);
            takeoverLink.querySelector("svg").setAttribute("viewBox", "0 0 " + takeoverWidth + " " + takeoverHeight);
            takeoverLink.querySelector("[data-ad-takeover-path]").setAttribute(
              "d",
              "M " + takeoverWidth + " 0 V " + (bendY - radius) + " Q " + takeoverWidth + " " + bendY + " " + (takeoverWidth - radius) + " " + bendY + " H " + radius + " Q 0 " + bendY + " 0 " + (bendY + radius) + " V " + takeoverHeight
            );
          }
        }
      }

      function clearTimers() {
        timers.forEach(window.clearTimeout);
        timers = [];
      }

      function resetVisuals() {
        Object.keys(nodes).forEach(function (k) {
          nodes[k].classList.remove("is-active", "is-complete", "is-success", "is-failure", "is-triggered");
        });
        Object.keys(links).forEach(function (k) {
          links[k].classList.remove("is-complete");
        });
        eventBox.classList.remove("is-alert", "is-success");
        nodes.outcome.querySelector(".autodagger-node-icon").textContent = currentScenario === "teacher-success" ? "✓" : "×";
      }

      function renderFrames(scenario) {
        frameStrip.innerHTML = "";
        scenario.frames.forEach(function (kind) {
          var frame = document.createElement("span");
          frame.className = "autodagger-frame is-" + kind;
          frameStrip.appendChild(frame);
        });
      }

      function revealFrame(index) {
        var frames = Array.prototype.slice.call(frameStrip.children);
        frames.forEach(function (f) { f.classList.remove("is-current"); });
        if (frames[index]) frames[index].classList.add("is-visible", "is-current");
      }

      function framePhase(scenario, kind) {
        if (kind === "student") {
          return {
            event: "Monitoring student execution",
            active: ["student", "monitor", "studentManager"],
            links: ["student-monitor", "monitor-student-manager", "student-manager-student"],
            studentManagerLabel: "Continue execution"
          };
        }
        if (kind === "intervention") {
          return {
            event: "Student failure · teacher takeover",
            alert: true,
            failureDecision: true,
            active: ["studentManager"],
            links: ["monitor-student-manager", "student-manager-teacher"],
            studentManagerLabel: "Teacher takeover"
          };
        }
        if (kind === "teacher") {
          return {
            event: "Monitoring teacher recovery",
            active: ["teacher", "teacherMonitor", "teacherManager"],
            links: ["teacher-teacher-monitor", "teacher-monitor-teacher-manager", "teacher-manager-teacher"],
            studentManagerLabel: "Teacher takeover",
            teacherLabel: scenario.teacherLabel,
            teacherMonitorLabel: "Tracking execution",
            teacherManagerLabel: "Continue recovery"
          };
        }
        return {
          event: "Teacher failure",
          alert: true,
          failureDecision: true,
          active: ["teacherManager"],
          links: ["teacher-monitor-teacher-manager"],
          studentManagerLabel: "Teacher takeover",
          teacherLabel: scenario.teacherLabel,
          teacherMonitorLabel: "Tracking execution",
          teacherManagerLabel: "Teacher failure"
        };
      }

      function renderPhase(phase) {
        resetVisuals();
        (phase.active || []).forEach(function (k) { if (nodes[k]) nodes[k].classList.add("is-active"); });
        (phase.complete || []).forEach(function (k) { if (nodes[k]) nodes[k].classList.add("is-complete"); });
        if (phase.failureDecision) {
          (phase.active || []).filter(function (k) { return k.indexOf("Manager") > -1; }).forEach(function (k) {
            if (nodes[k]) nodes[k].classList.add("is-triggered", "has-triggered");
          });
        }
        (phase.links || []).forEach(function (k) { if (links[k]) links[k].classList.add("is-complete"); });
        if ((phase.links || []).indexOf("student-manager-teacher") > -1 && links["student-manager-teacher"]) {
          links["student-manager-teacher"].classList.add("has-appeared");
        }
        if (phase.outcome) {
          var retained = phase.outcome === "success";
          nodes.outcome.classList.add("is-active", retained ? "is-success" : "is-failure");
          nodes.outcome.querySelector(".autodagger-node-icon").textContent = retained ? "✓" : "×";
        }
        var showOutcome = Boolean(phase.outcome);
        nodes.outcome.classList.toggle("is-concealed", !showOutcome);
        if (links["student-manager-outcome"]) links["student-manager-outcome"].classList.toggle("is-concealed", !showOutcome);
        if (links["teacher-manager-outcome"]) links["teacher-manager-outcome"].classList.toggle("is-concealed", !showOutcome);
        eventText.textContent = phase.event;
        eventBox.classList.toggle("is-alert", Boolean(phase.alert));
        eventBox.classList.toggle("is-success", Boolean(phase.successEvent));
        monitorLabel.textContent = "Tracking execution";
        teacherLabel.textContent = phase.teacherLabel || "Waiting";
        teacherMonitorLabel.textContent = phase.teacherMonitorLabel || "Waiting";
        studentManagerLabel.textContent = phase.studentManagerLabel || "Continue execution";
        teacherManagerLabel.textContent = phase.teacherManagerLabel || "Waiting";
      }

      function playScenario(name, userInitiated) {
        clearTimers();
        currentScenario = name;
        var scenario = scenarios[name];
        demo.dataset.scenario = name;
        Object.keys(nodes).forEach(function (k) { nodes[k].classList.remove("has-triggered"); });
        if (links["student-manager-teacher"]) links["student-manager-teacher"].classList.remove("has-appeared");
        requestAnimationFrame(function () { requestAnimationFrame(updateConnectorGeometry); });
        buttons.forEach(function (btn) {
          var active = btn.dataset.autodaggerScenario === name;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", String(active));
        });
        studentLabel.textContent = "Executing task";
        teacherLabel.textContent = "Waiting";
        teacherMonitorLabel.textContent = "Waiting";
        studentManagerLabel.textContent = "Continue execution";
        teacherManagerLabel.textContent = "Waiting";
        outcomeTitle.textContent = scenario.outcomeTitle;
        outcomeLabel.textContent = scenario.outcomeLabel;
        nodes.outcome.classList.add("is-concealed");
        if (links["student-manager-outcome"]) links["student-manager-outcome"].classList.add("is-concealed");
        if (links["teacher-manager-outcome"]) links["teacher-manager-outcome"].classList.add("is-concealed");
        trajectoryResult.textContent = "";
        renderFrames(scenario);

        var stepDuration = 820;
        scenario.frames.forEach(function (kind, idx) {
          var delay = reducedMotion ? 0 : idx * stepDuration;
          timers.push(window.setTimeout(function () {
            renderPhase(framePhase(scenario, kind));
            revealFrame(idx);
          }, delay));
        });

        var finalPhase = scenario.finalPhase;
        var finalDelay = reducedMotion ? 0 : scenario.frames.length * stepDuration;
        var outcomeDelay = reducedMotion ? 0 : 600;
        var summaryDelay = reducedMotion ? 0 : 480;

        timers.push(window.setTimeout(function () {
          renderPhase(Object.assign({}, finalPhase, {
            event: finalPhase.event.split(" · ")[0],
            outcome: undefined,
            complete: [],
            links: []
          }));
        }, finalDelay));

        timers.push(window.setTimeout(function () {
          var retained = finalPhase.outcome === "success";
          renderPhase(Object.assign({}, finalPhase, {
            event: retained ? "Retain trajectory" : "Discard trajectory",
            successEvent: retained,
            alert: !retained,
            complete: [],
            links: (finalPhase.links || []).filter(function (k) { return k.indexOf("-outcome") > -1; })
          }));
          trajectoryResult.textContent = scenario.result;
          frameStrip.querySelectorAll(".autodagger-frame").forEach(function (f) {
            f.classList.remove("is-current");
            if (scenario.discarded) f.classList.add("is-discarded");
          });
        }, finalDelay + outcomeDelay));

        timers.push(window.setTimeout(function () {
          var retained = finalPhase.outcome === "success";
          renderPhase(Object.assign({}, finalPhase, {
            event: retained ? "Retain trajectory" : "Discard trajectory",
            successEvent: retained,
            alert: !retained
          }));
        }, finalDelay + outcomeDelay + summaryDelay));

        if (!reducedMotion && inViewport && !userInitiated) {
          var next = scenarioOrder[(scenarioOrder.indexOf(name) + 1) % scenarioOrder.length];
          timers.push(window.setTimeout(function () { playScenario(next, false); }, finalDelay + outcomeDelay + summaryDelay + 1800));
        }
      }

      buttons.forEach(function (btn) {
        btn.addEventListener("click", function () {
          playScenario(btn.dataset.autodaggerScenario, true);
        });
      });

      if ("ResizeObserver" in window && stage) {
        new ResizeObserver(updateConnectorGeometry).observe(stage);
      } else {
        window.addEventListener("resize", updateConnectorGeometry);
      }

      if ("IntersectionObserver" in window) {
        new IntersectionObserver(function (entries) {
          inViewport = entries[0].isIntersecting;
          if (inViewport) playScenario(currentScenario, false);
          else clearTimers();
        }, { threshold: 0.25 }).observe(demo);
      } else {
        inViewport = true;
        playScenario(currentScenario, false);
      }
    });
  });

  /* ---------- BibTeX Copy ---------- */
  feature("bibtex copy", function () {
    var bibBtn = document.getElementById("bibCopy");
    var bibText = document.getElementById("bibText");
    if (!bibBtn || !bibText) return;
    var timer = 0;

    function done(ok) {
      bibBtn.textContent = ok ? "Copied" : "Select & copy";
      bibBtn.classList.toggle("is-copied", ok);
      clearTimeout(timer);
      timer = setTimeout(function () {
        bibBtn.textContent = "Copy";
        bibBtn.classList.remove("is-copied");
      }, 2000);
    }

    function selectBib() {
      var r = document.createRange();
      r.selectNodeContents(bibText);
      var s = window.getSelection();
      s.removeAllRanges();
      s.addRange(r);
    }

    bibBtn.addEventListener("click", function () {
      var txt = bibText.textContent.trim();
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(txt).then(function () { done(true); }, function () { selectBib(); done(false); });
      } else {
        selectBib();
        done(false);
      }
    });
  });
})();
