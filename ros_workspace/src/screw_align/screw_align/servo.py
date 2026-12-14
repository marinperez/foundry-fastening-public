"""Closed-loop alignment of the bit tip over the tracked target, inside an OPEN external-control session.

Two ways, same input (the screw_tracker's /screw_align/state) and the same safety rules:
  servo_align  (B, default)  continuous: ~10 times a second, nudge the commanded tip toward the goal at a capped
                             speed (IK each step, streamed at 200 Hz). Follows a target that moves.
  step_align   (A, fallback) step and check: wait for a settled measurement, move by 0.9 x the error (max 3 mm),
                             wait, measure again; at most N steps.

Why it does not overshoot with camera delay: the tracker sends an ABSOLUTE goal (where the controller's tip,
screwdriver_frame, has to be: its pose at the image time + the error seen in that image). The loop compares that
with the controller's tip NOW (TF, 200 Hz). Delay only matters if the target moves, and then the tracker's
velocity estimate is used to predict the goal forward (at most MAX_EXTRAP_S).

The mover is duck-typed: screw_tightening.motion.CellMover with an open session (target, _stream, hold_spin, ik,
fk_tool0, tool0_for_tip, tip_now, T_ctrl_tool0, T_ctrl_tip). Nothing here imports screw_tightening.

Safety: the tip height above the target plane is held (the goal is projected onto the plane through the start
tip); the goal must stay inside a box around the start (default 8 mm); the error may not exceed MAX_ERR; the speed is
capped; one IK step may not turn a joint more than MAX_JOINT_STEP; no fresh confident measurement for LOST_HOLD_S
-> hold still; for LOST_ABORT_S -> stop.
"""
import csv
import datetime
import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
from std_msgs.msg import String

LOG_CSV = os.path.expanduser("~/docs/screw_align_log.csv")
LOG_FIELDS = ["time", "run", "method", "step", "dist_mm", "err_x_mm", "err_y_mm", "conf", "track_mode",
              "speed_mm_s", "latency_s", "height_mm", "goal_x", "goal_y", "goal_z", "tip_x", "tip_y", "tip_z", "note"]


@dataclass
class AlignConfig:
    rate_hz: float = 10.0
    gain: float = 1.5               # 1/s: fraction of the error corrected per second (before the speed cap)
    max_speed: float = 0.003        # m/s, tip
    tol: float = 0.0003             # m: aligned when the error stays below this ...
    settle_s: float = 1.0           # ... for this long
    box: float = 0.008              # m: goal must stay this close to the start position (lateral)
    max_err: float = 0.010          # m: never chase a bigger error (something is wrong)
    min_conf: float = 0.35
    lost_hold_s: float = 0.5
    lost_abort_s: float = 3.0
    max_extrap_s: float = 0.3
    max_joint_step: float = math.radians(2.0)
    timeout_s: float = 40.0
    follow: bool = False            # servo: keep following until duration_s, do not stop when aligned
    duration_s: float = 30.0
    step_max: float = 0.003         # A: largest single correction
    step_tries: int = 4             # A: corrections at most


class StateListener:
    """Latest /screw_align/state on the mover's node (callbacks run while the mover streams)."""

    def __init__(self, node, topic="/screw_align/state", kind=None):
        self.node, self.kind = node, kind          # kind: accept only states from a tracker in this mode
        self.expect_target, self.target_tol = None, 0.015   # screw mode: and only for the target we sent
        self.latest, self.rx = None, 0.0
        node.create_subscription(String, topic, self._on, 10)

    def _on(self, msg):
        try:
            self.latest, self.rx = json.loads(msg.data), time.monotonic()
        except ValueError:
            pass

    def fresh(self, cfg, newer_than=None):
        """The latest usable measurement, or None."""
        s = self.latest
        if s is None or time.monotonic() - self.rx > cfg.lost_hold_s or not s.get("ok"):
            return None
        if s.get("conf") is not None and s["conf"] < cfg.min_conf:
            return None
        if self.kind is not None and s.get("kind") != self.kind:
            return None
        if self.expect_target is not None:
            sent = s.get("target_sent")
            if sent is None or np.linalg.norm(np.asarray(sent) - self.expect_target) > 1e-4:
                return None                        # the tracker has not switched to our target yet
            if np.linalg.norm(np.asarray(s["target"]) - self.expect_target) > self.target_tol:
                return None                        # it is following something far from the screw we asked for
        if newer_than is not None and s["stamp"] <= newer_than:
            return None
        return s

    def ros_now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9


class _Log:
    def __init__(self, run, method, path=LOG_CSV):
        self.run, self.method, self.path = run, method, path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.new = not os.path.exists(path)

    def row(self, step, dist, obs, goal, tip, note=""):
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if self.new:
                w.writeheader()
                self.new = False
            vel = np.asarray(obs.get("vel", [0, 0, 0])) if obs else np.zeros(3)
            w.writerow({
                "time": datetime.datetime.now().isoformat(timespec="milliseconds"), "run": self.run,
                "method": self.method, "step": step, "dist_mm": None if dist is None else round(dist * 1000, 3),
                "err_x_mm": obs["err_mm"][0] if obs else "", "err_y_mm": obs["err_mm"][1] if obs else "",
                "conf": obs.get("conf") if obs else "", "track_mode": obs.get("mode") if obs else "",
                "speed_mm_s": round(float(np.linalg.norm(vel)) * 1000, 2),
                "latency_s": obs.get("latency_s") if obs else "", "height_mm": obs.get("height_mm") if obs else "",
                "goal_x": None if goal is None else round(goal[0], 6), "goal_y": None if goal is None else round(goal[1], 6),
                "goal_z": None if goal is None else round(goal[2], 6), "tip_x": round(tip[0], 6), "tip_y": round(tip[1], 6),
                "tip_z": round(tip[2], 6), "note": note})


class _Commanded:
    """The commanded tip in the same model the arm is commanded in (URDF IK + static tool frames).

    Starting it from FK of the commanded joints (not from the controller's measured tip) means the first IK step
    lands where the arm already is, whatever the URDF-vs-controller gap is at this pose."""

    def __init__(self, mover):
        self.mover = mover
        T_tool0 = mover.fk_tool0([list(mover.target)])[0]
        T_tip = T_tool0 @ np.linalg.inv(mover.T_ctrl_tool0) @ mover.T_ctrl_tip
        self.R = T_tip[:3, :3]
        self.p = T_tip[:3, 3].copy()
        self.p0 = self.p.copy()

    def move_to(self, p_new, seconds, cfg):
        q = self.mover.ik(self.mover.tool0_for_tip(p_new, self.R), list(self.mover.target))
        jump = max(abs(a - b) for a, b in zip(q, self.mover.target))
        if jump > cfg.max_joint_step:
            raise RuntimeError(f"[align] one step would turn a joint {math.degrees(jump):.1f} deg; stopping")
        self.mover._stream([0.0, seconds], [list(self.mover.target), q], 0.0, 0.0)
        self.p = np.asarray(p_new, float)


def _goal_and_error(obs, listener, cfg, tip_meas, tip0):
    n = np.asarray(obs["normal"], float)
    goal = np.asarray(obs["goal"], float)
    dt = float(np.clip(listener.ros_now() - obs["stamp"], 0.0, cfg.max_extrap_s))
    goal = goal + np.asarray(obs.get("vel", [0, 0, 0]), float) * dt
    goal = goal - n * float(n @ (goal - tip0))          # hold the start height above the target plane
    d = goal - tip_meas
    d = d - n * float(n @ d)
    return goal, d, n


def servo_align(mover, listener, cfg=AlignConfig(), log=None, run="align"):
    """B: continuous servo. Returns (result, final lateral error in m or None). result: 'aligned', 'followed',
    'lost', 'out of box', 'error too large', 'timeout'."""
    if not mover.session:
        raise RuntimeError("servo_align needs an open external-control session")
    say = log.info if log else print
    rec = _Log(run, "servo" + (" follow" if cfg.follow else ""))
    cmd = _Commanded(mover)
    tip0 = mover.tip_now()[:3, 3]
    dt = 1.0 / cfg.rate_hz
    start = time.monotonic()
    steady, lost_since, step, last_d = 0.0, None, 0, None
    limit = cfg.duration_s if cfg.follow else cfg.timeout_s
    while True:
        if time.monotonic() - start > limit:
            result = "followed" if cfg.follow else "timeout"
            say(f"[align] {result} after {limit:.0f} s")
            return result, last_d
        obs = listener.fresh(cfg)
        tip_meas = mover.tip_now()[:3, 3]
        if obs is None:
            lost_since = lost_since or time.monotonic()
            if time.monotonic() - lost_since > cfg.lost_abort_s:
                say(f"[align] no usable measurement for {cfg.lost_abort_s:.0f} s; stopping (arm holds)")
                rec.row(step, None, None, None, tip_meas, "lost")
                return "lost", last_d
            mover.hold_spin(dt)
            continue
        lost_since = None
        goal, d, n = _goal_and_error(obs, listener, cfg, tip_meas, tip0)
        dist = float(np.linalg.norm(d))
        last_d = dist
        lateral_from_start = goal - tip0 - n * float(n @ (goal - tip0))
        if np.linalg.norm(lateral_from_start) > cfg.box:
            say(f"[align] target is {np.linalg.norm(lateral_from_start) * 1000:.1f} mm from the start "
                f"(box {cfg.box * 1000:.0f} mm); stopping (arm holds)")
            rec.row(step, dist, obs, goal, tip_meas, "out of box")
            return "out of box", dist
        if dist > cfg.max_err:
            say(f"[align] error {dist * 1000:.1f} mm is more than {cfg.max_err * 1000:.0f} mm; stopping")
            rec.row(step, dist, obs, goal, tip_meas, "error too large")
            return "error too large", dist
        rec.row(step, dist, obs, goal, tip_meas)
        if dist < cfg.tol:
            steady += dt
            if steady >= cfg.settle_s and not cfg.follow:
                say(f"[align] aligned: error {dist * 1000:.2f} mm for {cfg.settle_s:.1f} s ({step} steps, "
                    f"{time.monotonic() - start:.1f} s)")
                return "aligned", dist
        else:
            steady = 0.0
        # P on the error + the target's own velocity as feed-forward (no steady lag behind a moving target)
        v_t = np.asarray(obs.get("vel", [0, 0, 0]), float)
        v_t = v_t - n * float(n @ v_t)
        delta = (cfg.gain * d + v_t) * dt
        cap = cfg.max_speed * dt
        if np.linalg.norm(delta) > cap:
            delta *= cap / np.linalg.norm(delta)
        if dist < 0.5 * cfg.tol and np.linalg.norm(v_t) < 1e-4:
            delta[:] = 0.0                   # dead band on a still target: do not dither on camera noise
        if step % 10 == 0:
            say(f"[align] error {dist * 1000:.2f} mm ({obs['mode']}, conf {obs.get('conf')}, "
                f"target speed {np.linalg.norm(obs.get('vel', [0, 0, 0])) * 1000:.1f} mm/s)")
        if np.any(delta):
            cmd.move_to(cmd.p + delta, dt, cfg)
        else:
            mover.hold_spin(dt)
        step += 1


def step_align(mover, listener, cfg=AlignConfig(), log=None, run="align"):
    """A: step and check. Returns (result, final lateral error in m or None)."""
    if not mover.session:
        raise RuntimeError("step_align needs an open external-control session")
    say = log.info if log else print
    rec = _Log(run, "step")
    cmd = _Commanded(mover)
    tip0 = mover.tip_now()[:3, 3]
    after = listener.ros_now()
    for k in range(cfg.step_tries + 1):
        goals = []
        give_up = time.monotonic() + cfg.lost_abort_s + 1.0
        while len(goals) < 5 and time.monotonic() < give_up:       # 5 fresh measurements after the arm stopped
            mover.hold_spin(0.05)
            obs = listener.fresh(cfg, newer_than=after)
            if obs is not None:
                after = obs["stamp"]
                goals.append(obs)
        tip_meas = mover.tip_now()[:3, 3]
        if len(goals) < 3:
            say("[align] the camera lost the target; stopping (arm holds)")
            rec.row(k, None, None, None, tip_meas, "lost")
            return "lost", None
        g = np.median([np.asarray(o["goal"]) for o in goals], axis=0)
        obs = dict(goals[-1], goal=g.tolist(), vel=[0.0, 0.0, 0.0])
        goal, d, n = _goal_and_error(obs, listener, cfg, tip_meas, tip0)
        dist = float(np.linalg.norm(d))
        rec.row(k, dist, obs, goal, tip_meas)
        say(f"[align] step {k}: error {dist * 1000:.2f} mm")
        if dist < cfg.tol:
            return "aligned", dist
        if k == cfg.step_tries:
            return "not converged", dist
        if dist > cfg.max_err or np.linalg.norm(goal - tip0 - n * float(n @ (goal - tip0))) > cfg.box:
            return ("error too large" if dist > cfg.max_err else "out of box"), dist
        move = 0.9 * d
        if np.linalg.norm(move) > cfg.step_max:
            move *= cfg.step_max / np.linalg.norm(move)
        steps = max(1, int(math.ceil(np.linalg.norm(move) / (cfg.max_speed / cfg.rate_hz))))
        start = cmd.p.copy()
        for i in range(1, steps + 1):                               # straight line at the capped speed
            cmd.move_to(start + move * i / steps, 1.0 / cfg.rate_hz, cfg)
        mover.hold_spin(0.4)                                        # settle before measuring again
        after = listener.ros_now()
    return "not converged", None
