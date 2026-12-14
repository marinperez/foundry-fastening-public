"""Closed-loop test of servo_align / step_align against a simulated arm + tracker (no ROS, no robot).

The simulation has the things that make the real loop hard: the real tip is 2 mm away from where the controller's
model says (hand-eye / tip errors), the URDF model differs from the controller by a gap, the arm lags its command,
the camera is 0.15 s late and noisy. Run: /usr/bin/python3 test/test_servo_sim.py   (takes ~40 s, real time)
"""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from screw_align.servo import AlignConfig, servo_align, step_align  # noqa: E402
import screw_align.servo as servo_mod  # noqa: E402

servo_mod.LOG_CSV = "/tmp/screw_align_sim_log.csv"
HIDDEN = np.array([0.0012, -0.0016, 0.0])     # real tip = controller tip + this (camera sees the real one)
GAP = np.array([0.003, 0.002, 0.0])           # controller tip = URDF-model tip + this
LATENCY, NOISE, TAU = 0.15, 0.00008, 0.04


def T_of(p):
    T = np.eye(4); T[:3, 3] = p
    return T


class Sim:
    def __init__(self, target_fn, start_tip):
        self.target_fn = target_fn
        self.cmd = np.asarray(start_tip, float) - GAP          # model coords
        self.act = self.cmd.copy()
        self.hist = []                                          # (t, controller tip, target)
        self.obs = None
        self.next_obs = 0.0
        self.tracking = True
        self.rng = np.random.default_rng(0)
        self.t0 = time.monotonic()

    def now(self):
        return time.monotonic() - self.t0

    def advance(self, seconds, cmd_from=None, cmd_to=None):
        end = time.monotonic() + seconds
        start = time.monotonic()
        while time.monotonic() < end:
            time.sleep(0.005)
            f = min(1.0, (time.monotonic() - start) / max(seconds, 1e-6))
            if cmd_from is not None:
                self.cmd = cmd_from + f * (cmd_to - cmd_from)
            self.act += (self.cmd - self.act) * min(1.0, 0.005 / TAU)
            t = self.now()
            self.hist.append((t, self.act + GAP, self.target_fn(t)))
            if t >= self.next_obs:
                self.next_obs = t + 1 / 15
                self.make_obs(t - LATENCY)

    def make_obs(self, t_img):
        if not self.tracking or not self.hist or self.hist[0][0] > t_img:
            return
        _, ctrl, tgt = min(self.hist, key=lambda h: abs(h[0] - t_img))
        real = ctrl + HIDDEN
        err = tgt - real + self.rng.normal(0, NOISE, 3) * [1, 1, 0]
        err[2] = 0.0
        vel = (self.target_fn(t_img + 0.05) - self.target_fn(t_img - 0.05)) / 0.1
        self.obs = {"ok": True, "conf": 0.6, "stamp": t_img, "normal": [0, 0, 1.0], "goal": (ctrl + err).tolist(),
                    "vel": vel.tolist(), "err_mm": [err[0] * 1000, err[1] * 1000], "mode": "sim",
                    "latency_s": LATENCY, "height_mm": 20.0, "rx": time.monotonic()}

    def real_error(self):
        t = self.now()
        e = self.target_fn(t) - (self.act + GAP + HIDDEN)
        return float(np.hypot(e[0], e[1]))


class FakeListener:
    def __init__(self, sim):
        self.sim = sim

    def fresh(self, cfg, newer_than=None):
        o = self.sim.obs
        if o is None or time.monotonic() - o["rx"] > cfg.lost_hold_s:
            return None
        if newer_than is not None and o["stamp"] <= newer_than:
            return None
        return o

    def ros_now(self):
        return self.sim.now()


class FakeMover:
    session = True
    T_ctrl_tool0 = np.eye(4)
    T_ctrl_tip = np.eye(4)

    def __init__(self, sim):
        self.sim = sim

    @property
    def target(self):
        return list(self.sim.cmd) + [0.0, 0.0, 0.0]

    def fk_tool0(self, qs):
        return [T_of(q[:3]) for q in qs]

    def tool0_for_tip(self, p, R):
        return T_of(p)

    def ik(self, T, seed):
        return list(T[:3, 3]) + [0.0, 0.0, 0.0]

    def _stream(self, times, positions, lead, tail):
        self.sim.advance(times[-1], np.array(positions[0][:3]), np.array(positions[-1][:3]))

    def hold_spin(self, s):
        self.sim.advance(s)

    def tip_now(self):
        return T_of(self.sim.act + GAP)


def run(name, method, target_fn, start_tip, cfg, expect, max_err=None, tracking_off_at=None):
    sim = Sim(target_fn, start_tip)
    sim.advance(0.4)
    mover, lst = FakeMover(sim), FakeListener(sim)
    if tracking_off_at is not None:
        import threading
        threading.Timer(tracking_off_at, lambda: setattr(sim, "tracking", False)).start()
    t = time.monotonic()
    res, err = (servo_align if method == "servo" else step_align)(mover, lst, cfg, None, name)
    real = sim.real_error()
    print(f"  -> {name}: {res}, loop error {None if err is None else round(err * 1000, 2)} mm, REAL error "
          f"{real * 1000:.2f} mm, {time.monotonic() - t:.1f} s")
    assert res == expect, f"{name}: expected {expect}, got {res}"
    if max_err is not None:
        assert real < max_err, f"{name}: real error {real * 1000:.2f} mm"
    return sim


def main():
    tip = np.array([0.45, -0.05, 0.075])
    still = lambda t: tip + np.array([0.0025, 0.0015, -0.02])          # 2.9 mm away, 20 mm below
    print("B servo, still target 2.9 mm away (+2 mm hidden tip error, 0.15 s camera delay):")
    run("servo still", "servo", still, tip, AlignConfig(), "aligned", max_err=0.0003)
    print("A step, same:")
    run("step still", "step", still, tip, AlignConfig(), "aligned", max_err=0.0004)

    print("B servo --follow, target slides 3 mm/s for 3 s then stops:")
    slide = lambda t: tip + np.array([0.002 + 0.003 * float(np.clip(t - 2.0, 0, 3.0)), 0.001, -0.02])
    sim = run("servo follow", "servo", slide, tip, AlignConfig(follow=True, duration_s=9.0, box=0.02, max_speed=0.005),
              "followed", max_err=0.0003)
    lag = [np.hypot(*(h[2] - (h[1] + HIDDEN))[:2]) for h in sim.hist if 3.0 < h[0] < 5.0]
    print(f"     error WHILE sliding: mean {np.mean(lag) * 1000:.2f} mm, max {np.max(lag) * 1000:.2f} mm")

    print("B servo, tracker goes silent after 1 s:")
    run("servo lost", "servo", still, tip, AlignConfig(follow=True, duration_s=10), "lost", tracking_off_at=1.0)
    print("B servo, target 12 mm away (outside the 8 mm box):")
    run("servo box", "servo", lambda t: tip + np.array([0.012, 0.0, -0.02]), tip, AlignConfig(), "out of box")
    print("PASS")


if __name__ == "__main__":
    main()
