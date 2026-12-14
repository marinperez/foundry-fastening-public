"""Tests for track.PlaneTrack and the geometry helpers (no ROS). Run: /usr/bin/python3 test/test_track.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from screw_align.track import PlaneTrack, along_axis_to_plane, pixel_to_plane, project  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    n = np.array([0.02, -0.03, 1.0]); n /= np.linalg.norm(n)
    p0 = np.array([0.48, -0.03, 0.055])
    tr = PlaneTrack(p0, n, 0.0)
    e1, e2 = tr.e1, tr.e2

    # 1. static screw, noisy measurements at 15 Hz: estimate converges
    for k in range(1, 46):
        tr.update(p0 + rng.normal(0, 0.0004) * e1 + rng.normal(0, 0.0004) * e2, k / 15)
    est, mode, _ = tr.estimate(3.0)
    err = np.linalg.norm(est - p0)
    print(f"static: error {err * 1000:.3f} mm, mode {mode}")
    assert err < 0.25e-3 and mode == "still"

    # 2. part slides at 10 mm/s for 2 s: filter follows (lag small at the end)
    t, p = 3.0, p0.copy()
    for k in range(30):
        t += 1 / 15
        p = p + 0.010 / 15 * e1
        tr.update(p + rng.normal(0, 0.0004) * e1, t)
    est, mode, vel = tr.estimate(t)
    print(f"[{mode}] sliding 10 mm/s: lag {np.linalg.norm(est - p) * 1000:.2f} mm, velocity est {vel @ e1 * 1000:.1f} mm/s")
    assert np.linalg.norm(est - p) < 1.5e-3 and abs(vel @ e1 - 0.010) < 0.004

    # 3. part bumped 20 mm away instantly: rejected, then re-locked after 3 agreeing frames
    jump = p + 0.020 * e2
    states = []
    for k in range(5):
        t += 1 / 15
        states.append(tr.update(jump + rng.normal(0, 0.0003) * e1, t))
    print("bump 20 mm:", states)
    assert "relocked" in states and np.linalg.norm(tr.predict(t)[0] - jump) < 1.5e-3

    # 4. single outlier (glare) is rejected and does not move the estimate
    before = tr.predict(t + 1 / 15)[0]
    t += 1 / 15
    s = tr.update(jump + 0.008 * e1, t)
    print("single 8 mm outlier:", s)
    assert s == "rejected" and np.linalg.norm(tr.predict(t)[0] - before) < 0.5e-3

    # 5. geometry round trip
    K = np.array([[720.8, 0, 956.1], [0, 720.8, 602.6], [0, 0, 1.0]])
    T = np.eye(4); T[:3, :3] = np.diag([1.0, -1.0, -1.0]); T[:3, 3] = [0.45, -0.07, 0.20]
    u, v, z = project(K, T, p0)
    back = pixel_to_plane(K, T, u, v, p0, n)
    print(f"project/back-project round trip: {np.linalg.norm(back - p0) * 1e6:.2f} um (depth {z * 1000:.0f} mm)")
    assert np.linalg.norm(back - p0) < 1e-6
    q = along_axis_to_plane(np.array([0.5, 0.0, 0.08]), np.array([0, 0, -1.0]), p0, n)
    assert abs(n @ (q - p0)) < 1e-9
    print("PASS")


if __name__ == "__main__":
    main()
