"""follow.follow on synthetic screw patterns (no robot, no ROS spin):

    cd ~/ros_workspace/src/tighten_anything && /usr/bin/python3 test/test_follow.py      (ROS sourced)

Square, hexagon, random layouts and a single screw; the part turned (about its middle or about one screw) and slid;
heads missed or extra (glare) heads seen; heads at different heights; and the cases it must REFUSE (turned too far,
symmetric pattern turned half-way, nothing seen)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from screw_tightening.errors import TryAgain                      # noqa: E402
from tighten_anything.follow import follow                         # noqa: E402
from tighten_anything.top_face import Top                          # noqa: E402

FACE_Z = 0.05
CAM = np.array([0.47, 0.03, FACE_Z + 0.22])
TOP = Top(center=np.array([0.5, 0.0, FACE_Z]), normal=np.array([0.0, 0.0, 1.0]), d=-FACE_Z, height=0.09,
          outline=np.array([[0.44, -0.06, FACE_Z], [0.56, -0.06, FACE_Z], [0.56, 0.06, FACE_Z], [0.44, 0.06, FACE_Z]]))
rng = np.random.default_rng(1)


def pattern(kind, n=None):
    if kind == "square":
        xy = 0.035 * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    elif kind == "hex":
        a = np.radians(60 * np.arange(6) + 10)
        xy = 0.045 * np.column_stack((np.cos(a), np.sin(a)))
    elif kind == "one":
        xy = np.array([[0.02, -0.01]])
    else:                                    # random, at least 15 mm apart
        xy = []
        while len(xy) < n:
            p = rng.uniform(-0.05, 0.05, 2)
            if all(np.linalg.norm(p - q) > 0.015 for q in xy):
                xy.append(p)
        xy = np.array(xy)
    return xy


def world(xy, rises):
    return {i + 1: np.array([0.5 + x, y, FACE_Z + r]) for i, ((x, y), r) in enumerate(zip(xy, rises))}


def move(points, turn, pivot, shift):
    c, s = math.cos(turn), math.sin(turn)
    out = {}
    for i, p in points.items():
        q = p[:2] - pivot
        out[i] = np.array([*(np.array([c * q[0] - s * q[1], s * q[0] + c * q[1]]) + pivot + shift), p[2]])
    return out


def rays_of(points, noise=0.00005):
    rays = []
    for p in points.values():
        q = p + np.r_[rng.normal(0, noise, 2), 0]
        rays.append((CAM, CAM + 0.7 * (q - CAM)))           # any point on the line of sight
    return rays


def check(name, kind, turn_deg, pivot_id=None, shift=(0, 0), drop=(), extra=0, n=None, target=1, anchor=None,
          expect_ok=True, rise_spread=0.006):
    xy = pattern(kind, n)
    rises = {i + 1: 0.005 + rng.uniform(0, rise_spread) for i in range(len(xy))}
    known = world(xy, rises.values())
    pivot = known[pivot_id][:2] if pivot_id else np.mean([p[:2] for p in known.values()], axis=0)
    truth = move(known, math.radians(turn_deg), pivot, np.array(shift))
    seen = {i: p for i, p in truth.items() if i not in drop}
    rays = rays_of(seen)
    for _ in range(extra):                                   # glare / false heads on the face
        g = np.array([0.5, 0, FACE_Z + 0.005]) + np.r_[rng.uniform(-0.06, 0.06, 2), 0]
        rays.append((CAM, CAM + 0.7 * (g - CAM)))
    rng.shuffle(rays)
    try:
        new, motion, text, again = follow(known, rises, rays, TOP, target, anchor)
    except TryAgain as error:
        ok = not expect_ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: refused: {error}")
        return ok
    worst = max(np.linalg.norm(new[i] - truth[i]) for i in known)
    good = expect_ok and worst < 0.0015
    print(f"{'ok  ' if good else 'FAIL'} {name}: worst error {worst * 1000:.2f} mm; {text}")
    return good


cases = [
    ("square still", "square", 0),
    ("square turned 8 deg, slid 6 mm", "square", 8, None, (0.004, -0.0045)),
    ("square pivots 10 deg about screw 2", "square", 10, 2, (0, 0), (), 0, None, 1, 2),
    ("square, one head missed", "square", -6, None, (0.003, 0.002), (3,)),
    ("square, two heads missed", "square", 5, None, (0.0, 0.004), (2, 4)),
    ("square, 3 glare spots", "square", -9, 1, (0.002, 0.0), (), 3),
    ("hexagon turned -10 deg", "hex", -10, None, (0.01, 0.01)),
    ("hexagon pivots 12 deg about screw 4", "hex", 12, 4, (0, 0), (), 0, None, 1, 4),
    ("hexagon, 2 missed + 2 glare", "hex", 7, None, (-0.006, 0.0), (1, 5), 2, None, 3),
    ("random 5 screws, turned 9 deg", "random", 9, 3, (0.002, 0.003), (), 0, 5, 2),
    ("random 8 screws, turned -10 deg, slid 15 mm", "random", -10, None, (0.012, -0.009), (), 0, 8, 7),
    ("random 3 screws, one missed", "random", 4, None, (0.0, 0.0), (2,), 0, 3, 1),
    ("one screw, slid 12 mm", "one", 0, None, (0.008, -0.009)),
    ("two screws (random), turned 10 deg", "random", 10, None, (0.0, 0.0), (), 0, 2, 2),
    ("screws standing up to 12 mm, turned 7 deg", "random", 7, None, (0.003, 0.0), (), 0, 6, 4, None, True, 0.012),
    # must refuse
    ("square turned 45 deg (cannot tell)", "square", 45, None, (0, 0), (), 0, None, 1, None, False),
    ("hexagon turned 30 deg (cannot tell)", "hex", 30, None, (0, 0), (), 0, None, 1, None, False),
    ("square slid 40 mm", "square", 0, None, (0.04, 0.0), (), 0, None, 1, None, False),
    ("nothing seen", "square", 0, None, (0, 0), (1, 2, 3, 4), 0, None, 1, None, False),
    ("square, only one head seen", "square", 0, None, (0, 0), (1, 2, 3), 0, None, 4, None, False),
]
results = [check(*c) for c in cases]
print("PASS" if all(results) else f"FAIL: {results.count(False)} case(s)")
sys.exit(0 if all(results) else 1)
