"""Self-test for screw_perception.geometry. No ROS, no SciPy.

Run:  /usr/bin/python3 test/test_geometry.py     (from the screw_perception package folder)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from screw_perception.geometry import (  # noqa: E402
    depth_to_points, fit_plane, frame_from_normal, pose_to_matrix, quat_to_rot, ransac_plane,
    rot_to_quat, tool0_goal_for_tip, transform_points)


def test_backprojection_round_trip():
    K = np.array([[1000.0, 0, 960], [0, 1000.0, 600], [0, 0, 1]])
    depth = np.full((1200, 1920), 0.4, dtype=np.float32)
    depth[0, 0] = np.nan
    pts, rows, cols = depth_to_points(depth, K, stride=8)
    assert len(pts) == len(rows) == len(cols)
    assert not np.any(np.isnan(pts))
    u = K[0, 0] * pts[:, 0] / pts[:, 2] + K[0, 2]
    v = K[1, 1] * pts[:, 1] / pts[:, 2] + K[1, 2]
    assert np.allclose(u, cols) and np.allclose(v, rows)
    # the pixel at the principal point sits on the optical axis
    on_axis = (rows == 600) & (cols == 960)
    assert on_axis.sum() == 1 and np.allclose(pts[on_axis][0, :2], 0)


def test_quat_to_rot():
    s = np.sqrt(0.5)
    R = quat_to_rot(0, 0, s, s)  # +90 deg about z
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
    assert np.allclose(transform_points(np.array([[1.0, 0, 0]]), R, [0, 0, 2]), [[0, 1, 2]])


def test_ransac_table_and_top():
    rng = np.random.default_rng(1)
    n_tab = 20000
    table = np.column_stack((rng.uniform(-0.3, 0.3, n_tab), rng.uniform(-0.3, 0.3, n_tab),
                             rng.normal(0, 0.0015, n_tab)))
    # a 10 cm tall part: top face at z = 0.10, tilted ~3 deg, plus 30 mm tall noise column
    n_top = 4000
    tilt = np.radians(3)
    xy = rng.uniform(-0.05, 0.05, (n_top, 2))
    top = np.column_stack((xy, 0.10 + np.tan(tilt) * xy[:, 0] + rng.normal(0, 0.0008, n_top)))
    side = np.column_stack((rng.uniform(-0.05, 0.05, 2000), np.full(2000, 0.05),
                            rng.uniform(0.0, 0.10, 2000)))
    pts = np.vstack((table, top, side))
    up = np.array([0.0, 0.0, 1.0])

    n, d, mask = ransac_plane(pts, 300, 0.003, rng, ref_normal=up, max_angle_deg=10)
    assert np.degrees(np.arccos(n @ up)) < 0.5 and abs(d) < 0.001, (n, d)
    assert mask[:n_tab].mean() > 0.95 and mask[n_tab:].mean() < 0.01

    rest = pts[~mask]
    n2, d2, mask2 = ransac_plane(rest, 400, 0.0015, rng, ref_normal=up, max_angle_deg=10)
    assert abs(np.degrees(np.arccos(n2 @ up)) - 3.0) < 0.5, n2
    # `rest` = leftover table points, then the top face, then the side wall
    start = int(np.count_nonzero(~mask[:n_tab]))
    assert mask2[start:start + n_top].mean() > 0.9
    assert mask2[:start].mean() < 0.01 and mask2[start + n_top:].mean() < 0.05
    assert abs(-d2 / n2[2] - 0.10) < 0.002


def test_no_plane_in_noise():
    rng = np.random.default_rng(2)
    pts = rng.uniform(-1, 1, (3000, 3))
    out = ransac_plane(pts, 200, 0.001, rng, min_inliers=300)
    assert out is None


def test_fit_plane_exact():
    rng = np.random.default_rng(3)
    xy = rng.uniform(-1, 1, (500, 2))
    pts = np.column_stack((xy, 0.5 * xy[:, 0] - 0.2 * xy[:, 1] + 1.0))
    n, d = fit_plane(pts)
    assert np.allclose(np.abs(pts @ n + d), 0, atol=1e-9)


def test_rot_to_quat_and_frame_from_normal():
    rng = np.random.default_rng(4)
    for _ in range(200):
        n = rng.normal(size=3)
        R = frame_from_normal(n)
        assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
        assert np.allclose(R[:, 2], n / np.linalg.norm(n))
        assert np.allclose(quat_to_rot(*rot_to_quat(R)), R, atol=1e-9)
    assert np.allclose(frame_from_normal([0, 0, 1]), np.eye(3))   # x hint is kept when it fits


def test_tool0_goal_puts_the_tip_on_target():
    rng = np.random.default_rng(6)
    for _ in range(50):
        T_tip = pose_to_matrix(rng.uniform(-1, 1, 3), rot_to_quat(frame_from_normal(rng.normal(size=3))))
        T_tool0_tip = pose_to_matrix([-0.0735, 0.0, 0.1323], [0, 0, 0, 1])   # CLAUDE.md offset
        T_goal = tool0_goal_for_tip(T_tip, T_tool0_tip)
        assert np.allclose(T_goal @ T_tool0_tip, T_tip)
    # bit pointing straight down: tool0 ends up 0.1323 m ABOVE the tip and 0.0735 m further along +x
    down = pose_to_matrix([0.3, 0.2, 0.1], [1, 0, 0, 0])                    # 180 deg about x: z down
    goal = tool0_goal_for_tip(down, T_tool0_tip)
    assert np.allclose(goal[:3, 3], [0.3 + 0.0735, 0.2, 0.1 + 0.1323])


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok  ', name)
