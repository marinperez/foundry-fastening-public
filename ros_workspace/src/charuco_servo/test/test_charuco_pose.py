#!/usr/bin/env python3
"""
Synthetic test: render the board at known poses, check the recovered pose and the
frame conventions, and check that the goal pose puts the camera over the board center.
Run: python3 test_charuco_pose.py
"""
import numpy as np
import cv2
try:
    from charuco_servo.charuco_pose import CharucoPoseEstimator, goal_camera_pose, rot_to_quat, quat_to_rot
except ImportError:
    from charuco_pose import CharucoPoseEstimator, goal_camera_pose, rot_to_quat, quat_to_rot

SQ, MK = 0.040, 0.0236   # stand-in sizes; the test only needs them to be consistent
K = np.array([[1050.0, 0, 960], [0, 1050.0, 540], [0, 0, 1]])
D = np.zeros(5)
W, H = 1920, 1080

est = CharucoPoseEstimator(SQ, MK)
gen = est.board.generateImage((1000, 1400), marginSize=40) if not est.legacy else \
    est.board.draw((1000, 1400), marginSize=40)
cc, ci = est.detect(gen)
H_obj_to_gen, _ = cv2.findHomography(est.obj_corners[ci, :2], cc)


def render(T_cam_ours):
    T_cam_cv = T_cam_ours @ np.linalg.inv(est.T_cv_ours)
    Hc = K @ np.c_[T_cam_cv[:3, 0], T_cam_cv[:3, 1], T_cam_cv[:3, 3]]
    img = cv2.warpPerspective(gen, Hc @ np.linalg.inv(H_obj_to_gen), (W, H), borderValue=150)
    return cv2.GaussianBlur(img, (3, 3), 0)


def euler_xyz(rx, ry, rz):
    """Rotation from extrinsic x, y, z angles in degrees (no SciPy on the robot)."""
    a, b, c = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def pose(rx, ry, rz, t):
    T = np.eye(4)
    T[:3, :3] = euler_xyz(rx, ry, rz) @ np.diag([1, -1, -1])
    T[:3, 3] = t
    return T


rng = np.random.default_rng(1)
worst_t, worst_r = 0, 0
for i in range(30):
    T_true = pose(rng.uniform(-25, 25), rng.uniform(-25, 25), rng.uniform(-180, 180),
                  [rng.uniform(-0.05, 0.05), rng.uniform(-0.04, 0.04), rng.uniform(0.25, 0.6)])
    r = est.estimate(render(T_true), K, D)
    assert r is not None, f"pose {i}: board not found"
    dt = np.linalg.norm(r["T"][:3, 3] - T_true[:3, 3]) * 1000
    dR = np.degrees(np.arccos(np.clip((np.trace(r["T"][:3, :3].T @ T_true[:3, :3]) - 1) / 2, -1, 1)))
    worst_t, worst_r = max(worst_t, dt), max(worst_r, dR)
print(f"30 random views: worst position error {worst_t:.2f} mm, worst rotation error {worst_r:.3f} deg")
assert worst_t < 2.0 and worst_r < 0.5

# Convention: board z points back at the camera.
r = est.estimate(render(pose(0, 0, 0, [0, 0, 0.4])), K, D)
z_board_in_cam = r["T"][:3, 2]
print("board z axis in camera frame:", z_board_in_cam.round(3), "(expect ~[0, 0, -1])")
assert z_board_in_cam[2] < -0.99

# Origin is the grid center: board center should project near the image center here.
u = K @ r["T"][:3, 3]
print("board center projects to pixel", (u[:2] / u[2]).round(1), "(image center 960, 540)")
assert np.allclose(u[:2] / u[2], [960, 540], atol=2)

# Goal: camera at the goal pose sees the board center straight ahead, at `height`.
h = 0.30
T_board_camgoal = goal_camera_pose(h)
T_camgoal_board = np.linalg.inv(T_board_camgoal)
print("board pose seen from goal camera: t =", T_camgoal_board[:3, 3].round(4),
      " board z in cam =", T_camgoal_board[:3, 2].round(3))
assert np.allclose(T_camgoal_board[:3, 3], [0, 0, h]) and np.allclose(T_camgoal_board[:3, 2], [0, 0, -1])
r = est.estimate(render(T_camgoal_board), K, D)
assert r is not None and np.allclose(r["T"], T_camgoal_board, atol=2e-3)

# Quaternion helpers round-trip.
for _ in range(100):
    q = rng.normal(size=4)
    M = quat_to_rot(q / np.linalg.norm(q))          # random rotation
    assert np.allclose(quat_to_rot(rot_to_quat(M)), M, atol=1e-9)

# Missing board -> None, not a crash.
assert est.estimate(np.full((H, W), 128, np.uint8), K, D) is None
print("ALL TESTS PASSED")

# Image message conversion (ZED publishes bgra8, rows may be padded).
try:
    from charuco_servo.charuco_pose import image_to_gray
except ImportError:
    from charuco_pose import image_to_gray
bgr = (rng.integers(0, 255, (7, 5, 3))).astype(np.uint8)
bgra = np.dstack([bgr, np.full((7, 5), 255, np.uint8)])
padded = np.zeros((7, 5 * 4 + 12), np.uint8); padded[:, :20] = bgra.reshape(7, 20)
g = image_to_gray("bgra8", 7, 5, 32, padded.tobytes())
assert np.array_equal(g, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
print("image conversion OK")