"""top_face on synthetic depth images of square and hexagonal parts (no robot, no ROS spin):

    cd ~/ros_workspace/src/tighten_anything && /usr/bin/python3 test/test_top_face.py      (ROS sourced)

A ZED-like camera (fx 721, 1920 x 1200) looks straight down from ~0.4 m (the home view). Each scene is ray-cast:
table, part (a prism, optionally on a wider lower step), screw heads standing 5-12 mm up, depth noise 0.7 mm, 4 %
of the pixels missing. Checks the outline size, centre and height, and the cases that must be refused.
Also runs the real ring captures (~/robot_starter/rgbd_capture.npz, cap2) if present."""
import glob
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tighten_anything import top_face                               # noqa: E402

K = np.array([[721.0, 0, 960], [0, 721.0, 600], [0, 0, 1]])
W, H = 1920, 1200
R = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])              # camera looking straight down
TABLE_Z = -0.045
rng = np.random.default_rng(3)


def polygon(kind, size, center=(0.5, 0.02), turn=0.0):
    if kind == "square":
        a = np.radians([45, 135, 225, 315]) + turn
        r = size / math.sqrt(2)
    elif kind == "hex":                                  # size = across flats
        a = np.radians(np.arange(6) * 60) + turn
        r = size / math.sqrt(3)
    else:                                                # circle
        a = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        r = size / 2
    return np.column_stack((center[0] + r * np.cos(a), center[1] + r * np.sin(a)))


def render(prisms, cam=np.array([0.48, 0.0, 0.40]), noise=0.0007, missing=0.04):
    """prisms: list of (polygon (N, 2) in base x, y, z_bottom, z_top). Returns the depth image (m, NaN = missing)."""
    v, u = np.mgrid[0:H:4, 0:W:4].astype(np.float64)       # only the pixels the pipeline reads (stride 4)
    rays = np.stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)), axis=-1) @ R.T
    depth = (TABLE_Z - cam[2]) / rays[..., 2]                 # table everywhere; camera z = s (rays have unit cam z)
    cell, lo = 0.0005, np.array([0.3, -0.25])
    for poly, z0, z1 in prisms:
        grid = np.zeros((1000, 1000), np.uint8)
        cv2.fillPoly(grid, [np.rint((poly - lo) / cell).astype(np.int32).reshape(-1, 1, 2)], 1)

        def inside(x, y):
            i = np.clip(np.rint((x - lo[0]) / cell).astype(int), 0, 999)
            j = np.clip(np.rint((y - lo[1]) / cell).astype(int), 0, 999)
            return grid[j, i] > 0
        for z in np.linspace(z1, z0, 40):                     # top first, then down the walls
            s = (z - cam[2]) / rays[..., 2]
            hit = inside(cam[0] + s * rays[..., 0], cam[1] + s * rays[..., 1]) & (s < depth)
            depth[hit] = s[hit]
    depth = depth + rng.normal(0, noise, depth.shape)
    depth[rng.random(depth.shape) < missing] = np.nan
    full = np.full((H, W), np.nan, np.float32)
    full[0:H:4, 0:W:4] = depth
    return full, cam


def heads_on(poly_top, z_top, n, spread=0.035, center=(0.5, 0.02)):
    out = []
    for k in range(n):
        a = 2 * math.pi * k / n + 0.3
        c = np.array(center) + spread * np.array([math.cos(a), math.sin(a)])
        out.append((polygon("circle", 0.0084, c), z_top, z_top + rng.uniform(0.005, 0.012)))
    return out


def detect(prisms, frames=3, min_top=0.03, max_top=0.20):
    found, why = [], ""
    r = np.random.default_rng(0)
    for _ in range(frames):
        depth, cam = render(prisms)
        out, why, r = top_face.frame_job(depth, K, R, cam, min_top, max_top, r)
        if out is not None:
            found.append(out)
    if not found:
        raise RuntimeError(f"not found: {why}")
    return top_face.fuse_frames(found)


def case(name, prisms, want_size=None, want_center=(0.5, 0.02), want_height=None, refuse=None, steps=None):
    try:
        top = detect(prisms)
    except RuntimeError as error:
        ok = refuse is not None and refuse in str(error)
        print(f"{'ok  ' if ok else 'FAIL'} {name}: refused: {error}")
        return ok
    if refuse is not None:
        print(f"FAIL {name}: should have been refused ({refuse}), found {top.size}")
        return False
    size = np.array(top.size) * 1000
    c_err = np.linalg.norm(top.center[:2] - np.array(want_center)) * 1000
    h_err = abs(top.height - want_height) * 1000
    s_err = np.max(np.abs(size - np.array(want_size) * 1000))
    ok = s_err < 8 and c_err < 3 and h_err < 2 and (steps is None or top.steps >= steps)
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {size[0]:.0f} x {size[1]:.0f} mm (want {want_size[0] * 1000:.0f} x "
          f"{want_size[1] * 1000:.0f}), centre off {c_err:.1f} mm, height {top.height * 1000:.1f} mm (want "
          f"{want_height * 1000:.0f}), {len(top.outline)} corners, lower faces skipped {top.steps}")
    return ok


Z = TABLE_Z
sq = polygon("square", 0.10, turn=math.radians(20))
hexa = polygon("hex", 0.11)
hex_across_corners = 0.11 * 2 / math.sqrt(3)
results = [
    case("square 100 mm, 90 mm tall, 6 heads", [(sq, Z, Z + 0.09)] + heads_on(sq, Z + 0.09, 6), (0.10, 0.10),
         want_height=0.09),
    case("square 100 mm, 35 mm tall, 3 heads", [(sq, Z, Z + 0.035)] + heads_on(sq, Z + 0.035, 3), (0.10, 0.10),
         want_height=0.035),
    case("hexagon 110 mm across flats, 95 mm tall, 5 heads", [(hexa, Z, Z + 0.095)] + heads_on(hexa, Z + 0.095, 5),
         (hex_across_corners, 0.11), want_height=0.095),
    case("70 mm hexagon on a 130 mm square step 45 mm tall (the step has more depth points)",
         [(polygon("square", 0.13), Z, Z + 0.045), (polygon("hex", 0.07), Z, Z + 0.08)]
         + heads_on(None, Z + 0.08, 3, 0.022), (0.07 * 2 / math.sqrt(3), 0.07), want_height=0.08, steps=1),
    case("square off-centre in the view", [(polygon("square", 0.09, (0.56, -0.07)), Z, Z + 0.09)]
         + heads_on(None, Z + 0.09, 4, 0.03, (0.56, -0.07)), (0.09, 0.09), (0.56, -0.07), 0.09),
    case("refuse: a 40 mm block stands on the top", [(sq, Z, Z + 0.09), (polygon("square", 0.025), Z, Z + 0.13)],
         refuse="sticks up"),
    case("refuse: top 160 mm across", [(polygon("square", 0.16), Z, Z + 0.09)], refuse="more than"),
    case("refuse: nothing on the table", [], refuse="not found"),
]

# real captures (ring, ~92 mm across, ~98 mm tall)
for path in [os.path.expanduser("~/robot_starter/rgbd_capture.npz")] + sorted(
        glob.glob(os.path.expanduser("~/robot_starter/cap2/*_A_f1.npz")))[:4]:
    if not os.path.exists(path):
        continue
    d = np.load(path)
    T = d["T_world_frame"]
    out, why, _ = top_face.frame_job(d["depth"], d["K"], T[:3, :3], T[:3, 3], 0.03, 0.20, np.random.default_rng(0))
    ok = out is not None
    if ok:
        top = top_face.fuse_frames([out])
        ok = 70 < top.size[1] * 1000 and top.size[0] * 1000 < 100 and abs(top.height - 0.098) < 0.004
        text = f"{top.size[0] * 1000:.0f} x {top.size[1] * 1000:.0f} mm, {top.height * 1000:.1f} mm tall"
    else:
        text = why
    print(f"{'ok  ' if ok else 'FAIL'} real ring capture {os.path.basename(path)}: {text}")
    results.append(ok)

print("PASS" if all(results) else f"FAIL: {results.count(False)} case(s)")
sys.exit(0 if all(results) else 1)
