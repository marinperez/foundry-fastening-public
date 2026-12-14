"""Screw-centre stability and geometry on the saved capture, through screw_cell's own functions. No robot, no ROS spin.

    /usr/bin/python3 test/test_screw_centers.py [--frames 30] [--capture ~/robot_starter/rgbd_capture.npz]

Perturbs the capture the way a still camera changes between frames (sensor noise 2 grey levels, exposure +-8 %,
sub-pixel camera shake +-0.5 px, JPEG 95 as on the ZED's compressed topic) and runs
perception.find_screw_pixels -> measure_heads -> check_circle -> head-top plane (as measure_frame) -> fuse_heads,
for config.SCREW_CENTERS "rim" and "hough". Reports per head the 3D jitter (max distance from the median), frames
with four heads, and how well the four fused heads fit an ideal square (bolt pattern). Exits 1 if "rim" fails:
four heads in >= 90 % of frames, jitter <= 0.5 mm, square residual <= 1 mm.

--recording FILE (from test/record_still.py, arm still at hover): the REAL consecutive frames instead of the
perturbed capture, each with its own camera pose; the ring from the first 8 depth frames as detect_part does.
Real jitter = detector + sensor + TF; nothing is subtracted.
"""
import argparse
import os
import sys

import cv2
import numpy as np

from screw_perception import pipeline
from screw_perception.geometry import frame_from_normal
from screw_perception.screw_heads import HEAD_HEIGHT, check_circle, measure_heads, pixel_ray, ray_plane
from screw_tightening import config, perception


def load(path):
    d = np.load(os.path.expanduser(path))
    T, K, depth = d["T_world_frame"], d["K"], d["depth"]
    R, t = T[:3, :3], T[:3, 3]
    res = pipeline.run(depth, K, R, t, pipeline.Params(min_top_height=config.MIN_TOP_HEIGHT,
                                                      max_top_height=config.MAX_TOP_HEIGHT), np.random.default_rng(0))
    assert res.ok, res.message
    n = np.array([0.0, 0.0, 1.0])                       # config.SCREW_AXIS "vertical", as detect_part
    c = np.array(res.top_center, float)
    c[2] = float(np.mean(res.top_pts @ n))
    part = perception.Part(center=c, normal=n, d=-float(n @ c), radius=res.top_radius, height=res.top_height)
    return cv2.cvtColor(d["color"], cv2.COLOR_RGB2BGR), depth, K, R, t, part


def load_recording(path):
    r = np.load(os.path.expanduser(path), allow_pickle=True)
    K = r["K"]
    params = pipeline.Params(min_top_height=config.MIN_TOP_HEIGHT, max_top_height=config.MAX_TOP_HEIGHT)
    rng = np.random.default_rng(0)
    found = [x for x in (pipeline.run(r["depth"][i], K, r["T_depth"][i][:3, :3], r["T_depth"][i][:3, 3], params, rng)
                         for i in range(min(8, len(r["depth"])))) if x.ok]
    assert found, "ring not found in the recording"
    n = np.array([0.0, 0.0, 1.0])
    c = np.mean([x.top_center for x in found], axis=0)
    c[2] = float(np.mean([np.mean(x.top_pts @ n) for x in found]))
    part = perception.Part(center=c, normal=n, d=-float(n @ c), radius=found[0].top_radius,
                           height=found[0].top_height)
    frames = [(cv2.imdecode(r["jpg"][i], cv2.IMREAD_COLOR), r["depth"][i], r["T_depth"][i])
              for i in range(len(r["jpg"]))]
    return frames, K, part


def perturb(image, rng):
    shift = rng.uniform(-0.5, 0.5, 2)
    img = cv2.warpAffine(image.astype(np.float32), np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]),
                         (image.shape[1], image.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    img = img * rng.uniform(0.92, 1.08) + rng.normal(0, 2.0, img.shape)
    ok, jpg = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return cv2.imdecode(jpg, cv2.IMREAD_COLOR), shift


def frame_heads(image, depth, K, R, t, part, shift):
    """measure_frame's work(), with the known image shift removed (so a still scene gives the same points)."""
    pixels, _ = perception.find_screw_pixels(image, part, K, R, t, depth.shape)
    if pixels is None:
        return None, "no group of four"
    pixels = [{**p, "x": p["x"] - shift[0], "y": p["y"] - shift[1]} for p in pixels]
    heads = measure_heads(depth, K, R, t, part.normal, part.d, pixels, ring_center=None)
    ok, text = check_circle(heads, tol_radius=0.005, tol_angle=15.0, expected_n=config.EXPECTED_SCREWS)
    if not ok:
        return None, text
    for h in heads:
        h.point = ray_plane(t, R @ pixel_ray(K, *h.px), part.normal, part.d - HEAD_HEIGHT)
    return heads, text


def square_residuals(points, n):
    """Distance (m) of each point from the best ideal square (centre, size, rotation free) in the face plane."""
    E = frame_from_normal(n)[:, :2]
    q = (points - points.mean(0)) @ E
    order = np.argsort(np.arctan2(q[:, 1], q[:, 0]))
    z = (q[:, 0] + 1j * q[:, 1])[order]
    k = 1j ** np.arange(4)
    c, a = np.linalg.lstsq(np.column_stack([np.ones(4), k]), z, rcond=None)[0]
    res = np.empty(4)
    res[order] = np.abs(z - (c + a * k))
    return res, abs(a)


def run(mode, data, frames, seed=3, recording=None):
    config.SCREW_CENTERS = mode
    good, why = [], {}
    if recording is not None:
        rec, K, part = recording
        items = [(img, depth, K, T[:3, :3], T[:3, 3], part, np.zeros(2)) for img, depth, T in rec]
        frames = len(items)
    else:
        image, depth, K, R, t, part = data
        rng = np.random.default_rng(seed)
        items = (perturb(image, rng) + (None,) for _ in range(frames))
        items = ((img, depth, K, R, t, part, shift) for img, shift, _ in items)
    for img, depth, K, R, t, part, shift in items:
        heads, text = frame_heads(img, depth, K, R, t, part, shift)
        if heads is None:
            why[text] = why.get(text, 0) + 1
        else:
            good.append(heads)
    if not good:
        print(f"[{mode}] no frame with four heads: {why}")
        return None
    fused, spread = perception.fuse_heads(good)
    # per head jitter: each frame's head nearest to the fused one
    jit = []
    for f in fused:
        pts = np.array([min(fr, key=lambda h: np.linalg.norm(h.point - f.point)).point for fr in good])
        jit.append(np.linalg.norm(pts - np.median(pts, 0), axis=1).max())
    res, radius = square_residuals(np.array([h.point for h in fused]), part.normal)
    print(f"[{mode}] four heads in {len(good)}/{frames} frames (rejected: {why or 'none'}); fuse spread "
          f"{spread * 1000:.2f} mm; per-head jitter max " + ", ".join(f"{j * 1000:.2f}" for j in jit)
          + f" mm; bolt circle r {radius * 1000:.2f} mm, square residual max {res.max() * 1000:.2f} mm")
    return len(good) / frames, max(jit), res.max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--capture", default="~/robot_starter/rgbd_capture.npz")
    ap.add_argument("--recording", default=None, help="npz from test/record_still.py (real still frames)")
    a = ap.parse_args()
    if a.recording:
        rec = load_recording(a.recording)
        run("hough", None, 0, recording=rec)
        r = run("rim", None, 0, recording=rec)
        print("rim:", "PASS" if r and r[0] >= 0.9 and r[1] <= 0.0005 and r[2] <= 0.001 else "FAIL")
        return 0
    if not os.path.exists(os.path.expanduser(a.capture)):
        print(f"SKIP: no capture at {a.capture}")
        return 0
    data = load(a.capture)
    run("hough", data, a.frames)
    r = run("rim", data, a.frames)
    ok = r is not None and r[0] >= 0.9 and r[1] <= 0.0005 and r[2] <= 0.001
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
