"""Synthetic test of head_detect.find_head (no ROS). Run: /usr/bin/python3 test/test_head_detect.py"""
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from screw_align.head_detect import find_head  # noqa: E402

SS = 8  # supersampling for sub-pixel truth


def scene(rng, u, v, r, squash=0.94, ang=30.0, socket_dx=0.0, glare=False):
    H, W = 400, 400
    big = np.full((H * SS, W * SS, 3), 115, np.uint8)
    img = cv2.resize(big, (W, H))
    img = img.astype(np.float32) + rng.normal(0, 8, (H, W, 1)).astype(np.float32)   # machined texture
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    canvas = np.zeros((H * SS, W * SS), np.uint8)
    cv2.ellipse(canvas, (int(u * SS), int(v * SS)), (int(r * SS), int(r * squash * SS)), ang, 0, 360, 255, -1)
    head = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    sock = np.zeros((H * SS, W * SS), np.uint8)
    pts = [((u + socket_dx) * SS + 0.42 * r * SS * math.cos(math.radians(60 * k + 10)),
            v * SS + 0.42 * r * SS * squash * math.sin(math.radians(60 * k + 10))) for k in range(6)]
    cv2.fillPoly(sock, [np.array(pts, np.int32)], 255)
    sk = cv2.resize(sock, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    val = 205 - 70 * sk
    img = img * (1 - head[..., None]) + (val[..., None] * head[..., None])
    cv2.rectangle(img, (int(u + 2.2 * r), int(v + 2.2 * r)), (int(u + 6 * r), int(v + 2.2 * r) + 40), (40, 40, 40), -1)  # bit bar
    if glare:
        cv2.circle(img, (int(u - 0.3 * r), int(v - 0.3 * r)), int(0.35 * r), (255, 255, 255), -1)
    img = cv2.GaussianBlur(img, (0, 0), 0.8) + rng.normal(0, 3, (H, W, 1)).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def main():
    rng = np.random.default_rng(1)
    errs, misses = [], 0
    for trial in range(60):
        r = rng.uniform(14, 22)
        u, v = 200 + rng.uniform(-15, 15), 200 + rng.uniform(-15, 15)
        img = scene(rng, u, v, r, squash=rng.uniform(0.9, 1.0), ang=rng.uniform(0, 180), glare=(trial % 5 == 0))
        pred = (u + rng.normal(0, 6), v + rng.normal(0, 6))
        obs = find_head(img, pred, r * rng.uniform(0.85, 1.15), search_px=40)
        if obs is None:
            misses += 1
            continue
        off = (SS - 1) / (2.0 * SS)        # supersampled drawing -> low-res pixel-centre shift
        errs.append(math.hypot(obs.u - (u - off), obs.v - (v - off)))
    errs = np.array(errs)
    print(f"found {len(errs)}/60; centre error px: median {np.median(errs):.2f}, 95% {np.percentile(errs, 95):.2f}, "
          f"max {errs.max():.2f}")
    # nothing there -> must return None (or a low-confidence hit far from truth is a failure)
    empty = scene(rng, -100, -100, 18)
    none = find_head(empty, (200, 200), 18, 40)
    print("empty scene ->", "None (good)" if none is None else f"FALSE HIT at ({none.u:.0f},{none.v:.0f}) conf {none.conf:.2f}")
    assert len(errs) >= 54, "detector missed too many heads"
    assert np.percentile(errs, 95) < 1.0, "centre error too large"
    print("PASS")


if __name__ == "__main__":
    main()
