#!/usr/bin/env python3
"""Synthetic check of tap_analysis: recover a known tip offset and camera bias. No ROS."""
import math
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from charuco_servo.tap_analysis import FIELDS, fit_tip_offset, load_rows, summarize, _flip_rot  # noqa
import csv
import numpy as np

CORNERS = {"C1": (-53.34, 88.9), "C2": (53.34, 88.9), "C3": (-53.34, -88.9),
           "C4": (53.34, -88.9), "C5": (17.78, -17.78)}


def make(d, bias, noise=0.1, scale=0.0):
    random.seed(1)
    rows = []
    for c, (x, y) in CORNERS.items():
        for w in (0, 90, 180):
            m = np.array(bias) + scale * np.array([x, y]) / 100 + _flip_rot(w) @ np.array(d)
            rows.append({"label": "t", "spot": "A", "corner": c, "target_x_mm": x, "target_y_mm": y,
                         "wrist_deg": w, "psi_deg": w,
                         "miss_x_mm": m[0] + random.gauss(0, noise),
                         "miss_y_mm": m[1] + random.gauss(0, noise), "height_gap_mm": 0.5})
    return rows


rows = make(d=(1.5, -2.0), bias=(0.7, 0.3))
d, resid, _, _ = fit_tip_offset(rows)
assert np.allclose(d, (1.5, -2.0), atol=0.15), d
assert resid < 0.3, resid
rows = make(d=(0, 0), bias=(1.0, -1.0))
d, resid, _, _ = fit_tip_offset(rows)
assert np.hypot(*d) < 0.15, d
text = summarize(rows)
assert "camera transform" in text, text
rows = make(d=(0, 0), bias=(0, 0), scale=2.0)
assert "miss grows toward the edges" in summarize(rows)

with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    for r in make(d=(1.5, -2.0), bias=(0.7, 0.3)):
        w.writerow({k: r.get(k, "") for k in FIELDS})
loaded = load_rows(f.name)
assert len(loaded) == 15
print(summarize(loaded).split("## Diagnosis")[1])
print("tap_analysis OK")
