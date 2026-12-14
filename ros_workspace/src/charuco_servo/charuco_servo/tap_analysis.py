"""
Analysis of the TCP tap test results (no ROS, no SciPy).

Each row of the results CSV is one tap: the tip was sent to a known point on the board,
and the lateral miss (actual tip minus target, along board x and y, mm) and the height gap
(tip above the paper, mm) were measured.

Conventions (must match tcp_tap_test.py)
  board frame   origin at the grid center, x along the 5-square side, y along the 7-square
                side, z OUT of the board (up).
  tip frame     z points DOWN into the board; at psi = 0 its x equals board x and its y is
                board -y. Wrist angle psi spins the tip frame about its own z (the bit axis),
                so the tip frame axes in the board frame are  diag(1,-1,-1) @ Rz(psi).

Three error sources leave different fingerprints:
  tip offset wrong        the miss turns with the wrist:  miss = c + diag(1,-1) Rz(psi) d
                          d = (dx, dy) is the error of `screwdriver_frame` in tool0_ctrl x/y.
                          Fix: add d to the screwdriver_frame x/y.
  camera / hand-eye       the same miss c in the board frame for every wrist angle, and the
                          same at every corner (a constant vector).
  intrinsics / board size the miss c grows with distance from the board center (a scale term).
"""
import csv
import math
from collections import defaultdict

import numpy as np

TARGET_RMS_MM = 2.0

FIELDS = [
    "time", "label", "spot", "corner", "target_x_mm", "target_y_mm", "wrist_deg", "psi_deg",
    "board_x_base_mm", "board_y_base_mm", "board_z_base_mm", "board_yaw_base_deg",
    "touch_height_mm", "ctrl_tip_x_mm", "ctrl_tip_y_mm", "ctrl_tip_z_mm",
    "miss_x_mm", "miss_y_mm", "height_gap_mm", "note",
]


def load_rows(path):
    """Rows with a measured miss, numeric fields converted."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                for k in ("target_x_mm", "target_y_mm", "wrist_deg", "psi_deg",
                          "miss_x_mm", "miss_y_mm"):
                    r[k] = float(r[k])
                r["height_gap_mm"] = float(r["height_gap_mm"]) if r.get("height_gap_mm") else math.nan
            except (TypeError, ValueError, KeyError):
                continue          # unmeasured / malformed row
            rows.append(r)
    return rows


def rms_lateral(rows):
    if not rows:
        return math.nan
    return math.sqrt(sum(r["miss_x_mm"] ** 2 + r["miss_y_mm"] ** 2 for r in rows) / len(rows))


def _flip_rot(psi_deg):
    """diag(1,-1) @ Rz(psi): tool x/y offset -> board x/y vector."""
    c, s = math.cos(math.radians(psi_deg)), math.sin(math.radians(psi_deg))
    return np.array([[c, -s], [-s, -c]])


def fit_tip_offset(rows):
    """
    Least squares  miss_i = c_corner + diag(1,-1) Rz(psi_i) d  over rows that share one
    board spot and calibration label. Each corner gets its own constant c (camera error
    differs between corners); d is shared. Needs one corner measured at >= 2 wrist angles.
    Returns (d [mm, tool x/y], residual RMS [mm], n_unknown_ok) or None.
    """
    corners = sorted({r["corner"] for r in rows})
    by_corner = defaultdict(set)
    for r in rows:
        by_corner[r["corner"]].add(round(r["psi_deg"] % 360, 1))
    if not any(len(v) >= 2 for v in by_corner.values()):
        return None
    A, b = [], []
    for r in rows:
        R = _flip_rot(r["psi_deg"])
        for axis in (0, 1):
            row = np.zeros(2 * len(corners) + 2)
            row[2 * corners.index(r["corner"]) + axis] = 1.0
            row[-2:] = R[axis]
            A.append(row)
            b.append(r["miss_x_mm"] if axis == 0 else r["miss_y_mm"])
    A, b = np.array(A), np.array(b)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = b - A @ sol
    dof = max(len(b) - np.linalg.matrix_rank(A), 1)
    return sol[-2:], float(np.sqrt(np.sum(res ** 2) / dof)), sol[:-2].reshape(-1, 2), corners


def corner_bias(rows):
    """Mean miss per corner in the board frame (what is left after averaging the wrist)."""
    acc = defaultdict(list)
    for r in rows:
        acc[(r["corner"], r["target_x_mm"], r["target_y_mm"])].append((r["miss_x_mm"], r["miss_y_mm"]))
    return {k: np.mean(v, axis=0) for k, v in acc.items()}


def fit_scale(bias):
    """
    Fit  c = b + S p  over the per-corner mean misses (p = target x/y, mm).
    Returns (b, S) or None with fewer than 3 non-collinear corners.
    """
    if len(bias) < 3:
        return None
    P = np.array([[k[1], k[2], 1.0] for k in bias])
    if np.linalg.matrix_rank(P) < 3:
        return None
    C = np.array(list(bias.values()))
    sol, *_ = np.linalg.lstsq(P, C, rcond=None)      # rows: Sx, Sy (as columns of C), offset
    S = sol[:2].T
    return sol[2], S


def summarize(rows):
    """Markdown report for a list of measured rows."""
    out = []
    p = out.append
    if not rows:
        return "No measured taps in the CSV.\n"
    p("# TCP tap test results\n")
    rms = rms_lateral(rows)
    verdict = "PASS" if rms <= TARGET_RMS_MM else "FAIL"
    p(f"**RMS lateral error: {rms:.2f} mm over {len(rows)} taps "
      f"(target <= {TARGET_RMS_MM:.1f} mm, ~1 mm to land on a 7 mm head): {verdict}**\n")

    p("## All taps\n")
    p("| label | spot | corner | wrist (deg) | miss x (mm) | miss y (mm) | lateral (mm) | height gap (mm) |")
    p("|---|---|---|---|---|---|---|---|")
    for r in rows:
        lat = math.hypot(r["miss_x_mm"], r["miss_y_mm"])
        gap = "" if math.isnan(r["height_gap_mm"]) else f"{r['height_gap_mm']:.1f}"
        p(f"| {r['label']} | {r['spot']} | {r['corner']} | {r['psi_deg']:.0f} | "
          f"{r['miss_x_mm']:+.2f} | {r['miss_y_mm']:+.2f} | {lat:.2f} | {gap} |")

    for key, title in (("label", "calibration"), ("spot", "board spot"), ("corner", "corner")):
        groups = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        if len(groups) > 1:
            p(f"\n## RMS by {title}\n")
            p(f"| {title} | taps | RMS lateral (mm) |")
            p("|---|---|---|")
            for k, g in sorted(groups.items()):
                p(f"| {k} | {len(g)} | {rms_lateral(g):.2f} |")

    gaps = [r["height_gap_mm"] for r in rows if not math.isnan(r["height_gap_mm"])]
    if gaps:
        p(f"\nHeight gap: mean {np.mean(gaps):+.2f} mm, spread {np.std(gaps):.2f} mm "
          "(constant offset = depth / tip length error; spread across corners = board tilt "
          "or intrinsics).")

    # per (label, spot) diagnosis
    groups = defaultdict(list)
    for r in rows:
        groups[(r["label"], r["spot"])].append(r)
    p("\n## Diagnosis\n")
    for (label, spot), g in sorted(groups.items()):
        p(f"### {label} / spot {spot}\n")
        fit = fit_tip_offset(g)
        if fit is None:
            p("- Tip offset: not testable (no corner was measured at 2 or more wrist angles).")
        else:
            d, resid, _, _ = fit
            size = float(np.hypot(*d))
            p(f"- Tip offset error d = ({d[0]:+.2f}, {d[1]:+.2f}) mm in tool0_ctrl x/y "
              f"({size:.2f} mm), fit residual {resid:.2f} mm.")
            if size > 1.0 and resid < max(0.5 * size, 0.5):
                p(f"  -> **the tip traces a circle: add ({d[0]:+.2f}, {d[1]:+.2f}) mm to the "
                  "screwdriver_frame x/y in static_tf_transform.py** (m: "
                  f"{d[0] / 1000:+.5f}, {d[1] / 1000:+.5f}).")
            else:
                p("  -> tip offset looks fine (small, or the misses do not rotate with the wrist).")
        bias = corner_bias(g)
        mean_c = np.mean(list(bias.values()), axis=0)
        spread = max(float(np.hypot(*(c - mean_c))) for c in bias.values())
        p(f"- Mean miss over corners (board frame): ({mean_c[0]:+.2f}, {mean_c[1]:+.2f}) mm; "
          f"corner-to-corner variation {spread:.2f} mm.")
        if np.hypot(*mean_c) > 1.0 and spread < 0.5 * np.hypot(*mean_c):
            p("  -> **same miss everywhere: camera transform (hand-eye) offset.** In the board "
              "frame; convert through the board pose before editing the camera TF.")
        sc = fit_scale(bias)
        if sc is not None:
            _, S = sc
            per100 = S * 100.0
            p(f"- Scale term (mm of miss per 100 mm from board center): "
              f"xx {per100[0, 0]:+.2f}, yy {per100[1, 1]:+.2f}, xy {per100[0, 1]:+.2f}, "
              f"yx {per100[1, 0]:+.2f}.")
            if max(abs(per100[0, 0]), abs(per100[1, 1])) > 0.5:
                p("  -> **miss grows toward the edges: check intrinsics, board square size, "
                  "and depth.**")
        p("")
    return "\n".join(out) + "\n"
