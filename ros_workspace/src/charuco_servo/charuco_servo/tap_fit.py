#!/usr/bin/env python3
"""
tap_fit: turn tap-test rows into transform corrections.

  ros2 run charuco_servo tap_fit                    # every row in ~/docs/tcp_tap_results.csv
  ros2 run charuco_servo tap_fit --label cam        # only rows from one calibration state

Model, per tap (board-frame mm), after removing the controller's own tracking error
(where the controller put the tip vs the target, from the ctrl_tip_* columns):

    miss = c[spot] + A(psi) @ e         A(psi) = [[cos, -sin], [-sin, -cos]]

  e        tip-offset error, in screwdriver_frame axes, the same for every tap. Shows up as the
           tip tracing a circle when the wrist spins. Fix: add it to the screwdriver_frame
           translation in static_tf_transform.py.
  c[spot]  camera-chain offset (hand-eye, intrinsics, depth) at each board spot. The same at
           every spot -> hand-eye offset; growing toward the edges of the work area ->
           intrinsics / board size / depth.
  e_z      tip length error = controller height - measured height (+ = tip is longer than TF says).

Taps at one spot need at least two different wrist angles to separate e from c.
"""
import argparse
import csv
import math
import os

import numpy as np

DEFAULT_CSV = os.path.expanduser("~/docs/tcp_tap_results.csv")


def num(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return math.nan


def main():
    p = argparse.ArgumentParser(description="Fit tip-offset and camera-chain errors to tap-test rows.")
    p.add_argument("--csv", default=DEFAULT_CSV)
    p.add_argument("--label", default=None, help="only rows with this label")
    p.add_argument("--raw", action="store_true", help="do not remove the controller tracking error")
    a, _ = p.parse_known_args()

    with open(a.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if a.label:
        rows = [r for r in rows if r.get("label") == a.label]

    taps = []
    for r in rows:
        mx, my, psi = num(r, "miss_x_mm"), num(r, "miss_y_mm"), num(r, "psi_deg")
        if any(math.isnan(v) for v in (mx, my, psi)):
            continue
        tx = num(r, "ctrl_tip_x_mm") - num(r, "target_x_mm")
        ty = num(r, "ctrl_tip_y_mm") - num(r, "target_y_mm")
        track = (0.0, 0.0) if a.raw or math.isnan(tx) or math.isnan(ty) else (tx, ty)
        taps.append(dict(spot=r.get("spot", "?"), corner=r.get("corner", "?"), psi=psi,
                         raw=(mx, my), m=(mx - track[0], my - track[1]),
                         gap=num(r, "height_gap_mm"), ctrl_z=num(r, "ctrl_tip_z_mm")))
    if not taps:
        raise SystemExit(f"no usable rows in {a.csv}" + (f" with label {a.label}" if a.label else ""))

    spots = sorted({t["spot"] for t in taps})
    angles_per_spot = {s: {round(t["psi"]) % 360 for t in taps if t["spot"] == s} for s in spots}
    fit_e = any(len(v) >= 2 for v in angles_per_spot.values())
    ncol = 2 * len(spots) + (2 if fit_e else 0)
    A, b = [], []
    for t in taps:
        k = spots.index(t["spot"])
        c, s = math.cos(math.radians(t["psi"])), math.sin(math.radians(t["psi"]))
        r1, r2 = [0.0] * ncol, [0.0] * ncol
        r1[2 * k], r2[2 * k + 1] = 1.0, 1.0
        if fit_e:
            r1[-2:], r2[-2:] = [c, -s], [-s, -c]
        A += [r1, r2]
        b += list(t["m"])
    A, b = np.array(A), np.array(b)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    resid = (A @ x - b).reshape(-1, 2)
    e = x[-2:] if fit_e else np.zeros(2)

    # tip length
    dz = [t["ctrl_z"] - t["gap"] for t in taps if not (math.isnan(t["gap"]) or math.isnan(t["ctrl_z"]))]
    e_z = float(np.mean(dz)) if dz else math.nan

    # accuracy now, and predicted after fixing the tip offset
    raw = np.array([t["raw"] for t in taps])
    fixed = []
    for t in taps:
        c, s = math.cos(math.radians(t["psi"])), math.sin(math.radians(t["psi"]))
        fixed.append(np.array(t["raw"]) - np.array([[c, -s], [-s, -c]]) @ e)
    fixed = np.array(fixed)
    rms = lambda v: float(np.sqrt(np.mean(np.sum(v ** 2, axis=1))))

    print(f"\n{len(taps)} taps, spots {spots}" + (f", label {a.label}" if a.label else ""))
    print("\n| spot | corner | wrist (deg) | miss x | miss y | lateral | after tip fix only |")
    print("|---|---|---|---|---|---|---|")
    for t, f in zip(taps, fixed):
        print(f"| {t['spot']} | {t['corner']} | {t['psi']:.0f} | {t['raw'][0]:+.2f} | {t['raw'][1]:+.2f} | "
              f"{np.hypot(*t['raw']):.2f} | {np.hypot(*f):.2f} |")

    cal = np.array([t["m"] for t in taps])
    print(f"\nRMS lateral miss now:                    {rms(raw):.2f} mm   (target <= 2 mm, ~1 mm for a 7 mm head)")
    print(f"  ...without the arm's own tracking error: {rms(cal):.2f} mm   (what --refine removes)")
    if fit_e:
        print(f"  ...and with the tip + camera fixes:     {rms(resid):.2f} mm   (predicted, this data)")
        print(f"\nTip-offset error e (screwdriver_frame axes): x {e[0]:+.2f} mm, y {e[1]:+.2f} mm"
              + (f", z {e_z:+.2f} mm" if not math.isnan(e_z) else ""))
        print("  -> add these to the screwdriver_frame translation in static_tf_transform.py")
    else:
        print("\nOnly one wrist angle per spot: cannot separate the tip offset from the camera chain."
              "\nRun --wrist-deg 0 90 180 at least at one spot.")
        if not math.isnan(e_z):
            print(f"Tip length error z {e_z:+.2f} mm (add to screwdriver_frame z)")
    print("\nCamera-chain offset per spot (board mm):")
    for k, s in enumerate(spots):
        print(f"  {s}: ({x[2 * k]:+.2f}, {x[2 * k + 1]:+.2f})   wrist angles {sorted(angles_per_spot[s])}")
    if len(spots) > 1:
        C = x[:2 * len(spots)].reshape(-1, 2)
        print(f"  spread between spots: {np.ptp(C, axis=0).round(2)} mm "
              "(small = one constant hand-eye offset; large = position-dependent error)")
    print(f"Leftover (noise, scale, tilt) RMS: {rms(resid):.2f} mm")


if __name__ == "__main__":
    main()
