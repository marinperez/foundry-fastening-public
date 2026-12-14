"""Fallback screw-head finder for the cell, used only when head_rim / ring_guided_live find nothing (10 Dec).

Why: on 10 Dec, with the ring on the light grey plate, the hover frames failed every time ("no group of four screw
circles"). Two things, measured on the saved frame ~/screw_closeups/hover_fail.npz:
  * the depth fit put the ring centre ~5.5 mm off the bolt pattern (it flips between two answers ~7 mm apart), so
    the search annulus sat off the heads (one head on its outer edge, the band spilling onto the bright plate);
  * the ring face looked LIGHT grey in that light, so head_rim's tests tuned on the dark-face capture (head 50 grey
    levels brighter than the face, a dark gap round the head) accepted 1 rim of 4.
The heads were still the four brightest compact spots on the part. So this finder does not depend on the
annulus or on the face being dark:
  1. search a disc of SEARCH_RADIUS (40 mm) around the ring estimate: tolerates a ~10 mm centre error and stays
     inside the ring's edge (table / plate glare starts ~45 mm out);
  2. white top-hat (removes the smooth face brightness, light or dark) -> local maxima of head size;
  3. back-project each to the head-top plane and keep the 4 that form the bolt square (radius ~30 mm, 90 deg) in
     millimetres, nearest the ring estimate;
  4. refine each centre with a rim ellipse fit (edges that get darker going outward, radius held to the predicted
     head size); if that fit fails, the top-hat weighted centroid is used (the rim fit is noted).
Pure OpenCV / NumPy: testable on saved frames.
"""
import itertools
import math

import cv2
import numpy as np

from screw_perception.screw_heads import HEAD_HEIGHT, pixel_ray, ray_plane

BOLT_RADIUS = 0.030          # m, bolt circle radius of the ring's 4 screws (head_rim measured 30.44 mm, peaks 29-30)
BOLT_TOL = 0.003             # m, each head's distance from the square's centre may differ this much (real: 0.9 mm)
SIDE_TOL = 0.10              # relative: sides of the square (real: 2 %)
HEAD_RADIUS = 0.0042         # m, visible head (close-ups 10 Dec: 8.3-8.7 mm diameter)
MAX_CENTRE_OFF = 0.012       # m, square centre vs ring estimate
N_PEAKS = 16
RIM_MAX_RMS = 0.8            # px: a rim refit worse than this is not trusted (true heads 0.46-0.59, mixed fits 0.8-1.5)
SEARCH_RADIUS = BOLT_RADIUS + 0.010   # m around the ring estimate: heads at 30 mm + up to ~10 mm centre error, and
                                      # inside the ring's edge (glare off the table / plate starts at ~45 mm)


def _ring_disc(part, K, R, t):
    """Pixel centre and radius of the search disc around the ring estimate (SEARCH_RADIUS, at most the ring)."""
    c = part.center
    cam = R.T @ (c - t)
    u, v = K[0, 0] * cam[0] / cam[2] + K[0, 2], K[1, 1] * cam[1] / cam[2] + K[1, 2]
    radius = min(SEARCH_RADIUS, max(part.radius, BOLT_RADIUS + 0.004))
    return u, v, K[0, 0] * radius / cam[2], cam[2]


def _refine(gray, u, v, r):
    """Rim ellipse fit around (u, v) at predicted radius r (head_detect's polarity fit). None if it fails."""
    try:
        from screw_align.head_detect import edge_maps, fit_head_edge
    except Exception:                       # screw_align not built: centroid only
        return None
    half = int(2.2 * r) + 4
    x0, y0 = max(0, int(u) - half), max(0, int(v) - half)
    crop = gray[y0:int(v) + half + 1, x0:int(u) + half + 1]
    maps = edge_maps(crop)
    fit = fit_head_edge(crop, u - x0, v - y0, r, maps)
    for _ in range(4):
        if fit is None:
            return None
        (fx, fy), _, _ = fit["ellipse"]
        nxt = fit_head_edge(crop, fx, fy, r, maps)
        if nxt is None:
            break
        moved = math.hypot(nxt["ellipse"][0][0] - fx, nxt["ellipse"][0][1] - fy)
        fit = nxt
        if moved < 0.05:
            break
    if fit is None or not (0.7 * r < fit["r"] < 1.35 * r):
        return None
    (fx, fy), _, _ = fit["ellipse"]
    return fx + x0, fy + y0, fit


def refine_spot(gray, p, r_px):
    """A bright spot -> the best-fitting head rim near it, as find_heads_bright refines its group. Returns (x, y)."""
    fits = [_refine(gray, p["x"] + 0.35 * r_px * dx, p["y"] + 0.35 * r_px * dy, r_px)
            for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]
    fits = [f for f in fits if f is not None and f[2]["rms"] <= RIM_MAX_RMS
            and math.hypot(f[0] - p["x"], f[1] - p["y"]) < 0.8 * r_px]
    if not fits:
        return p["x"], p["y"]
    x, y, _ = min(fits, key=lambda f: f[2]["rms"])
    return x, y


def find_heads_bright(image, part, K, R, t):
    """Returns (group or None, info). group = 4 dicts {x, y, r, quality, rms} (full-image px), the same shape as
    head_rim.find_heads' group; info = dict for the debug image / log (peaks, chosen, why)."""
    h, w = image.shape[:2]
    u0, v0, rad, depth = _ring_disc(part, K, R, t)
    if depth <= 0.05:
        return None, {"why": "ring behind the camera"}
    r_px = K[0, 0] * HEAD_RADIUS / depth
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    x0, y0 = max(0, int(u0 - rad)), max(0, int(v0 - rad))
    x1, y1 = min(w, int(u0 + rad) + 1), min(h, int(v0 + rad) + 1)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return None, {"why": "ring not in the image"}
    k = int(2 * round(2.5 * r_px) + 1)
    tophat = cv2.morphologyEx(cv2.GaussianBlur(crop, (0, 0), 1.0), cv2.MORPH_TOPHAT,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    # size-aware: mean top-hat over a disc of 0.8 x the head radius. A full-size head beats the small bright blob
    # seen beside each head (part of the screw below it), which a narrow peak filter could pick instead.
    rk = max(2, int(round(0.8 * r_px)))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rk + 1, 2 * rk + 1)).astype(np.float32)
    smooth = cv2.filter2D(tophat.astype(np.float32), -1, disc / disc.sum())
    yy, xx = np.mgrid[0:crop.shape[0], 0:crop.shape[1]]
    smooth[np.hypot(xx + x0 - u0, yy + y0 - v0) > rad] = 0
    peaks, work = [], smooth.copy()
    for _ in range(N_PEAKS):
        _, mx, _, (px, py) = cv2.minMaxLoc(work)
        if mx <= 3.0:
            break
        m = (np.hypot(xx - px, yy - py) < r_px) & (tophat > 0)
        wgt = tophat[m].astype(np.float64)
        cu = float((xx[m] * wgt).sum() / wgt.sum()) + x0 if wgt.sum() > 0 else px + x0
        cv = float((yy[m] * wgt).sum() / wgt.sum()) + y0 if wgt.sum() > 0 else py + y0
        peaks.append({"x": cu, "y": cv, "strength": float(mx), "r": r_px})
        cv2.circle(work, (px, py), int(1.6 * r_px) + 1, 0, -1)
    if len(peaks) < 4:
        return None, {"why": f"only {len(peaks)} bright spots near the ring", "peaks": peaks}

    n, d = part.normal, part.d - HEAD_HEIGHT
    for p in peaks:
        p["P"] = ray_plane(t, R @ pixel_ray(K, p["x"], p["y"]), n, d)
    best = None
    for combo in itertools.combinations(range(len(peaks)), 4):
        P = np.array([peaks[i]["P"] for i in combo])
        c = P.mean(axis=0)
        rads = np.linalg.norm(P - c, axis=1)
        if np.ptp(rads) > BOLT_TOL or abs(rads.mean() - BOLT_RADIUS) > BOLT_TOL:
            continue
        dist = sorted(np.linalg.norm(P[i] - P[j]) for i, j in itertools.combinations(range(4), 2))
        side, diag = np.mean(dist[:4]), np.mean(dist[4:])
        if max(abs(x - side) for x in dist[:4]) > SIDE_TOL * side or abs(diag / side - math.sqrt(2)) > 0.08 * math.sqrt(2):
            continue
        off = np.linalg.norm((c - part.center) - ((c - part.center) @ n) * n)
        if off > MAX_CENTRE_OFF:
            continue
        score = np.ptp(rads) + max(abs(x - side) for x in dist[:4]) + 0.3 * off \
            - 0.0002 * sum(peaks[i]["strength"] for i in combo)
        if best is None or score < best[0]:
            best = (score, combo, off, rads.mean())
    if best is None:
        return None, {"why": f"no square of 4 bright spots (bolt radius {BOLT_RADIUS * 1000:.0f} mm) among "
                             f"{len(peaks)} candidates", "peaks": peaks}
    _, combo, off, mean_r = best
    group, refined = [], 0
    for i in combo:
        p = peaks[i]
        # rim fit from the spot and 4 probes 0.35 r around it; keep the best-fitting rim (as head_rim does)
        fits = [_refine(gray, p["x"] + 0.35 * r_px * dx, p["y"] + 0.35 * r_px * dy, r_px)
                for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]
        fits = [f for f in fits if f is not None and f[2]["rms"] <= RIM_MAX_RMS
                and math.hypot(f[0] - p["x"], f[1] - p["y"]) < 0.8 * r_px]
        if fits:
            x, y, f = min(fits, key=lambda f: f[2]["rms"])
            rms = f["rms"]
            refined += 1
        else:
            x, y, rms = p["x"], p["y"], float("nan")
        group.append({"x": x, "y": y, "r": r_px, "quality": p["strength"], "rms": rms})
    # the refined centres must still form the bolt square: a wrong group is worse than none
    P = np.array([ray_plane(t, R @ pixel_ray(K, g["x"], g["y"]), n, d) for g in group])
    rads = np.linalg.norm(P - P.mean(axis=0), axis=1)
    dist = sorted(np.linalg.norm(P[i] - P[j]) for i, j in itertools.combinations(range(4), 2))
    side = np.mean(dist[:4])
    if np.ptp(rads) > BOLT_TOL or max(abs(x - side) for x in dist[:4]) > SIDE_TOL * side:
        return None, {"why": "the refined heads no longer form the bolt square", "peaks": peaks}
    return group, {"why": "", "peaks": peaks, "refined": refined, "centre_off_mm": off * 1000,
                   "bolt_radius_mm": float(rads.mean()) * 1000}
