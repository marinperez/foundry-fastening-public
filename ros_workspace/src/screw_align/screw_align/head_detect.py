"""Find ONE screw head near a predicted pixel. Pure OpenCV / NumPy, no ROS, so it can be tested on saved images.

    find_head(image_bgr, (u, v), r_px, search_px) -> HeadObs or None

Pipeline (classical vision only):
  1. candidates: the teammates' tested detector (ring_guided_live.find_candidates: CLAHE + Hough circles, kept only
     if the head looks bright/metallic), run on a crop around the prediction; if it finds nothing, our own Hough pass
     without the brightness test (lower confidence). Kept: radius 0.6-1.6 x the predicted radius, within search_px.
  2. precise centre: sub-pixel ELLIPSE fit to the head's edge (Canny edges in an annulus 0.7-1.3 r around the
     candidate, outliers dropped and refitted). From the hover the camera sees the head ~20 deg off axis, so an
     ellipse fits better than a circle. Requires edges around at least 7 of 12 sectors.
  3. hex socket: the dark region inside the head (Otsu threshold inside 0.6 r). If its centroid agrees with the
     ellipse centre (within 0.2 r) the two are averaged and confidence is high; if not, the ellipse centre is used.
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

HEAD_RADIUS_M = 0.0042          # visible head on the ring's M4x12 screws: 8.3-8.7 mm measured from close-ups (10 Dec)

try:                            # the teammates' tested candidate finder (screw_perception)
    from screw_perception.ring_guided_live import find_candidates as _their_candidates
except Exception:               # pragma: no cover - keeps the module importable on its own
    _their_candidates = None


@dataclass
class HeadObs:
    u: float                    # final centre, full-image pixels
    v: float
    r: float                    # mean ellipse radius, px
    conf: float                 # 0..1
    ellipse: tuple              # ((cx, cy), (width, height), angle) as cv2.fitEllipse, full-image px
    socket: tuple = None        # (sx, sy) or None
    source: str = ""            # "theirs" / "own"
    notes: list = field(default_factory=list)


def _own_candidates(crop, r_lo, r_hi):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    out = []
    for param2 in (14, 20, 26):
        circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.1, minDist=max(6, int(r_lo)),
                                   param1=100, param2=param2,
                                   minRadius=max(3, int(r_lo)), maxRadius=int(math.ceil(r_hi)))
        if circles is not None:
            out += [{"x": float(x), "y": float(y), "r": float(r), "quality": 0.0} for x, y, r in circles[0]]
    return out


def _ellipse_residual(pts, ellipse):
    """Approximate signed distance (px) of points from the ellipse."""
    (cx, cy), (w, h), ang = ellipse
    a, b = max(w / 2.0, 1e-6), max(h / 2.0, 1e-6)
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    d = pts - np.array([cx, cy])
    x = d[:, 0] * c + d[:, 1] * s
    y = -d[:, 0] * s + d[:, 1] * c
    rho = np.sqrt((x / a) ** 2 + (y / b) ** 2)
    return (rho - 1.0) * 0.5 * (a + b)


def edge_maps(gray):
    """Canny edges and the intensity gradient of a (blurred) crop, computed once per frame."""
    return cv2.Canny(gray, 40, 120), cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)


def fit_head_edge(gray, cx, cy, r, maps=None):
    """Sub-pixel ellipse on the head rim around (cx, cy). gray: blurred crop. Returns dict or None.

    Only edge pixels whose brightness FALLS going outward are used (bright metal head -> darker surroundings):
    that rejects the socket and glare edges inside the head (dark inside) and the outer side of any shadow ring."""
    edges, gx, gy = maps if maps is not None else edge_maps(gray)
    ys, xs = np.nonzero(edges)
    d = np.hypot(xs - cx, ys - cy)
    keep = (d > 0.75 * r) & (d < 1.25 * r)
    xs, ys, d = xs[keep], ys[keep], d[keep]
    radial = (gx[ys, xs] * (xs - cx) + gy[ys, xs] * (ys - cy)) / np.maximum(d, 1e-6)
    keep = radial < -10.0
    pts = np.column_stack([xs[keep], ys[keep]]).astype(np.float64)
    if len(pts) < 20:
        return None
    angles = np.mod(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx), 2 * math.pi)
    coverage = len(np.unique(np.floor(angles / (2 * math.pi) * 12).astype(int)))
    if coverage < 7:
        return None
    ellipse, res = None, None
    for _ in range(4):
        ellipse = cv2.fitEllipse(pts.astype(np.float32))
        res = _ellipse_residual(pts, ellipse)
        bound = max(1.2, 2.5 * float(np.median(np.abs(res))))
        inl = np.abs(res) < bound
        if inl.all() or inl.sum() < 20:
            break
        pts, res = pts[inl], res[inl]
    (ex, ey), (w, h), _ = ellipse
    mean_r = 0.25 * (w + h)
    if not (0.6 * r < mean_r < 1.4 * r) or min(w, h) < 0.6 * max(w, h):
        return None
    return {"ellipse": ellipse, "rms": float(np.sqrt(np.mean(res ** 2))), "coverage": coverage,
            "n": len(pts), "r": mean_r}


def find_socket(gray, cx, cy, r):
    """Centroid of the dark hex socket inside the head, or None. gray: crop, (cx, cy, r) in crop px."""
    rr = 0.6 * r
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    disk = np.hypot(xx - cx, yy - cy) < rr
    vals = gray[disk]
    if vals.size < 30:
        return None
    t, _ = cv2.threshold(vals.reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = ((gray < t) & disk).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contrast = float(np.mean(vals[vals >= t]) - np.mean(vals[vals < t])) if (vals < t).any() and (vals >= t).any() else 0.0
    if contrast < 25:
        return None
    n, lab, stats, cents = cv2.connectedComponentsWithStats(dark, connectivity=8)
    best = None
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if not ((0.12 * r) ** 2 * math.pi < area < (0.6 * r) ** 2 * math.pi):
            continue
        sx, sy = cents[i]
        dist = math.hypot(sx - cx, sy - cy)
        if dist < 0.35 * r and (best is None or dist < best[2]):
            best = (float(sx), float(sy), dist)
    return None if best is None else best[:2]


def find_head(image, pred_uv, r_px, search_px=None):
    """The screw head nearest the prediction. image: BGR full frame. Returns HeadObs or None."""
    H, W = image.shape[:2]
    pu, pv = float(pred_uv[0]), float(pred_uv[1])
    search = float(search_px) if search_px else max(3.0 * r_px, 40.0)
    half = int(math.ceil(search + 1.6 * r_px + 8))
    x0, y0 = max(0, int(pu) - half), max(0, int(pv) - half)
    x1, y1 = min(W, int(pu) + half + 1), min(H, int(pv) + half + 1)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    crop = image[y0:y1, x0:x1]
    lu, lv = pu - x0, pv - y0
    r_lo, r_hi = 0.6 * r_px, 1.6 * r_px

    def gate(cands):
        out = [c for c in cands if r_lo <= c["r"] <= r_hi and math.hypot(c["x"] - lu, c["y"] - lv) <= search]
        return sorted(out, key=lambda c: math.hypot(c["x"] - lu, c["y"] - lv) / max(r_px, 1) - c.get("quality", 0))

    source, cands = "theirs", []
    if _their_candidates is not None:
        try:
            cands = gate(_their_candidates(crop))
        except Exception:
            cands = []
    if not cands:
        source, cands = "own", gate(_own_candidates(crop, r_lo, r_hi))

    gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    maps = edge_maps(gray)
    best = None
    seeds = [{"x": lu, "y": lv, "r": r_px, "quality": 0.0, "seed": True}] + cands[:4]
    for c in seeds:
        # The edge window uses the PREDICTED radius (known head size and distance), not the candidate's or the
        # fit's: otherwise the fit can drift outwards onto a larger concentric edge (counterbore, washer).
        fit = fit_head_edge(gray, c["x"], c["y"], r_px, maps)
        for _ in range(4):           # re-centre the edge window on the fit itself until it stops moving, so the
            if fit is None:          # result does not depend on where the rough candidate circle landed
                break
            (fx, fy), _, _ = fit["ellipse"]
            nxt = fit_head_edge(gray, fx, fy, r_px, maps)
            if nxt is None:
                break
            moved = math.hypot(nxt["ellipse"][0][0] - fx, nxt["ellipse"][0][1] - fy)
            fit = nxt
            if moved < 0.05:
                break
        if fit is None or not (0.75 * r_px < fit["r"] < 1.3 * r_px):
            continue
        (ex, ey), _, _ = fit["ellipse"]
        sock = find_socket(gray, ex, ey, fit["r"])
        notes = []
        cx, cy = ex, ey
        agree = sock is not None and math.hypot(sock[0] - ex, sock[1] - ey) < 0.2 * fit["r"]
        if agree:
            cx, cy = 0.5 * (ex + sock[0]), 0.5 * (ey + sock[1])
        elif sock is not None:
            notes.append("socket off-centre")
        conf = (fit["coverage"] / 12.0) * math.exp(-fit["rms"] / 1.5) * (1.0 if agree else 0.85)
        dist = math.hypot(cx - lu, cy - lv) / max(r_px, 1.0)
        score = conf - 0.1 * dist
        if best is None or score > best[0]:
            (w_, h_), ang = fit["ellipse"][1], fit["ellipse"][2]
            best = (score, HeadObs(
                u=cx + x0, v=cy + y0, r=fit["r"], conf=float(conf),
                ellipse=((ex + x0, ey + y0), (w_, h_), ang),
                socket=None if sock is None else (sock[0] + x0, sock[1] + y0),
                source="prediction" if c.get("seed") else source, notes=notes))
    return None if best is None else best[1]


def predicted_radius_px(fx, depth_m, radius_m=HEAD_RADIUS_M):
    return fx * radius_m / max(depth_m, 1e-3)
