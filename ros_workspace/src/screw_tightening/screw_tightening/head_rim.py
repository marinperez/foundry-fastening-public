"""Screw-head centres from the head's rim (pure OpenCV / NumPy, no ROS: testable on saved images).

Why (measured 10 Dec on rgbd_capture.npz, 2 grey levels of sensor noise + JPEG 95, nothing moving): the Hough
centres that ring_guided_live.refine_screw_center starts from jump up to 9 px (3.4 mm) between frames, because each
head is a bright disc inside a dark counterbore and Hough picks the disc, the dark ring or a lit piece of the
counterbore wall at random (radii 7-17 px for the same ~11 px head). refine_screw_center re-fits whatever circle
Hough chose (edges within 0.75-1.25 x THAT radius, any polarity, one pass, falls back to the Hough centre), so the
jump passes straight through.

Here the Hough circles (ring_guided_live.find_candidates) are only SEEDS. For each seed:
  * the radius is predicted from geometry (head size, camera distance), not taken from Hough;
  * rim edge pixels = Canny edges 0.7-1.35 r from the current centre where brightness FALLS going outward AND the
    pixel just outside is darker than the face around the head (the shadow gap round the head). That rejects
    the socket and glints (dark inside), and a lit counterbore wall (outside it is the face, not the gap);
  * a geometric circle fit (Huber), re-centred until it moves < 0.02 px, so the result does not depend on the seed;
  * a rim must converge, have edges in >= RIM_MIN_SECTORS of 12 sectors and a radius 0.8-1.3 x predicted, and the
    rim finally kept for a head must have rms <= RIM_MAX_RMS. Otherwise nothing: NO fall back to the Hough centre.
Each rim is also re-converged from 4 probes 0.35 r around it, and per head the best fit (lowest rms) is kept: a lit
wall can give a second, worse-fitting rim 2-3 px away, and noise must not flip between the two.
If only three heads are found, the fourth is SEEDED from the bolt pattern (opposite heads share a midpoint); it is
still only accepted if a real rim converges there.
Then ring_guided_live.choose_four (unchanged) picks the group.
Result on the capture: per-head jitter max 0.39 px (0.14 mm) instead of 9.4 px; 159/160 perturbed frames found the
right four (old: 155/160 + the unperturbed frame failed), 0 wrong groups; bolt circle 30.44 +- 0.01 mm (old 30.0
+- 0.56) and the heads sit within 0.41 mm of an ideal square (old up to 2.1 mm).
"""
import itertools
import math

import cv2
import numpy as np

from screw_perception.ring_guided_live import choose_four, find_candidates
from screw_perception.screw_heads import HEAD_HEIGHT, pixel_ray, ray_plane

RIM_RADIUS = 0.00385       # m, radius of the bright head disc as the camera sees it (M4 head 3.5 mm + blur);
                           # measured 11.1-11.7 px at 0.26 m on the capture. The fitted radius stays free (0.8-1.3x).
RIM_MIN_SECTORS = 6        # of 12: rim edges must cover at least half the circle (one side may be a lit wall)
RIM_MAX_RMS = 1.0          # px, fitted rims on the capture: 0.37-0.48; mixed head + wall fits: ~1.5
RIM_MIN_POINTS = 15
GAP_OFFSET = 2.0           # px outward from the edge where the dark gap is sampled
GAP_MARGIN = -25.0         # grey levels: outside the edge may be at most 25 brighter than the face (dark gap on a grey
                           # face, or a dark textured face; a lit wall -> face edge is handled by best-rms per head)
PROBE = 0.35               # x r: probes around each converged rim
HEAD_CONTRAST = 50.0       # grey levels: median inside the rim (0.8 r) must be this much brighter than the face


def predicted_radius_px(K, R, t, normal, d, u, v, radius_m=RIM_RADIUS):
    """Image radius of a head whose top centre is seen at pixel (u, v): ray x head-top plane, then f r / z."""
    ray = R @ pixel_ray(K, u, v)
    p = ray_plane(t, ray, normal, d - HEAD_HEIGHT)
    z = float(R[:, 2] @ (p - t))
    return K[0, 0] * radius_m / max(z, 1e-3)


def edge_maps(gray):
    """Canny edges (as point lists) and the intensity gradient of a blurred grey crop."""
    ys, xs = np.nonzero(cv2.Canny(gray, 40, 120))
    return (xs, ys, cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))


def _circle_fit(pts, cx, cy, r0):
    """Geometric circle fit (Gauss-Newton, Huber 1 px) from (cx, cy, r0). Returns cx, cy, r, residuals."""
    c = np.array([cx, cy, r0], float)
    for _ in range(15):
        d = pts - c[:2]
        rho = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
        res = rho - c[2]
        w = np.minimum(1.0, 1.0 / np.maximum(np.abs(res), 1e-9))
        J = np.column_stack([-d[:, 0] / rho, -d[:, 1] / rho, -np.ones(len(pts))])
        step = np.linalg.lstsq(J * w[:, None], -res * w, rcond=None)[0]
        c += step
        if math.hypot(step[0], step[1]) < 1e-3:
            break
    d = pts - c[:2]
    return c[0], c[1], c[2], np.hypot(d[:, 0], d[:, 1]) - c[2]


def rim_points(gray, maps, cx, cy, r):
    """Edge pixels of a bright head against its dark shadow gap, around (cx, cy). Crop pixels, float (N, 2)."""
    xs, ys, gx, gy = maps
    d = np.hypot(xs - cx, ys - cy)
    k = (d > 0.7 * r) & (d < 1.35 * r)
    xs, ys, d = xs[k], ys[k], d[k]
    if len(xs) == 0:
        return np.zeros((0, 2))
    ux, uy = (xs - cx) / np.maximum(d, 1e-6), (ys - cy) / np.maximum(d, 1e-6)
    k = gx[ys, xs] * ux + gy[ys, xs] * uy < -10.0                    # brightness falls going outward
    xs, ys, ux, uy = xs[k], ys[k], ux[k], uy[k]
    h, w = gray.shape
    # face level: median grey in an annulus 1.7-2.4 r around the head (local window only)
    R2 = int(math.ceil(2.4 * r)) + 1
    x0, x1, y0, y1 = max(0, int(cx) - R2), min(w, int(cx) + R2 + 1), max(0, int(cy) - R2), min(h, int(cy) + R2 + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dd = np.hypot(xx - cx, yy - cy)
    ring = gray[y0:y1, x0:x1][(dd > 1.7 * r) & (dd < 2.4 * r)]
    if ring.size < 20:
        return np.zeros((0, 2))
    face = float(np.median(ring))
    rim_points.face = face
    ox = np.clip(np.rint(xs + GAP_OFFSET * ux).astype(int), 0, w - 1)
    oy = np.clip(np.rint(ys + GAP_OFFSET * uy).astype(int), 0, h - 1)
    k = gray[oy, ox] < face - GAP_MARGIN                                # outside the edge: the dark gap, not the face
    return np.column_stack([xs[k], ys[k]]).astype(float)


def fit_rim(gray, maps, cx, cy, r, max_rms=RIM_MAX_RMS):
    """Converged rim near (cx, cy) for a head of predicted radius r (crop pixels), or None.
    max_rms=None: no rms limit (a first fit that may sit on a head + lit-wall mix; its probes can find the real rim).
    Returns dict x, y, r (fitted), rms (px), sectors (of 12), n (edge pixels used)."""
    fit, moved = None, float("inf")
    for _ in range(8):
        pts = rim_points(gray, maps, cx, cy, r)
        if len(pts) < RIM_MIN_POINTS:
            return None
        sectors = len(np.unique(np.floor(np.mod(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx), 2 * math.pi)
                                         / (2 * math.pi) * 12).astype(int)))
        if sectors < RIM_MIN_SECTORS:
            return None
        nx, ny, nr, res = _circle_fit(pts, cx, cy, r)
        inl = np.abs(res) < max(1.0, 2.5 * float(np.median(np.abs(res))))
        if inl.sum() < RIM_MIN_POINTS:
            return None
        nx, ny, nr, res = _circle_fit(pts[inl], nx, ny, nr)
        moved = math.hypot(nx - cx, ny - cy)
        cx, cy = nx, ny
        fit = {"x": nx, "y": ny, "r": nr, "rms": float(np.sqrt(np.mean(res ** 2))), "sectors": sectors,
               "n": int(inl.sum()), "face": rim_points.face}
        if moved < 0.02:
            break
    if fit is not None:
        h, w = gray.shape
        R1 = int(math.ceil(fit["r"])) + 1
        cx0, cy0 = int(fit["x"]), int(fit["y"])
        x0, x1, y0, y1 = max(0, cx0 - R1), min(w, cx0 + R1 + 1), max(0, cy0 - R1), min(h, cy0 + R1 + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        inside = gray[y0:y1, x0:x1][np.hypot(xx - fit["x"], yy - fit["y"]) < 0.8 * fit["r"]]
        fit["contrast"] = float(np.median(inside)) - fit["face"] if inside.size else 0.0
        if fit["contrast"] < HEAD_CONTRAST:
            return None                                  # not a bright metal head (face texture, shadow)
    if fit is None or moved > 0.3 or not (0.8 * r < fit["r"] < 1.3 * r) or \
            (max_rms is not None and fit["rms"] > max_rms):
        return None
    return fit


def find_heads(image, mask, outer, center, K, R, t, normal, d, pad=35):
    """The four screw heads in a colour image, centres from their rims.

    mask: annulus mask (uint8, image size) where heads may be; outer: its outline (for choose_four); center: ring
    centre pixel; (K, R, t): camera; (normal, d): face plane in the same frame as t.
    Returns (group or None, seeds, rims): group = 4 dicts {x, y, r, quality, rim_r, rms, sectors} (full-image px,
    r = predicted rim radius), seeds = the Hough candidates used as seeds, rims = every head rim found."""
    h, w = image.shape[:2]
    ys, xs = np.where(mask > 0)
    if len(xs) < 50:
        raise RuntimeError("the ring is not (fully) in the camera image")
    x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x1, y1 = min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1)
    crop = image[y0:y1, x0:x1]
    gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    maps = edge_maps(gray)

    def inside(u, v):
        return 0 <= u < w and 0 <= v < h and mask[int(round(min(v, h - 1))), int(round(min(u, w - 1)))] > 0

    seeds = []
    for c in find_candidates(crop):
        u, v = c["x"] + x0, c["y"] + y0
        if inside(u, v):
            seeds.append({**c, "x": u, "y": v})

    fits = []

    def converge(seed_list):
        for s in seed_list:
            r = predicted_radius_px(K, R, t, normal, d, s["x"], s["y"])
            first = fit_rim(gray, maps, s["x"] - x0, s["y"] - y0, r, max_rms=None)
            if first is None:
                continue
            probes = [first] + [fit_rim(gray, maps, first["x"] + PROBE * r * dx, first["y"] + PROBE * r * dy, r,
                                        max_rms=None)
                                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            for f in probes:
                if f is not None:
                    fits.append({**f, "x": f["x"] + x0, "y": f["y"] + y0, "r_pred": r, "quality": s["quality"]})

    def best_per_head():
        heads = []
        for f in sorted(fits, key=lambda f: f["rms"]):
            if not inside(f["x"], f["y"]):
                continue
            if any(math.hypot(o["x"] - f["x"], o["y"] - f["y"]) < 0.6 * f["r_pred"] for o in heads) or \
                    f["rms"] > RIM_MAX_RMS:
                # same head with a better rim already kept, or the best this head has is a poor (mixed) fit
                continue
            heads.append({"x": f["x"], "y": f["y"], "r": f["r_pred"], "quality": f["quality"], "rim_r": f["r"],
                          "rms": f["rms"], "sectors": f["sectors"]})
        return heads

    converge(seeds)
    heads = best_per_head()
    if 3 <= len(heads) < 8:
        # Hough missed a head: b's neighbours a, c predict the opposite corner at a + c - b (only a seed)
        extra = []
        for a, b, c in itertools.permutations(heads, 3):
            if id(a) < id(c):
                u, v = a["x"] + c["x"] - b["x"], a["y"] + c["y"] - b["y"]
                if inside(u, v) and all(math.hypot(u - o["x"], v - o["y"]) > o["r"] for o in heads):
                    extra.append({"x": u, "y": v, "quality": 0.0})
        if extra:
            converge(extra)
            heads = best_per_head()
    group, _ = choose_four(heads, center, outer)
    return group, seeds, heads
