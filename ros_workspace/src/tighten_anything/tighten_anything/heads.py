"""Screw heads on the part's top: any number, any layout (no ROS: testable on saved captures).

One colour frame (find_heads):
  1. search area = the top's outline (top_face.Top) grown by EDGE_MARGIN, projected into the image at head height;
  2. seeds = Hough circles (ring_guided_live.find_candidates, the tested finder) + the brightest compact spots of head
     size (white top-hat; catches heads Hough misses);
  3. each seed -> head_rim.fit_rim (screw_cell's rim fit, 10 Dec: <= 0.14 mm jitter) from the seed and 4 probes
     around it, radius predicted from the head size and the camera distance. A rim must converge, go round at least
     half the head, be 50 grey levels brighter than the face and fit well, or it is not a head. Best rim per head;
  4. depth: a "head" the depth image puts well below the top (a glint on the table beside the part) is dropped;
     hex socket (screw_align.head_detect.find_socket): logged; required only with settings.REQUIRE_SOCKET (at 0.26 m
     the socket shows on only some real heads).
  Each head's point = its line of sight cut with the plane HEAD_HEIGHT (5 mm, a seated head) above the face.
Several frames of one view (fuse_view): a head must be in MIN_FRAME_SHARE of them; median position.
Views A and B (match_views): the same head from two camera positions LOOK_SHIFT apart. A real head's two lines of
sight meet (within MAX_RAY_GAP) at a height MIN..MAX_HEAD_RISE above the face. A reflection or a spot that is not on
the face does not: it is dropped. The meeting point is the head top, so every screw gets its MEASURED height.
"""
import math

import cv2
import numpy as np

from screw_align.head_detect import HEAD_RADIUS_M, find_socket
from screw_perception.ring_guided_live import find_candidates
from screw_perception.screw_heads import HEAD_HEIGHT, pixel_ray, ray_plane
from screw_perception.seat_check import triangulate
from screw_tightening import head_rim
from tighten_anything import settings

BLUE, YELLOW, GREEN, RED, WHITE, ORANGE = (255, 160, 0), (0, 255, 255), (0, 255, 0), (0, 0, 255), (255, 255, 255), \
    (0, 140, 255)


def project(K, R, t, points):
    """base_link points -> (pixels (N, 2), depth along the camera axis (N,))."""
    cam = (np.atleast_2d(points) - t) @ R
    z = cam[:, 2]
    return np.column_stack((K[0, 0] * cam[:, 0] / z + K[0, 2], K[1, 1] * cam[:, 1] / z + K[1, 2])), z


def grow_polygon(xy, grow, cell=0.001):
    """Polygon (N, 2), m, grown outward by `grow` m (rasterised at `cell`)."""
    xy = np.asarray(xy, float)
    if grow <= 0:
        return xy
    lo = xy.min(axis=0) - grow - 5 * cell
    pts = np.rint((xy - lo) / cell).astype(np.int32)
    w, h = pts.max(axis=0) + int(grow / cell) + 6
    grid = np.zeros((h, w), np.uint8)
    cv2.fillPoly(grid, [pts.reshape(-1, 1, 2)], 255)
    k = 2 * int(round(grow / cell)) + 1
    grid = cv2.dilate(grid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea).reshape(-1, 2).astype(float) * cell + lo


def polygon_distance(xy_poly, xy):
    """Signed distance (m) of points (N, 2) from a polygon, positive inside."""
    poly = np.asarray(xy_poly, np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), True) for x, y in np.atleast_2d(xy)])


def bright_spots(gray, r_px, mask, limit=settings.N_PEAKS, min_strength=15.0):
    """Compact bright spots of head size (white top-hat, mean over a disc of 0.8 r). Crop pixels."""
    k = int(2 * round(2.5 * r_px) + 1)
    tophat = cv2.morphologyEx(cv2.GaussianBlur(gray, (0, 0), 1.0), cv2.MORPH_TOPHAT,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    rk = max(2, int(round(0.8 * r_px)))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rk + 1, 2 * rk + 1)).astype(np.float32)
    work = cv2.filter2D(tophat.astype(np.float32), -1, disc / disc.sum())
    work[mask == 0] = 0
    spots = []
    for _ in range(limit):
        _, mx, _, (px, py) = cv2.minMaxLoc(work)
        if mx <= min_strength:
            break
        spots.append({"x": float(px), "y": float(py), "quality": 0.0, "strength": float(mx)})
        cv2.circle(work, (px, py), int(1.6 * r_px) + 1, 0, -1)
    return spots


def depth_rise(depth, K, R, t, top, u, v, radius):
    """Median height above the top (m) of the depth pixels within `radius` px of (u, v), or None if none is valid."""
    h, w = depth.shape
    x0, x1 = max(0, int(u - radius)), min(w, int(u + radius) + 1)
    y0, y1 = max(0, int(v - radius)), min(h, int(v + radius) + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    z = depth[y0:y1, x0:x1]
    ok = np.isfinite(z) & (z > 0.1) & (np.hypot(xx - u, yy - v) < radius)
    if not ok.any():
        return None
    z = z[ok].astype(float)
    pts = np.column_stack(((xx[ok] - K[0, 2]) * z / K[0, 0], (yy[ok] - K[1, 2]) * z / K[1, 1], z)) @ R.T + t
    return float(np.median(pts @ top.normal + top.d))


def find_heads(image, depth, K, R, t, top, outline_xy=None, margin=settings.EDGE_MARGIN):
    """Screw heads in one colour frame. depth: the depth image of the same moment (or only its shape: then no depth
    test). (K, R, t): camera, base_link; top: top_face.Top.
    outline_xy: the outline in top's plane coordinates (default: top's own; after the part moved: moved);
    margin: how far outside that outline a head may be.
    Returns (heads, view): heads = list of dict(u, v, r, rim_r, rms, contrast, socket, point); view = for drawing."""
    depth_shape = depth.shape if hasattr(depth, "shape") else tuple(depth)
    depth = depth if hasattr(depth, "shape") else None
    if image.shape[:2] != tuple(depth_shape[:2]):          # K belongs to the depth image
        image = cv2.resize(image, (int(depth_shape[1]), int(depth_shape[0])), interpolation=cv2.INTER_LINEAR)
    n, d = top.normal, top.d
    xy = top.outline_2d() if outline_xy is None else np.asarray(outline_xy, float)
    region_xy = grow_polygon(xy, margin)
    region_px, z = project(K, R, t, top.from_plane(region_xy, HEAD_HEIGHT))
    if np.any(z <= 0.05):
        raise RuntimeError("the part is behind (or touching) the camera")
    outline_px, _ = project(K, R, t, top.from_plane(xy, HEAD_HEIGHT))
    h, w = image.shape[:2]
    in_view = bool(np.all((outline_px[:, 0] >= 5) & (outline_px[:, 0] < w - 5) &
                          (outline_px[:, 1] >= 5) & (outline_px[:, 1] < h - 5)))
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.rint(region_px).astype(np.int32).reshape(-1, 1, 2)], 255)
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        raise RuntimeError("the part is not in the camera image")
    pad = 35
    x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x1, y1 = min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1)
    crop = image[y0:y1, x0:x1]
    gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    maps = head_rim.edge_maps(gray)
    mask_crop = mask[y0:y1, x0:x1]

    def inside(u, v):
        iu, iv = int(round(u)), int(round(v))
        return 0 <= iu < w and 0 <= iv < h and mask[iv, iu] > 0

    # 2. seeds
    r_mid = K[0, 0] * HEAD_RADIUS_M / max(float(np.median(z)), 1e-3)
    seeds = [{**c, "x": c["x"] + x0, "y": c["y"] + y0} for c in find_candidates(crop)]
    seeds += [{**s, "x": s["x"] + x0, "y": s["y"] + y0} for s in bright_spots(gray, r_mid, mask_crop)]
    seeds = [s for s in seeds if inside(s["x"], s["y"])]

    # 3. rims (as head_rim.find_heads, without its group-of-four choice)
    fits = []
    for s in seeds:
        r = head_rim.predicted_radius_px(K, R, t, n, d, s["x"], s["y"])
        first = head_rim.fit_rim(gray, maps, s["x"] - x0, s["y"] - y0, r, max_rms=None)
        if first is None:
            continue
        probes = [first] + [head_rim.fit_rim(gray, maps, first["x"] + head_rim.PROBE * r * dx,
                                             first["y"] + head_rim.PROBE * r * dy, r, max_rms=None)
                            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        fits += [{**f, "x": f["x"] + x0, "y": f["y"] + y0, "r_pred": r} for f in probes if f is not None]
    rims = []
    for f in sorted(fits, key=lambda f: f["rms"]):
        if not inside(f["x"], f["y"]) or f["rms"] > head_rim.RIM_MAX_RMS:
            continue
        if any(math.hypot(o["u"] - f["x"], o["v"] - f["y"]) < 0.6 * f["r_pred"] for o in rims):
            continue                                       # the same head, a better rim already kept
        rims.append({"u": f["x"], "v": f["y"], "r": f["r_pred"], "rim_r": f["r"], "rms": f["rms"],
                     "contrast": f["contrast"]})

    # 4. socket, 3D point, on the part?
    heads, rejected = [], []
    for rim in rims:
        rim["socket"] = find_socket(gray, rim["u"] - x0, rim["v"] - y0, rim["rim_r"]) is not None
        rim["point"] = ray_plane(t, R @ pixel_ray(K, rim["u"], rim["v"]), n, d - HEAD_HEIGHT)
        off = float(polygon_distance(xy, top.to_plane(rim["point"]))[0])
        rim["depth_rise"] = None if depth is None else depth_rise(depth, K, R, t, top, rim["u"], rim["v"],
                                                                   0.8 * rim["rim_r"])
        if off < -margin:
            rejected.append({**rim, "why": f"{-off * 1000:.0f} mm outside the part"})
        elif rim["depth_rise"] is not None and rim["depth_rise"] < settings.MIN_DEPTH_RISE:
            rejected.append({**rim, "why": f"the depth image puts it {-rim['depth_rise'] * 1000:.0f} mm below the top: "
                                           "not on the part"})
        elif settings.REQUIRE_SOCKET and not rim["socket"]:
            rejected.append({**rim, "why": "no hex socket"})
        else:
            heads.append(rim)
    view = {"outline": outline_px, "region": region_px, "seeds": seeds, "heads": heads, "rejected": rejected,
            "in_view": in_view}
    return heads, view


# ---------------- several frames of one view ----------------

def fuse_view(frames, match=settings.FRAME_MATCH, share=settings.MIN_FRAME_SHARE):
    """frames: list of (heads from find_heads, camera centre). Heads found in at least `share` of the frames, as
    dict(point (median), u, v, cam, count, of, spread, socket (share of frames with a socket), rms)."""
    clusters = []
    for heads, cam in frames:
        used = set()
        for head in heads:
            best, best_d = None, match
            for k, c in enumerate(clusters):
                dist = float(np.linalg.norm(np.median(c["points"], axis=0) - head["point"]))
                if k not in used and dist < best_d:
                    best, best_d = k, dist
            if best is None:
                clusters.append({"points": [], "uv": [], "socket": [], "rms": [], "cams": [], "depth": []})
                best = len(clusters) - 1
            used.add(best)
            c = clusters[best]
            c["points"].append(head["point"])
            c["uv"].append((head["u"], head["v"]))
            c["socket"].append(head["socket"])
            c["rms"].append(head["rms"])
            c["cams"].append(np.asarray(cam, float))
            if head.get("depth_rise") is not None:
                c["depth"].append(head["depth_rise"])
    need = max(1, math.ceil(share * len(frames)))
    out = []
    for c in clusters:
        if len(c["points"]) < need:
            continue
        pts = np.array(c["points"])
        med = np.median(pts, axis=0)
        u, v = np.median(np.array(c["uv"]), axis=0)
        out.append({"point": med, "u": float(u), "v": float(v), "cam": np.mean(c["cams"], axis=0),
                    "count": len(pts), "of": len(frames), "spread": float(np.max(np.linalg.norm(pts - med, axis=1))),
                    "socket": float(np.mean(c["socket"])), "rms": float(np.mean(c["rms"])),
                    "depth_rise": float(np.median(c["depth"])) if c["depth"] else None})
    return out


# ---------------- views A and B ----------------

def match_views(view_a, view_b, top, ab_match=settings.AB_MATCH, max_gap=settings.MAX_RAY_GAP):
    """Pair the heads of view A and view B, triangulate them. Returns (screws, rejected).
    screws: dict(point = head top, measured; rise = its height above the face, gap, a, b) sorted nowhere in particular.
    rejected: dict(point, why) for every head of either view that is not a screw."""
    n, d = top.normal, top.d
    pairs = []
    for i, a in enumerate(view_a):
        for j, b in enumerate(view_b):
            if np.linalg.norm(top.to_plane(a["point"]) - top.to_plane(b["point"])) > ab_match:
                continue
            P, gap = triangulate(a["cam"], a["point"] - a["cam"], b["cam"], b["point"] - b["cam"])
            pairs.append((gap, i, j, P, float(n @ P + d)))
    pairs.sort(key=lambda p: p[0])
    screws, used_a, used_b, why_a = [], set(), set(), {}
    for gap, i, j, P, rise in pairs:
        if i in used_a or j in used_b:
            continue
        if gap > max_gap:
            why_a.setdefault(i, f"its two lines of sight miss each other by {gap * 1000:.1f} mm")
            continue
        if not settings.MIN_HEAD_RISE <= rise <= settings.MAX_HEAD_RISE:
            why_a.setdefault(i, f"it is {rise * 1000:+.1f} mm above the face: not a screw head on the part")
            continue
        used_a.add(i)
        used_b.add(j)
        screws.append({"point": P, "rise": rise, "gap": gap, "a": view_a[i], "b": view_b[j]})
    rejected = [{"point": a["point"], "why": "seen from A: " + why_a.get(i, "not seen from B")}
                for i, a in enumerate(view_a) if i not in used_a]
    rejected += [{"point": b["point"], "why": "seen from B only"} for j, b in enumerate(view_b) if j not in used_b]
    return screws, rejected


def number_screws(screws, top):
    """IDs 1..N counter-clockwise seen from above, starting at the top's +x axis (as screw_heads does). In place."""
    for s in screws:
        x, y = top.to_plane(s["point"])[0]
        s["angle"] = math.degrees(math.atan2(y, x)) % 360.0
    screws.sort(key=lambda s: s["angle"])
    for k, s in enumerate(screws, start=1):
        s["id"] = k
    return screws


def drive_point(screw, top):
    """Where the cell aims: the measured head top, raised to at least a seated head (HEAD_HEIGHT above the face):
    screw_cell's path checks assume no head is lower, and a lower reading can only be measurement noise."""
    rise = max(screw["rise"], HEAD_HEIGHT)
    return screw["point"] + (rise - screw["rise"]) * top.normal, rise


# ---------------- debug images ----------------

def _text(image, text, xy, color, scale=1.2):
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5)
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def draw_frame(image, view, title):
    """One frame: outline (blue), search area (thin blue), seeds (yellow dots), heads (green), rejected (red)."""
    out = image.copy()
    cv2.polylines(out, [np.rint(view["outline"]).astype(np.int32).reshape(-1, 1, 2)], True, BLUE, 3)
    cv2.polylines(out, [np.rint(view["region"]).astype(np.int32).reshape(-1, 1, 2)], True, BLUE, 1)
    for s in view["seeds"]:
        cv2.circle(out, (round(s["x"]), round(s["y"])), 3, YELLOW, -1)
    for hd in view["heads"]:
        cv2.circle(out, (round(hd["u"]), round(hd["v"])), max(2, round(hd["rim_r"])), GREEN, 2)
        if hd["socket"]:
            cv2.circle(out, (round(hd["u"]), round(hd["v"])), 2, GREEN, -1)
    for hd in view["rejected"]:
        cv2.circle(out, (round(hd["u"]), round(hd["v"])), max(2, round(hd["rim_r"])), RED, 2)
    _text(out, title + f"   {len(view['heads'])} head(s)" + ("" if view["in_view"] else "   PART NOT FULLY IN VIEW"),
          (25, 50), GREEN if view["in_view"] else RED)
    return out


def draw_screws(image, K, R, t, top, screws, order, rejected=(), title=""):
    """The screws found (green, "S<id> #<k>" = k-th to be driven; "skip" = will not be driven), the outline, and
    the heads that were dropped (red)."""
    out = image.copy()
    outline_px, _ = project(K, R, t, top.from_plane(top.outline_2d(), HEAD_HEIGHT))
    cv2.polylines(out, [np.rint(outline_px).astype(np.int32).reshape(-1, 1, 2)], True, BLUE, 3)
    rank = {sid: k for k, sid in enumerate(order, start=1)}
    centres = {}
    for s in screws:
        px, _ = project(K, R, t, s["point"])
        u, v = int(round(px[0, 0])), int(round(px[0, 1]))
        centres[s["id"]] = (u, v)
        driven = s["id"] in rank
        cv2.circle(out, (u, v), 20, GREEN if driven else ORANGE, 3)
        label = f"S{s['id']} #{rank[s['id']]}" if driven else f"S{s['id']} skip"
        _text(out, label, (u + 22, v - 18), GREEN if driven else ORANGE)
        _text(out, f"{s['rise'] * 1000:.1f} mm", (u + 22, v + 22), WHITE, 0.8)
    for a, b in zip(order, order[1:]):
        cv2.arrowedLine(out, centres[a], centres[b], WHITE, 2, tipLength=0.04)
    for r in rejected:
        px, _ = project(K, R, t, r["point"])
        cv2.drawMarker(out, (int(round(px[0, 0])), int(round(px[0, 1]))), RED, cv2.MARKER_TILTED_CROSS, 24, 3)
    _text(out, title, (25, 50), GREEN)
    return out


def to_jpeg(image, scale=0.5, quality=75):
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return data.tobytes() if ok else None
