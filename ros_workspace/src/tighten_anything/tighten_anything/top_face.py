"""The part's top face from depth images, for a part of ANY shape (no ROS: testable on saved captures).

Per depth frame (frame_job, runs in the vision process):
  1. screw_perception.pipeline: the table plane and the biggest object standing on it;
  2. the HIGHEST level of that object that is face-like, and every point within FACE_BAND of it. No plane fit: the
     ZED bends and tilts a plain black top (see highest_level). The points' tilt is only checked, in fuse_frames;
  3. the face's outline: its points on a top-down map, small gaps closed (screw holes, missing depth), holes
     filled, largest piece, its contour. "Face-like" = at least MIN_FACE_AREA and filling MIN_FACE_FILL of its
     convex hull, so a few screw heads at the same height never count as a face;
  4. what sticks up above the top over the part (more than TALL_ABOVE): counted, the run refuses if there is any.
Then fuse_frames: the screw axis (straight up, or the table normal: screw_tightening.config.SCREW_AXIS, as screw_cell),
tilt checks, the outline from all frames' face points together, its centre (centroid of the outline's area) and size.
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from screw_perception import pipeline
from screw_perception.geometry import frame_from_normal
from screw_tightening import config
from tighten_anything import settings


@dataclass
class Top:
    """The part's top face. Duck-types screw_tightening.perception.Part for the parts screw_cell's code uses
    (center, normal, d)."""
    center: np.ndarray          # centroid of the outline, on the face plane, base_link
    normal: np.ndarray          # unit, up out of the part = the screw axis
    d: float                    # face plane: normal . p + d = 0
    height: float               # face above the table, m
    outline: np.ndarray         # (N, 3) corners of the outline, on the face plane, base_link
    size: tuple = (0.0, 0.0)    # m, sides of the smallest rectangle around the outline
    face_tilt: float = 0.0      # rad, fitted face normal vs the screw axis (check only)
    table_tilt: float = 0.0     # rad, fitted table normal vs the screw axis (check only)
    steps: int = 0              # 1 = there is a lower, wider part under the top (not used)
    extra: dict = field(default_factory=dict)

    def plane_frame(self):
        """(e1, e2, n): axes of the face plane and its normal."""
        e1, e2, n = frame_from_normal(self.normal).T
        return e1, e2, n

    def to_plane(self, points):
        """base_link points -> (N, 2) coordinates in the face plane, origin at the centre."""
        e1, e2, _ = self.plane_frame()
        rel = np.atleast_2d(points) - self.center
        return np.column_stack((rel @ e1, rel @ e2))

    def from_plane(self, xy, rise=0.0):
        """(N, 2) face-plane coordinates -> base_link points `rise` above the face."""
        e1, e2, n = self.plane_frame()
        xy = np.atleast_2d(xy)
        return self.center + np.outer(xy[:, 0], e1) + np.outer(xy[:, 1], e2) + rise * n

    def outline_2d(self):
        return self.to_plane(self.outline)

    def inside(self, points, margin=0.0):
        """Signed distance (m) of each point (base_link, projected onto the face plane) from the outline: positive
        inside. margin is added (so `inside(p) > 0` with margin=m means up to m outside counts)."""
        poly = self.outline_2d().astype(np.float32).reshape(-1, 1, 2)
        return np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), True) + margin
                         for x, y in self.to_plane(points)])



# ---------------- outline of a set of face points ----------------

def outline_of(xy, cell=settings.OUTLINE_CELL, close=settings.OUTLINE_CLOSE):
    """(N, 2) points (m) -> (polygon (M, 2) m, area m^2, fill). fill = area / area of its convex hull.
    Returns (None, 0, 0) if there are too few points."""
    if len(xy) < 20:
        return None, 0.0, 0.0
    lo = xy.min(axis=0) - 3 * close
    ij = np.floor((xy - lo) / cell).astype(np.int64)
    w, h = int(ij[:, 0].max()) + 1 + int(3 * close / cell), int(ij[:, 1].max()) + 1 + int(3 * close / cell)
    if w * h > 4_000_000:
        return None, 0.0, 0.0
    grid = np.zeros((h, w), np.uint8)
    grid[ij[:, 1], ij[:, 0]] = 255
    k = 2 * int(round(close / cell / 2)) + 1
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, 0.0, 0.0
    biggest = max(contours, key=cv2.contourArea)
    area_cells = cv2.contourArea(biggest)
    hull_cells = cv2.contourArea(cv2.convexHull(biggest))
    poly = cv2.approxPolyDP(biggest, 0.5, True).reshape(-1, 2).astype(float)
    if len(poly) < 3:
        return None, 0.0, 0.0
    poly = (poly + 0.5) * cell + lo
    return poly, area_cells * cell * cell, (area_cells / hull_cells if hull_cells > 0 else 0.0)


def face_like(area, fill):
    return area >= settings.MIN_FACE_AREA and fill >= settings.MIN_FACE_FILL


def _plane_xy(points, normal, origin):
    e1, e2, _ = frame_from_normal(normal).T
    rel = points - origin
    return np.column_stack((rel @ e1, rel @ e2))


UP = np.array([0.0, 0.0, 1.0])        # base_link / world z: the part lies flat on a level table


def highest_level(xy, h, min_top):
    """Height (m above the table) of the middle of the highest FACE_BAND-thick slice that looks like a part's top
    (face_like), or None. Deliberately NOT a plane fit: on a plain black top the ZED's depth is tilted and bent (from
    home: 11-13 deg on a part that was flat, 2026-12-11), so a plane fit fails or keeps only half of the top."""
    h_ok = h[h > min_top]
    if len(h_ok) < 200:
        return None
    band = settings.FACE_BAND
    for lo in np.arange(h_ok.max() - band, min_top - band, -0.002):
        inside = (h >= max(lo, min_top)) & (h < lo + band)
        if np.count_nonzero(inside) < 200:
            continue
        _, area, fill = outline_of(xy[inside])
        if face_like(area, fill):
            # the slice that first qualifies only just reaches the face: centre on the face's points themselves
            below = (h >= max(lo - band / 2, min_top)) & (h < lo + band)
            return float(np.median(h[below]))
    return None


# ---------------- one depth frame (vision process) ----------------

def frame_job(depth, K, R, t, min_top, max_top, rng):
    """One depth frame -> (dict or None, text, rng). Runs in the vision process (no ROS)."""
    p = pipeline.Params(min_top_height=min_top, max_top_height=max_top)
    r = pipeline.run(depth, K, R, t, p, rng)
    if r.object_pts is None:                # (r.ok may be False: its strict plane fit is not needed here)
        return None, r.message, rng
    table_n = r.table_n / np.linalg.norm(r.table_n)
    obj = r.object_pts
    h_obj = obj @ r.table_n + r.table_d

    # 2. the highest level that is face-like, and everything within FACE_BAND of it
    level = highest_level(obj[:, :2], h_obj, min_top)
    if level is None:
        return None, (f"{r.n_objects} objects, chose one ({len(obj)} pts) but nothing like a flat top "
                      f"{min_top * 1000:.0f}-{max_top * 1000:.0f} mm above the table"), rng
    on_top = np.abs(h_obj - level) <= settings.FACE_BAND / 2
    top_pts = obj[on_top]
    top_h = float(np.median(h_obj[on_top]))
    # the points' own tilt: a check only (fuse_frames), never used to aim
    c = np.median(top_pts, axis=0)
    flat = top_pts - c
    slope = np.linalg.lstsq(np.column_stack((flat[:, :2], np.ones(len(flat)))), flat[:, 2], rcond=None)[0]
    fit_n = np.array([-slope[0], -slope[1], 1.0])
    fit_n /= np.linalg.norm(fit_n)
    top_n = UP
    top_d = -float(np.median(top_pts @ UP))
    lower = (h_obj > min_top) & (h_obj < level - settings.FACE_BAND / 2)
    steps = int(np.count_nonzero(lower) > 0.3 * len(top_pts))

    # 3. outline of this frame's face
    origin = top_pts.mean(axis=0)
    poly, area, fill = outline_of(_plane_xy(top_pts, top_n, origin))
    if poly is None or not face_like(area, fill):
        return None, (f"the highest flat face is not a part's top (area {area * 1e4:.0f} cm^2, fills {fill * 100:.0f} % "
                      f"of its outline; needs {settings.MIN_FACE_AREA * 1e4:.0f} cm^2 and "
                      f"{settings.MIN_FACE_FILL * 100:.0f} %)"), rng

    # 4. anything sticking up above the top, over the part
    world = r.world
    rise = world @ top_n + top_d
    high = world[rise > settings.TALL_ABOVE]
    tall = 0
    if len(high):
        poly32 = poly.astype(np.float32).reshape(-1, 1, 2)
        for x, y in _plane_xy(high, top_n, origin):
            if cv2.pointPolygonTest(poly32, (float(x), float(y)), True) > -settings.TALL_MARGIN:
                tall += 1
    centroid = _centroid(poly)
    e1, e2, _ = frame_from_normal(top_n).T
    center = origin + centroid[0] * e1 + centroid[1] * e2
    out = dict(table_n=table_n, table_d=float(r.table_d), top_n=fit_n, top_d=float(top_d),
               top_pts=top_pts, top_height=top_h, center=center, area=area, fill=fill, tall=tall, steps=steps,
               n_objects=r.n_objects)
    return out, (f"top {top_h * 1000:.0f} mm above the table, {area * 1e4:.0f} cm^2"
                 + (" (above a lower, wider part)" if steps else "")), rng


def _centroid(poly):
    m = cv2.moments(poly.astype(np.float32).reshape(-1, 1, 2))
    if abs(m["m00"]) < 1e-12:
        return poly.mean(axis=0)
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])


# ---------------- all frames together ----------------

def fuse_frames(found, max_face_tilt=None):
    """Per-frame dicts from frame_job -> Top. max_face_tilt (rad, default config.MAX_FACE_TILT): how far the top's
    depth points may lean. Raises RuntimeError with the reason if the part is not acceptable."""
    table_normals = np.array([f["table_n"] for f in found])
    face_normals = np.array([f["top_n"] for f in found])
    table_normal = np.median(table_normals, axis=0)
    table_normal /= np.linalg.norm(table_normal)
    face_normal = np.median(face_normals, axis=0)
    face_normal /= np.linalg.norm(face_normal)
    axis = {"vertical": np.array([0.0, 0.0, 1.0]), "table": table_normal}[config.SCREW_AXIS]
    table_tilt = float(np.arccos(np.clip(table_normal @ axis, -1, 1)))
    face_tilt = float(np.arccos(np.clip(face_normal @ axis, -1, 1)))
    if table_tilt > config.MAX_TABLE_TILT:
        raise RuntimeError(f"the table fits {math.degrees(table_tilt):.1f} deg off the screw axis (limit "
                           f"{math.degrees(config.MAX_TABLE_TILT):.0f}): table not level, or a bad table fit")
    max_face_tilt = config.MAX_FACE_TILT if max_face_tilt is None else max_face_tilt
    if face_tilt > max_face_tilt:
        raise RuntimeError(f"the part's top fits {math.degrees(face_tilt):.1f} deg off the screw axis (limit "
                           f"{math.degrees(max_face_tilt):.0f}): is the part lying flat?")
    heights = [f["top_height"] for f in found]
    if np.ptp(heights) > 0.010:
        raise RuntimeError(f"the frames found tops at different heights ({min(heights) * 1000:.0f}-"
                           f"{max(heights) * 1000:.0f} mm above the table): hold the arm still, check the view")
    tall = max(f["tall"] for f in found)
    if tall > settings.TALL_MAX_POINTS:
        raise RuntimeError(f"something sticks up more than {settings.TALL_ABOVE * 1000:.0f} mm above the part's top "
                           f"({tall} depth points): the path checks only know the top face, so not moving")

    centers = np.array([f["center"] for f in found])
    mid = centers.mean(axis=0)
    spread = float(np.max(np.linalg.norm((centers - mid) - np.outer((centers - mid) @ axis, axis), axis=1)))
    if spread > config.MAX_PART_SPREAD:
        raise RuntimeError(f"the frames disagree on the part's centre by {spread * 1000:.1f} mm; hold the arm still")

    # one outline from every frame's face points, on the level plane at the face height
    pts = np.vstack([f["top_pts"] for f in found])
    face_h = float(np.median(pts @ axis))
    origin = mid + (face_h - float(mid @ axis)) * axis
    poly, area, fill = outline_of(_plane_xy(pts, axis, origin))
    if poly is None or not face_like(area, fill):
        raise RuntimeError("could not trace the outline of the part's top")
    e1, e2, _ = frame_from_normal(axis).T
    c2 = _centroid(poly)
    center = origin + c2[0] * e1 + c2[1] * e2
    outline = origin + np.outer(poly[:, 0], e1) + np.outer(poly[:, 1], e2)
    (_, _), (w, h), _ = cv2.minAreaRect(poly.astype(np.float32))
    size = (float(max(w, h)), float(min(w, h)))
    if size[0] > settings.MAX_PART_SIZE:
        raise RuntimeError(f"the top is {size[0] * 1000:.0f} x {size[1] * 1000:.0f} mm, more than "
                           f"{settings.MAX_PART_SIZE * 1000:.0f} mm: not the part (or two parts touching)")
    if size[1] < settings.MIN_PART_SIZE:
        raise RuntimeError(f"the top is only {size[1] * 1000:.0f} mm wide: not the part")
    return Top(center=center, normal=axis, d=-float(axis @ center), height=float(np.mean(heights)), outline=outline,
               size=size, face_tilt=face_tilt, table_tilt=table_tilt, steps=max(f["steps"] for f in found),
               extra=dict(area=area, fill=fill, spread=spread, frames=len(found), tall=tall,
                          n_objects=max(f["n_objects"] for f in found)))
