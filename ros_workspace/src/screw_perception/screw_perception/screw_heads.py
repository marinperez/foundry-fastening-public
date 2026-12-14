"""Screw head 3D poses, IDs and seating check (no ROS in here).

Inputs: the 2D head blobs (model_guided_v2: pixel x, y, radius), the registered depth image, and the
ring's top face plane from pipeline.run(). For each head:
  * ray through the blob centre x face plane -> 3D point on the face (world),
  * median height of the head's depth pixels above the face plane -> proud height,
  * gap = proud height - HEAD_HEIGHT (a fully seated head reads about HEAD_HEIGHT; a head with a gap
    under it reads higher by the gap).
IDs go by angle around the ring centre (counter-clockwise seen from above, starting at +x of the face frame).
"""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from screw_perception.geometry import frame_from_normal

HEAD_HEIGHT = 0.005          # m, seated head above the face (measured by the user, 2026-12-08)


@dataclass
class Head:
    id: int = 0
    px: tuple = (0.0, 0.0)           # blob centre, pixels
    point: Optional[np.ndarray] = None   # 3D on the face plane (world)
    angle_deg: float = 0.0           # around the ring centre
    radius_m: float = 0.0            # from the ring centre, in the face plane
    proud: float = float('nan')      # head top above the face plane (global fit), m
    proud_local: float = float('nan')    # head top above the face right around it, m
    gap: float = float('nan')        # proud_local - HEAD_HEIGHT
    n_pixels: int = 0
    spread: float = float('nan')     # MAD of the head's heights, m (noise)


def pixel_ray(K, u, v):
    """Unit-z camera ray through pixel (u, v)."""
    return np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])


def ray_plane(origin, direction, n, d):
    """Point where origin + s*direction meets n.p + d = 0."""
    s = -(n @ origin + d) / (n @ direction)
    return origin + s * direction


def disc_heights(depth, K, R, t, n, d, u, v, r_in, r_out, min_depth=0.15, max_depth=1.0):
    """Heights above the plane of every valid depth pixel with r_in <= distance to (u, v) < r_out."""
    h, w = depth.shape
    x0, x1 = max(0, int(u - r_out) - 1), min(w, int(u + r_out) + 2)
    y0, y1 = max(0, int(v - r_out) - 1), min(h, int(v + r_out) + 2)
    vv, uu = np.mgrid[y0:y1, x0:x1]
    dist = np.hypot(uu - u, vv - v)
    z = depth[y0:y1, x0:x1]
    m = (dist >= r_in) & (dist < r_out) & np.isfinite(z) & (z > min_depth) & (z < max_depth)
    z, uu, vv = z[m], uu[m], vv[m]
    cam = np.column_stack(((uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z))
    world = cam @ np.asarray(R).T + np.asarray(t)
    return world @ n + d


def measure_heads(depth, K, R, t, n, d, screws, ring_center=None, head_height=HEAD_HEIGHT,
                  core_frac=0.6, ring_in=1.4, ring_out=2.2):
    """screws: list of dicts with x, y, r (pixels). n, d: face plane (n up). Returns list of Head by id."""
    K = np.asarray(K, dtype=float)
    cam_origin = np.asarray(t, dtype=float)
    heads: List[Head] = []
    for s in screws:
        u, v, r = s['x'], s['y'], s['r']
        ray_w = np.asarray(R) @ pixel_ray(K, u, v)
        head = Head(px=(u, v))
        head.point = ray_plane(cam_origin, ray_w, n, d)
        core = disc_heights(depth, K, R, t, n, d, u, v, 0.0, core_frac * r)
        around = disc_heights(depth, K, R, t, n, d, u, v, ring_in * r, ring_out * r)
        head.n_pixels = len(core)
        if len(core) >= 10:
            head.proud = float(np.median(core))
            head.spread = float(np.median(np.abs(core - head.proud)))
            if len(around) >= 30:
                # only pixels that look like face (within 2 mm of the plane) set the local reference
                face = around[np.abs(around) < 0.003]
                ref = float(np.median(face)) if len(face) >= 30 else 0.0
            else:
                ref = 0.0
            head.proud_local = head.proud - ref
            head.gap = head.proud_local - head_height
        heads.append(head)

    if ring_center is None:
        ring_center = np.mean([h.point for h in heads], axis=0)
    frame = frame_from_normal(n)
    for h in heads:
        rel = h.point - ring_center
        a = np.degrees(np.arctan2(rel @ frame[:, 1], rel @ frame[:, 0])) % 360.0
        h.angle_deg = float(a)
        h.radius_m = float(np.linalg.norm(rel - (rel @ n) * n))
    heads.sort(key=lambda h: h.angle_deg)
    for i, h in enumerate(heads, start=1):
        h.id = i
    return heads


def check_circle(heads, tol_radius=0.003, tol_angle=8.0, expected_n=4):
    """Sanity check: same radius from the ring centre and even angular spacing. Returns (ok, text)."""
    if len(heads) != expected_n:
        return False, f'{len(heads)} heads, expected {expected_n}'
    radii = np.array([h.radius_m for h in heads])
    ang = np.array([h.angle_deg for h in heads])
    step = 360.0 / expected_n
    gaps = np.diff(np.append(ang, ang[0] + 360.0))
    problems = []
    if radii.max() - radii.min() > 2 * tol_radius:
        problems.append(f'radius spread {1000 * (radii.max() - radii.min()):.1f} mm')
    if np.abs(gaps - step).max() > tol_angle:
        problems.append('angular spacing ' + ', '.join(f'{g:.0f}' for g in gaps))
    return (not problems), ('; '.join(problems) if problems else
                            f'bolt circle r={1000 * radii.mean():.1f} mm, spacing ok')
