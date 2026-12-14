"""Find the part and its top face from a depth image (no ROS in here; the node and offline.py call run()).

    depth image -> 3D points in world
      1. RANSAC table plane (biggest near-level plane)
      2. everything above the table -> group into separate objects on a top-down map
      3. pick one object (the one with the most points; or crop with the roi_* parameters)
      4. RANSAC top plane inside that object  -> face height + normal (= screw axis)
      5. circle around the top face           -> part centre + radius

The result is a part pose (centre on the top face, z = face normal) to center the screwdriver on.
Finding the screw heads is a separate step (detect_screw_heads.py); nothing here depends on it.
"""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from screw_perception.geometry import (
    depth_to_points, frame_from_normal, ransac_plane, transform_points)


@dataclass
class Params:
    # depth -> points
    stride: int = 4
    min_depth: float = 0.15
    max_depth: float = 1.0
    # 1. table. The aluminum rails are grooved: 3 mm fits a tilted subset, 5 mm fits level.
    table_iters: int = 300
    table_tol: float = 0.005
    normal_tol_deg: float = 10.0      # planes must be this close to level / to the table normal
    min_plane_points: int = 200
    # 2./3. objects: points more than min_object_height above the table, grouped on a top-down map
    min_object_height: float = 0.010  # lower than this (board, cables, rail noise) counts as table
    object_cell: float = 0.004        # map cell size, m
    object_close_cells: int = 3       # close gaps this wide so one object is one blob
    object_margin: float = 0.010      # extra crop around the chosen object, m
    # optional manual crop (world frame, m): only objects inside this box are considered
    roi_min_x: float = -10.0
    roi_max_x: float = 10.0
    roi_min_y: float = -10.0
    roi_max_y: float = 10.0
    # 4. top face of the chosen object, between these heights above the table
    top_iters: int = 400
    top_tol: float = 0.0015
    min_top_height: float = 0.02
    max_top_height: float = 0.20
    seed: Optional[int] = 0


@dataclass
class Result:
    ok: bool = False
    message: str = ''
    world: Optional[np.ndarray] = None
    table_n: Optional[np.ndarray] = None
    table_d: float = 0.0
    table_pts: Optional[np.ndarray] = None
    object_pts: Optional[np.ndarray] = None      # the chosen object, all heights
    object_box: Optional[tuple] = None           # (min_x, max_x, min_y, max_y) it was cropped to
    n_objects: int = 0
    top_n: Optional[np.ndarray] = None           # unit, pointing up out of the part
    top_d: float = 0.0
    top_pts: Optional[np.ndarray] = None
    top_center: Optional[np.ndarray] = None      # centre of the circle around the top face, on the plane
    top_centroid: Optional[np.ndarray] = None    # plain mean of the face points (for comparison)
    top_radius: float = 0.0
    top_height: float = 0.0                      # of the face above the table


def group_objects(points, cell, close_cells):
    """Group points into separate objects by connecting neighbours on a top-down (x, y) map.

    Returns an int label per point (1..n; objects are numbered arbitrarily) and n.
    """
    origin = points[:, :2].min(axis=0)
    ij = np.floor((points[:, :2] - origin) / cell).astype(np.int64)
    nx, ny = ij[:, 0].max() + 1, ij[:, 1].max() + 1
    if nx * ny > 4_000_000:                    # absurdly big map: refuse rather than eat memory
        raise ValueError(f'object map {nx}x{ny} cells is too large; raise object_cell or set roi_*')
    grid = np.zeros((ny, nx), dtype=np.uint8)
    grid[ij[:, 1], ij[:, 0]] = 255
    if close_cells > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_cells, close_cells))
        grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, kernel)
    count, labels = cv2.connectedComponents(grid, connectivity=8)
    return labels[ij[:, 1], ij[:, 0]], count - 1


def circle_in_plane(points, normal, x_hint=(1.0, 0.0, 0.0)):
    """Smallest circle around points that lie on a plane. Returns (centre3d, radius)."""
    frame = frame_from_normal(normal, x_hint)
    origin = points.mean(axis=0)
    flat = ((points - origin) @ frame[:, :2]).astype(np.float32)
    (cx, cy), radius = cv2.minEnclosingCircle(flat)
    return origin + cx * frame[:, 0] + cy * frame[:, 1], float(radius)


def run(depth, K, R, t, params=None, rng=None):
    """depth: HxW meters; K: 3x3 depth intrinsics; R, t: camera->world rotation (3x3) and
    translation (3,)."""
    p = params or Params()
    rng = rng or np.random.default_rng(p.seed)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    res = Result()

    cam_pts, _, _ = depth_to_points(depth, K, p.stride, p.min_depth, p.max_depth)
    if len(cam_pts) < p.min_plane_points:
        res.message = f'only {len(cam_pts)} valid depth points'
        return res
    world = transform_points(cam_pts, R, t)
    res.world = world

    # 1. table
    found = ransac_plane(world, p.table_iters, p.table_tol, rng, ref_normal=(0, 0, 1),
                         max_angle_deg=p.normal_tol_deg, min_inliers=p.min_plane_points)
    if found is None:
        res.message = 'no table plane found (nothing big and level in view)'
        return res
    res.table_n, res.table_d, table_mask = found
    res.table_pts = world[table_mask]

    # 2. objects: what sticks up out of the table (and is inside the optional roi box)
    height = world @ res.table_n + res.table_d
    in_roi = ((world[:, 0] >= p.roi_min_x) & (world[:, 0] <= p.roi_max_x) &
              (world[:, 1] >= p.roi_min_y) & (world[:, 1] <= p.roi_max_y))
    above = np.flatnonzero(~table_mask & in_roi & (height > p.min_object_height)
                           & (height < p.max_top_height))
    if len(above) < p.min_plane_points:
        res.message = (f'table found ({len(res.table_pts)} pts) but only {len(above)} points '
                       f'above it ({p.min_object_height * 1000:.0f}+ mm): no object')
        return res
    try:
        labels, n_objects = group_objects(world[above], p.object_cell, p.object_close_cells)
    except ValueError as error:
        res.message = str(error)
        return res
    res.n_objects = n_objects

    # 3. the object to use: most points, among those tall enough to have a top face
    counts = np.bincount(labels, minlength=n_objects + 1)
    best, best_count = 0, 0
    for label in range(1, n_objects + 1):
        tall_enough = np.any(height[above[labels == label]] >= p.min_top_height)
        if tall_enough and counts[label] > best_count:
            best, best_count = label, counts[label]
    if best == 0 or best_count < p.min_plane_points:
        res.message = (f'{n_objects} objects above the table, none big and tall enough '
                       f'(>= {p.min_top_height * 1000:.0f} mm, {p.min_plane_points} pts)')
        return res
    obj_idx = above[labels == best]
    res.object_pts = world[obj_idx]
    lo, hi = res.object_pts[:, :2].min(axis=0), res.object_pts[:, :2].max(axis=0)
    res.object_box = (lo[0] - p.object_margin, hi[0] + p.object_margin,
                      lo[1] - p.object_margin, hi[1] + p.object_margin)

    # 4. top face inside the object
    cand = obj_idx[height[obj_idx] > p.min_top_height]
    found = ransac_plane(world[cand], p.top_iters, p.top_tol, rng, ref_normal=res.table_n,
                         max_angle_deg=p.normal_tol_deg, min_inliers=p.min_plane_points)
    if found is None:
        res.message = (f'{n_objects} objects, chose one ({len(obj_idx)} pts) but no flat top face '
                       f'{p.min_top_height * 1000:.0f}-{p.max_top_height * 1000:.0f} mm above the table')
        return res
    res.top_n, res.top_d, top_mask = found
    res.top_pts = world[cand][top_mask]
    res.top_height = float(np.mean(res.top_pts @ res.table_n + res.table_d))

    # 5. part centre: circle around the top face, on the fitted plane
    res.top_centroid = res.top_pts.mean(axis=0)
    res.top_center, res.top_radius = circle_in_plane(res.top_pts, res.top_n)
    res.ok = True
    res.message = (
        f'{n_objects} object(s); table {len(res.table_pts)} pts; top face {len(res.top_pts)} pts, '
        f'{res.top_height * 1000:.1f} mm above the table, tilt '
        f'{np.degrees(np.arccos(np.clip(res.top_n @ res.table_n, -1, 1))):.1f} deg, '
        f'radius {res.top_radius * 1000:.0f} mm, centre '
        f'({res.top_center[0]:.3f}, {res.top_center[1]:.3f}, {res.top_center[2]:.3f})')

    return res
