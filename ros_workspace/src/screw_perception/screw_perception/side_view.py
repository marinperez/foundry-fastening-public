"""Side-view camera poses for the screw seating check (no ROS, no SciPy).

For each screw head, put the camera on the line from the ring axis through the head, outside the ring,
a bit above the face, looking at the head, so the gap between head and face shows as a line.
Each candidate pose is checked: every CAD point of the tool/camera must stay above the table
and outside the part's cylinder (with margins). Reachability / joint limits are NOT checked here
(MoveIt IK in the mover does that), and neither is the path between poses.
"""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from charuco_servo.move_to_charuco import EE_POINTS as _EE_POINTS

# tool0_ctrl -> left optical frame (static_tf_transform / ZED chain): identity rotation
T_CTRL_OPTICAL = np.eye(4)
T_CTRL_OPTICAL[:3, 3] = (-0.1235, -0.0494, 0.0241)

# CAD points of the tool/camera in tool0_ctrl: one list, shared with the mover's path check.
EE_POINTS = {**_EE_POINTS, 'flange': (0.0, 0.0, 0.0)}


@dataclass
class Cylinder:
    """Upright cylinder (the part). axis_point is on the axis at the table; up is the table normal."""
    axis_point: np.ndarray
    up: np.ndarray
    radius: float
    height: float          # table to top face


@dataclass
class SideView:
    screw_id: int
    T_world_optical: np.ndarray
    T_world_ctrl: np.ndarray          # tool0_ctrl goal
    roll_deg: float
    ok: bool
    clearance_table: float            # smallest height of any CAD point above the table, m
    clearance_part: float             # smallest distance of any CAD point to the cylinder surface, m
    worst: str


def cylinder_from_pipeline(res):
    """Axis along the table normal through the top-face circle centre; radius from the top face outline."""
    n = res.table_n
    c = res.top_center
    h = float(c @ n + res.table_d)               # face height above the table
    base = c - h * n
    return Cylinder(base, n, res.top_radius, h)


def _optical_pose(cam_pos, target, up, roll):
    z = target - cam_pos
    z /= np.linalg.norm(z)
    down = -up - (-up @ z) * z
    down /= np.linalg.norm(down)
    y = down
    x = np.cross(y, z)
    R = np.column_stack((x, y, z))
    c, s = np.cos(roll), np.sin(roll)             # roll about the optical axis
    R = R @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, cam_pos
    return T


def clearances(T_world_ctrl, cyl, table_n, table_d):
    pts = np.array(list(EE_POINTS.values()))
    names = list(EE_POINTS)
    w = pts @ T_world_ctrl[:3, :3].T + T_world_ctrl[:3, 3]
    height = w @ table_n + table_d
    rel = w - cyl.axis_point
    along = rel @ cyl.up
    radial = np.linalg.norm(rel - np.outer(along, cyl.up), axis=1)
    # distance to the solid cylinder (side wall + top disc), 0 if inside
    dr = np.maximum(radial - cyl.radius, 0.0)
    dz = np.maximum(np.maximum(-along, along - cyl.height), 0.0)
    dist = np.hypot(dr, dz)
    i_t, i_p = int(np.argmin(height)), int(np.argmin(dist))
    return float(height[i_t]), float(dist[i_p]), (names[i_t] if height[i_t] < dist[i_p] else names[i_p])


def side_views(cyl, heads, table_n, table_d, standoff=0.25, elevation_deg=15.0,
               min_table=0.030, min_part=0.050, rolls_deg=(0, 90, 180, 270)) -> List[SideView]:
    """One SideView per head (head.point on the face, head.id). Best roll = most clearance."""
    up = np.asarray(table_n, dtype=float)
    out = []
    el = np.radians(elevation_deg)
    for h in heads:
        radial = h.point - cyl.axis_point
        radial = radial - (radial @ up) * up
        radial /= np.linalg.norm(radial)
        direction = np.cos(el) * radial + np.sin(el) * up
        cam = h.point + standoff * direction
        best: Optional[SideView] = None
        best_score = -np.inf
        for roll in rolls_deg:
            T_opt = _optical_pose(cam, h.point, up, np.radians(roll))
            T_ctrl = T_opt @ np.linalg.inv(T_CTRL_OPTICAL)
            ct, cp, worst = clearances(T_ctrl, cyl, table_n, table_d)
            ok = ct >= min_table and cp >= min_part
            score = min(ct - min_table, cp - min_part)
            cand = SideView(h.id, T_opt, T_ctrl, float(roll), ok, ct, cp, worst)
            if score > best_score:
                best, best_score = cand, score
        out.append(best)
    return out
