"""Where is the screw head really? Triangulation from the camera moving down (no ROS, NumPy only).

The live tracker finds the head in the image and cuts the line of sight with an ASSUMED plane (ring face from depth +
HEAD_HEIGHT). If the real camera-to-head distance differs from that (camera height from hand-eye, face from depth,
screw sticking up), the point found on the plane is off SIDEWAYS by (height error) x tan(viewing angle), toward or away
from the camera. The camera looks at the head at ~25-30 deg, so 4 mm of height error = ~2 mm sideways, and the
tracker's error reads ~0 while the bit is ~2 mm off. (11 Dec: the logged descents fit 2-6.5 mm.)

While the arm goes down, the viewing angle changes, so the lines of sight from the different camera positions only
meet in one point: the real head. Unknowns: the head's sideways position (2) and how far its plane is from the assumed
one along n (1). Linear least squares, with outliers removed.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class HeadFit:
    point: np.ndarray      # head top, base_link
    offset: float          # m along n from the assumed plane (positive = the head is higher, nearer the camera)
    sigma: float           # m, 1-sigma of `offset`
    rms: float             # m, sideways scatter of the lines of sight about `point`
    used: int              # sightings used
    baseline: float        # m, range of camera heights along n


def plane_basis(n):
    n = np.asarray(n, float) / np.linalg.norm(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def fit_head(cams, meas, p0, n, reject=3.0):
    """cams, meas: (N, 3) camera centres and the points the tracker found ON the plane (p0, n), same image each.
    Returns a HeadFit, or None if there are too few usable sightings."""
    cams, meas, p0 = np.asarray(cams, float), np.asarray(meas, float), np.asarray(p0, float)
    n = np.asarray(n, float) / np.linalg.norm(n)
    if len(cams) < 5:
        return None
    e1, e2 = plane_basis(n)
    ray = cams - meas
    up = ray @ n
    ok = up > 1e-3                                   # camera above the plane
    keep = ok.copy()
    for _ in range(4):
        idx = np.flatnonzero(keep)
        if len(idx) < 5:
            return None
        s = ray[idx] / up[idx, None]                 # sideways shift per metre of plane offset
        rows, rhs = [], []
        for i, k in enumerate(idx):
            for e, col in ((e1, 0), (e2, 1)):
                r = [0.0, 0.0, -float(s[i] @ e)]       # seen on the plane: M = P - offset * s
                r[col] = 1.0
                rows.append(r)
                rhs.append(float((meas[k] - p0) @ e))
        A, b = np.array(rows), np.array(rhs)
        x = np.linalg.lstsq(A, b, rcond=None)[0]
        res = (b - A @ x).reshape(-1, 2)
        dist = np.linalg.norm(res, axis=1)
        dof = max(len(b) - 3, 1)
        sig = float(np.sqrt((b - A @ x) @ (b - A @ x) / dof))
        bad = dist > reject * max(sig, 2e-5)
        if not bad.any():
            break
        keep[idx[bad]] = False
    cov = sig ** 2 * np.linalg.pinv(A.T @ A)
    point = p0 + x[0] * e1 + x[1] * e2 + x[2] * n
    heights = cams[idx] @ n
    return HeadFit(point=point, offset=float(x[2]), sigma=float(np.sqrt(cov[2, 2])), rms=sig, used=len(idx),
                   baseline=float(heights.max() - heights.min()))
