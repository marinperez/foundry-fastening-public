"""Tracking a point that lies in a known plane (the head-top plane, or the ChArUco board), in base_link. No ROS.

PlaneTrack is a constant-velocity Kalman filter on the 2D position in the plane. The screw is SUPPOSED to stay
put, but the filter lets it move (process noise sized for a few cm/s), so a part that is nudged or slid is
followed. Measurements far from the prediction (beyond GATE sigma) are rejected; if several rejected
measurements agree with each other, the target has jumped and the filter re-locks onto them.

Geometry helpers: project a base_link point into the image, cut a pixel ray with a plane, project the bit tip
along the bit axis onto the plane.
"""
import math

import numpy as np

GATE = 4.0                      # sigma: reject measurements further than this from the prediction
RELOCK_N = 3                    # this many rejected measurements that agree -> re-lock there
RELOCK_AGREE = 0.003            # m: ... within this of each other
WINDOW_S = 1.0                  # s of accepted measurements kept for the "standing still" estimate
STILL_SPEED = 0.0005            # m/s: a line fit over the window slower than this (and within 3 standard errors of
                                # zero) counts as standing still


def plane_basis(n):
    n = np.asarray(n, float) / np.linalg.norm(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1), n


class PlaneTrack:
    def __init__(self, p0, n, t0, meas_sigma=0.0004, accel_sigma=0.02):
        self.e1, self.e2, self.n = plane_basis(n)
        self.origin = np.asarray(p0, float)
        self.meas_var = meas_sigma ** 2
        self.q = accel_sigma ** 2
        self.reset(p0, t0)

    # plane <-> base_link
    def to_plane(self, p):
        d = np.asarray(p, float) - self.origin
        return np.array([d @ self.e1, d @ self.e2])

    def to_world(self, ab):
        return self.origin + ab[0] * self.e1 + ab[1] * self.e2

    def reset(self, p, t):
        self.x = np.r_[self.to_plane(p), 0.0, 0.0]
        self.P = np.diag([0.002 ** 2, 0.002 ** 2, 0.01 ** 2, 0.01 ** 2])
        self.t = t
        self.rejected = []
        self.updates = 0
        self.window = []          # (t, plane xy) of accepted measurements, last WINDOW_S

    def _predicted(self, t):
        dt = max(0.0, t - self.t)
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        g = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
        return F @ self.x, F @ self.P @ F.T + self.q * g @ g.T

    def predict(self, t):
        """Filtered position (base_link) and its 1-sigma lateral uncertainty (m) at time t."""
        x, P = self._predicted(t)
        return self.to_world(x[:2]), math.sqrt(max(P[0, 0], P[1, 1]))

    def velocity(self):
        return self.x[2] * self.e1 + self.x[3] * self.e2

    def update(self, p_meas, t):
        """Returns 'ok', 'rejected' or 'relocked'."""
        x, P = self._predicted(t)
        z = self.to_plane(p_meas)
        Hm = np.zeros((2, 4))
        Hm[0, 0] = Hm[1, 1] = 1.0
        S = Hm @ P @ Hm.T + self.meas_var * np.eye(2)
        y = z - x[:2]
        d2 = float(y @ np.linalg.solve(S, y))
        if d2 > GATE ** 2 and self.updates > 0:
            self.rejected.append(np.asarray(p_meas, float))
            self.rejected = self.rejected[-RELOCK_N:]
            if len(self.rejected) == RELOCK_N:
                c = np.mean(self.rejected, axis=0)
                if max(np.linalg.norm(r - c) for r in self.rejected) < RELOCK_AGREE:
                    self.reset(c, t)
                    self.updates = 1
                    return "relocked"
            return "rejected"
        Kg = P @ Hm.T @ np.linalg.inv(S)
        self.x = x + Kg @ y
        self.P = (np.eye(4) - Kg @ Hm) @ P
        self.t = t
        self.rejected = []
        self.updates += 1
        self.window = [(tw, zw) for tw, zw in self.window if t - tw <= WINDOW_S] + [(t, z)]
        return "ok"

    def estimate(self, t):
        """Best position at time t and the mode used: ('still', mean of the last second) when a line fit over
        the window shows no motion, else ('moving', the Kalman prediction). Also returns the velocity (m/s)."""
        w = [(tw, zw) for tw, zw in self.window if t - tw <= WINDOW_S + 0.5]
        if len(w) >= 5:
            ts = np.array([tw for tw, _ in w]); zs = np.array([zw for _, zw in w])
            A = np.column_stack([ts - ts.mean(), np.ones(len(ts))])
            coef, *_ = np.linalg.lstsq(A, zs, rcond=None)          # rows: velocity, mean
            resid = zs - A @ coef
            sxx = float(np.sum((ts - ts.mean()) ** 2))
            se = math.sqrt(float(np.sum(resid ** 2)) / max(len(ts) - 2, 1) / max(sxx, 1e-9))   # slope std error
            if np.linalg.norm(coef[0]) < max(STILL_SPEED, 3.0 * se):
                return self.to_world(zs.mean(axis=0)), "still", np.zeros(3)
        return self.predict(t)[0], "moving", self.velocity()


# ---------------- geometry ----------------

def project(K, T_base_cam, p):
    """base_link point -> (u, v, depth). T_base_cam: camera pose in base_link."""
    pc = T_base_cam[:3, :3].T @ (np.asarray(p, float) - T_base_cam[:3, 3])
    return K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2], pc[2]


def pixel_to_plane(K, T_base_cam, u, v, p0, n):
    """The point where the camera ray through (u, v) meets the plane (p0, n), in base_link."""
    d = T_base_cam[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    o = T_base_cam[:3, 3]
    s = float(n @ (p0 - o)) / float(n @ d)
    return o + s * d


def along_axis_to_plane(p, axis, p0, n):
    """Move p along `axis` until it lies in the plane (p0, n)."""
    s = float(n @ (p0 - p)) / float(n @ axis)
    return p + s * axis
