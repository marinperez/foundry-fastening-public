"""Persistent screw labels and drive order for a bolt circle (no ROS, no SciPy).

The first good set of four screw positions is labelled once (ids 1..4 counter-clockwise seen from above, as
screw_heads.measure_heads does) and the drive order is fixed with screw_order.order_heads. After that, every
detection is matched to the nearest locked label by world position, so the labels do not change while the
camera moves. If nothing matches for `reset_after` frames in a row (the part was moved), it unlocks.
"""
import numpy as np

from screw_perception.geometry import frame_from_normal
from screw_perception.screw_heads import Head, check_circle
from screw_perception.screw_order import order_heads


class LabelTracker:
    def __init__(self, mode='cross', direction=+1, match_dist=0.02, alpha=0.3, reset_after=10,
                 lock_tol_radius=0.005, lock_tol_angle=15.0, expected_n=4):
        self.mode, self.direction = mode, direction
        self.match_dist, self.alpha, self.reset_after = match_dist, alpha, reset_after
        self.lock_tol_radius, self.lock_tol_angle, self.expected_n = lock_tol_radius, lock_tol_angle, expected_n
        self.reset()

    def reset(self):
        self.heads = []        # locked Heads, sorted by id
        self.order = []        # the same Heads in drive order
        self.misses = 0
        self.last_matched = 0

    @property
    def locked(self):
        return bool(self.heads)

    def update(self, points, center, normal, start_point=None, start_id=None):
        """points: world positions of the detected screws (on the face). Returns True if labels were locked now."""
        points = [np.asarray(p, dtype=float) for p in points]
        if not self.locked:
            return self._try_lock(points, np.asarray(center, dtype=float), np.asarray(normal, dtype=float),
                                  start_point, start_id)
        self._match(points)
        return False

    def _try_lock(self, points, center, n, start_point, start_id):
        if len(points) != self.expected_n:
            return False
        frame = frame_from_normal(n)
        heads = []
        for p in points:
            rel = p - center
            h = Head(point=p.copy())
            h.angle_deg = float(np.degrees(np.arctan2(rel @ frame[:, 1], rel @ frame[:, 0])) % 360.0)
            h.radius_m = float(np.linalg.norm(rel - (rel @ n) * n))
            heads.append(h)
        heads.sort(key=lambda h: h.angle_deg)
        for i, h in enumerate(heads, start=1):
            h.id = i
        ok, _ = check_circle(heads, self.lock_tol_radius, self.lock_tol_angle, self.expected_n)
        if not ok:
            return False
        self.heads = heads
        self.order = order_heads(heads, self.mode, start_id=start_id, start_point=start_point,
                                 direction=self.direction)
        self.misses = 0
        return True

    def _match(self, points):
        pairs = sorted(((np.linalg.norm(p - h.point), i, j)
                        for i, p in enumerate(points) for j, h in enumerate(self.heads)), key=lambda x: x[0])
        used_p, used_h, matched = set(), set(), 0
        for dist, i, j in pairs:
            if dist > self.match_dist:
                break
            if i in used_p or j in used_h:
                continue
            used_p.add(i)
            used_h.add(j)
            h = self.heads[j]
            h.point = (1 - self.alpha) * h.point + self.alpha * points[i]
            matched += 1
        self.last_matched = matched
        if matched:
            self.misses = 0
        elif len(points) >= self.expected_n:
            self.misses += 1
            if self.misses >= self.reset_after:
                self.reset()
