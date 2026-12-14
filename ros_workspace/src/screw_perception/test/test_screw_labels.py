"""Run: PYTHONPATH=$PWD:$PYTHONPATH /usr/bin/python3 test/test_screw_labels.py"""
import numpy as np

from screw_perception.screw_labels import LabelTracker

UP = np.array([0.0, 0.0, 1.0])
C = np.array([0.0, -0.5, 0.05])


def ring(rot_deg=0.0, r=0.0325, centre=C):
    a = np.radians(rot_deg + np.array([20.0, 110.0, 200.0, 290.0]))
    return [centre + np.array([r * np.cos(x), r * np.sin(x), 0.0]) for x in a]


rng = np.random.default_rng(0)
pts = ring()

# needs four to lock; three do not
t = LabelTracker()
assert not t.update(pts[:3], C, UP) and not t.locked
assert t.update(pts, C, UP) and t.locked
ids = {tuple(np.round(h.point, 4)): h.id for h in t.heads}
order = [h.id for h in t.order]
assert order[0] == 1 and sorted(order) == [1, 2, 3, 4] and order[1] == 3, order     # cross, 1 then opposite

# shuffled, noisy detections keep the same labels and order
for _ in range(50):
    noisy = [p + rng.normal(0, 0.001, 3) for p in pts]
    rng.shuffle(noisy)
    t.update(noisy, C, UP)
assert [h.id for h in t.order] == order
for h in t.heads:
    key = min(ids, key=lambda k: np.linalg.norm(np.array(k) - h.point))
    assert ids[key] == h.id and np.linalg.norm(np.array(key) - h.point) < 0.003

# a partial view (2 screws) still updates and does not reset
t.update(pts[:2], C, UP)
assert t.locked and t.last_matched == 2

# the part is rotated: labels do not move while it is still matched, then the part is moved -> reset
for _ in range(20):
    t.update(ring(0.0, centre=C + np.array([0.15, 0.0, 0.0])), C, UP)
assert not t.locked
assert t.update(ring(0.0, centre=C + np.array([0.15, 0.0, 0.0])), C + np.array([0.15, 0, 0]), UP)

# bad geometry (two screws on top of each other) never locks
bad = [C + np.array([0.03, 0, 0]), C + np.array([0.031, 0, 0]), C + np.array([0, 0.03, 0]), C + np.array([0, 0.031, 0])]
assert not LabelTracker().update(bad, C, UP)

# start point picks the first screw
t2 = LabelTracker()
t2.update(pts, C, UP, start_point=pts[2])
assert t2.order[0].id == min(t2.heads, key=lambda h: np.linalg.norm(h.point - pts[2])).id
print('ok')
