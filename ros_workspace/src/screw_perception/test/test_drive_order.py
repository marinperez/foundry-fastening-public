"""Self-test, no robot, no ROS:  python3 test/test_drive_order.py"""
import itertools
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from screw_perception.screw_order import drive_order   # noqa: E402

POINTS = {1: (.03, 0, 0), 2: (0, .03, 0), 3: (-.03, 0, 0), 4: (0, -.03, 0)}       # counter-clockwise
NEAR = {i: np.array(p) * 1.2 for i, p in POINTS.items()}                           # bit tip next to hole i


def holes(empty=()):
    return [SimpleNamespace(id=i, kind='hole' if i in empty else 'screw', point=np.array(p))
            for i, p in POINTS.items()]


def ids(hs, states, near=1):
    order, skipped = drive_order(hs, states, start_point=NEAR[near])
    assert sorted([h.id for h in order] + list(skipped)) == [1, 2, 3, 4]           # every hole accounted for
    return [h.id for h in order]


def raises(function):
    try:
        function()
    except ValueError:
        return True
    return False


# the example we agreed on: 2 empty, 4 seated, bit nearest 1
assert ids(holes(empty=[2]), {1: 'proud', 2: 'empty', 3: 'proud', 4: 'seated'}) == [1, 3]
# all proud: cross order, starting nearest the bit; the listing order of the holes does not matter
ALL = {i: 'proud' for i in POINTS}
assert ids(holes(), ALL, near=1) == [1, 3, 2, 4]
assert ids(holes()[::-1], ALL, near=3) == [3, 1, 4, 2]
# nearest hole is empty: start at a proud one and still do the opposite pair together
assert set(ids(holes(empty=[1]), {**ALL, 1: 'empty'}, near=1)[:2]) == {2, 4}
# nothing to do
assert ids(holes(), {i: 'seated' for i in POINTS}) == []
# unknown, missing and disagreeing states are never driven
assert ids(holes(), {1: 'unknown', 3: 'proud'}) == [3]
assert ids(holes(empty=[3]), ALL) == [1, 2, 4] or ids(holes(empty=[3]), ALL) == [1, 4, 2]
assert 'camera sees no screw' in drive_order(holes(empty=[3]), ALL)[1][3]
assert 'camera sees a screw' in drive_order(holes(), {**ALL, 2: 'empty'})[1][2]
# mistakes in the states are errors, not silently skipped screws
assert raises(lambda: drive_order(holes(), {**ALL, 5: 'proud'}))
assert raises(lambda: drive_order(holes(), {**ALL, 1: 'Proud'}))
# every combination: exactly the proud ones, starting nearest, and any opposite pair that starts stays together
for combo in itertools.product(('proud', 'seated', 'empty', 'unknown'), repeat=4):
    states = dict(zip(POINTS, combo))
    hs = holes(empty=[i for i, s in states.items() if s == 'empty'])
    want = {i for i, s in states.items() if s == 'proud'}
    for near in POINTS:
        got = ids(hs, states, near)
        assert set(got) == want and len(got) == len(want), (states, got)
        if near in want:
            assert got[0] == near
            opposite = (near + 1) % 4 + 1
            if opposite in want:
                assert got[1] == opposite, (states, near, got)
print('drive_order ok')
