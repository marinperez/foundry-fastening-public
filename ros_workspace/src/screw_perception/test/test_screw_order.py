"""Run: PYTHONPATH=$PWD:$PYTHONPATH python3 test/test_screw_order.py"""
import numpy as np

from screw_perception.screw_heads import Head
from screw_perception.screw_order import order_heads


def ring(n):
    return [Head(id=i + 1, point=np.array([np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n), 0.0]))
            for i in range(n)]


def ids(seq):
    return [h.id for h in seq]


h4 = ring(4)
assert ids(order_heads(h4)) == [1, 3, 2, 4]
assert ids(order_heads(h4, start_id=2)) == [2, 4, 3, 1]
assert ids(order_heads(h4, 'cross', direction=-1)) == [1, 3, 4, 2]
assert ids(order_heads(h4, 'ccw')) == [1, 2, 3, 4]
assert ids(order_heads(h4, 'cw')) == [1, 4, 3, 2]
# nearest to a point near head 3 (-1, 0)
assert ids(order_heads(h4, start_point=[-0.9, 0.1, 0]))[0] == 3
for n in (3, 5, 6, 8):
    for mode in ('cross', 'cw', 'ccw'):
        assert sorted(ids(order_heads(ring(n), mode))) == list(range(1, n + 1)), (n, mode)
assert order_heads([]) == []
print('ok')
