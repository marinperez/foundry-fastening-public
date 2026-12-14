"""Self-test for screw_perception.seat_check (no ROS, no robot)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from screw_perception.seat_check import judge, summary, triangulate  # noqa: E402


def pts(*z_mm):
    return {i + 1: np.array([0.03 * np.cos(i * np.pi / 2), 0.03 * np.sin(i * np.pi / 2), 0.3 + z / 1000])
            for i, z in enumerate(z_mm)}


def test_all_seated():
    s, _ = judge(pts(0, 0.3, -0.2, 0.5))
    assert set(s.values()) == {'seated'}


def test_one_and_two_proud():
    assert judge(pts(0, 1.2, 0.1, 0.0))[0] == {1: 'seated', 2: 'proud', 3: 'seated', 4: 'seated'}
    assert judge(pts(2.1, 0.1, 2.2, 0.0))[0] == {1: 'proud', 2: 'seated', 3: 'proud', 4: 'seated'}


def test_empty_and_unknown():
    t = pts(0, 1.5, 0.1, 0.0)
    t[3] = None
    s, _ = judge(t)
    assert s == {1: 'seated', 2: 'proud', 3: 'empty', 4: 'seated'}
    t[4] = 'unknown'
    s, _ = judge(t)
    assert s[4] == 'unknown'
    s, info = judge({1: pts(0)[1], 2: None, 3: None, 4: pts(1)[1]})
    assert s[1] == 'unknown' and s[2] == 'empty' and 'at least 3' in info['notes'][0]


def test_untrustworthy_reference():
    s, info = judge(pts(0, 2.0, 2.2, 3.0))          # only one seated screw
    assert set(s.values()) == {'unknown'} and 'reference' in info['notes'][0]


def test_depth_safety_net():
    s, _ = judge(pts(2, 2.2, 2.1, 2.0), depth_proud={1: 0.0015, 2: 0.0016, 3: 0.002, 4: 0.0012})
    assert set(s.values()) == {'unknown'}


def test_fixed_seated_height():
    z0 = 0.3
    assert judge(pts(0, 0.2, -0.1, 0.4), seated_z=z0)[0] == {1: 'seated', 2: 'seated', 3: 'seated', 4: 'seated'}
    assert set(judge(pts(3, 3.2, 2.9, 3.1), seated_z=z0)[0].values()) == {'unknown'}      # 4 raised: not trusted
    s, _ = judge(pts(3.2, 0, 0.1, 0.2), seated_z=z0)                                      # 1 raised, over abs_tol
    assert s[1] == 'proud'
    s, _ = judge(pts(0, 0, 0.1, 0.2))                                                      # without it: unchanged
    assert set(s.values()) == {'seated'}


def test_triangulate():
    p = np.array([0.1, -0.4, 0.05])
    a, b = np.array([-0.2, -0.4, 0.3]), np.array([0.2, -0.4, 0.3])
    mid, miss = triangulate(a, p - a, b, p - b)
    assert np.allclose(mid, p) and miss < 1e-9


def test_summary():
    text = summary({1: 'seated', 2: 'proud', 3: 'empty', 4: 'seated'})
    assert '2 of 3' in text and 'screw 2' in text and 'empty' in text


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok  ', name)
