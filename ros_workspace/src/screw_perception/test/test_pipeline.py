"""Regression test: the part-finding pipeline on a real capture (skipped if the capture is missing).

Needs OpenCV; run as
    PYTHONPATH=$PWD:$PYTHONPATH /usr/bin/python3 test/test_pipeline.py
The capture (rgbd_capture.npz, from capture_rgbd.py) is not in git; set SCREW_CAPTURE to its path.
Known truth from the capture: table level to ~1 deg, a ring whose top face is ~97 mm above the
table and tilted ~3-4 deg, centred at about (0.000, -0.527) in world (the mean of its four screws).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

PATH = os.environ.get('SCREW_CAPTURE', os.path.expanduser('~/robot_starter/rgbd_capture.npz'))
RING_XY = np.array([0.000, -0.527])


def test_real_capture():
    if not os.path.exists(PATH):
        print('skip  test_real_capture (no capture at', PATH + ')')
        return
    from screw_perception import pipeline
    data = np.load(PATH)
    T = data['T_world_frame']
    res = pipeline.run(data['depth'], data['K'], T[:3, :3], T[:3, 3])
    assert res.ok, res.message
    assert np.degrees(np.arccos(res.table_n[2])) < 1.5, 'table should be level'
    assert 0.090 < res.top_height < 0.105, res.top_height
    tilt = np.degrees(np.arccos(np.clip(res.top_n @ res.table_n, -1, 1)))
    assert 2.0 < tilt < 6.0, tilt
    assert np.linalg.norm(res.top_center[:2] - RING_XY) < 0.008, res.top_center
    assert 0.030 < res.top_radius < 0.070, res.top_radius


def test_roi_excludes_the_part():
    if not os.path.exists(PATH):
        return
    from screw_perception import pipeline
    data = np.load(PATH)
    T = data['T_world_frame']
    p = pipeline.Params(roi_min_x=0.15, roi_max_x=1.0)    # a box that does not contain the ring
    res = pipeline.run(data['depth'], data['K'], T[:3, :3], T[:3, 3], p)
    assert not res.ok or np.linalg.norm(res.top_center[:2] - RING_XY) > 0.05


def test_group_objects_synthetic():
    from screw_perception.pipeline import group_objects
    rng = np.random.default_rng(5)
    a = np.column_stack((rng.uniform(0, 0.05, 800), rng.uniform(0, 0.05, 800), np.zeros(800)))
    b = np.column_stack((rng.uniform(0.30, 0.35, 800), rng.uniform(0, 0.05, 800), np.zeros(800)))
    labels, n = group_objects(np.vstack((a, b)), 0.004, 3)
    assert n == 2 and len(set(labels[:800])) == 1 and len(set(labels[800:])) == 1
    assert labels[0] != labels[-1]


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok  ', name)
