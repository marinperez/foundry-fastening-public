"""Self-test for screw_perception.verify_run (no ROS, no robot)."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from screw_perception.verify_run import RunLog, report, verify  # noqa: E402

GOOD = dict(ok=True, torque_nm=0.21, angle_deg=8900, travel_mm=11.0, time_s=10.5)


def test_all_good():
    v = verify({1: 'seated', 2: 'seated'}, {1: GOOD, 2: GOOD})
    assert [x['verdict'] for x in v.values()] == ['OK', 'OK']


def test_torque_ok_but_proud_is_checked():
    v = verify({1: 'seated', 2: 'proud'}, {1: GOOD, 2: GOOD}, rise_mm={2: 1.4})
    assert v[2]['verdict'] == 'CHECK' and 'cross-thread' in v[2]['reasons'][0] and v[1]['verdict'] == 'OK'


def test_missing_or_bad_result_is_checked():
    v = verify({1: 'seated', 2: 'seated', 3: 'seated'}, {1: GOOD, 2: dict(GOOD, ok=False, torque_nm=0.05)})
    assert v[1]['verdict'] == 'OK' and v[2]['verdict'] == 'CHECK' and v[3]['verdict'] == 'CHECK'


def test_unknown_camera_is_checked_and_empty_is_not_a_failure():
    v = verify({1: 'unknown', 2: 'empty'}, {1: GOOD})
    assert v[1]['verdict'] == 'CHECK' and v[2]['verdict'] == 'EMPTY'


def test_limits_only_apply_when_given():
    short = dict(GOOD, travel_mm=2.0)
    assert verify({1: 'seated'}, {1: short})[1]['verdict'] == 'OK'
    assert verify({1: 'seated'}, {1: short}, {'travel_mm': [8, 14]})[1]['verdict'] == 'CHECK'


def test_camera_only_ignores_missing_controller():
    v = verify({1: 'seated', 2: 'proud'}, None, use_controller=False)
    assert v[1]['verdict'] == 'OK' and v[2]['verdict'] == 'CHECK'
    assert 'camera: seated' in report(v) and 'not used' in report(v)


def test_runlog_roundtrip_and_report():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'run.json')
        log = RunLog(path)
        log.add(1, True, 0.2, 9000, 11.0, 10.0)
        log.add(3, False, 0.05)
        data = json.load(open(path))
        assert data['1']['ok'] and not data['3']['ok']
        text = report(verify({1: 'seated', 3: 'seated'}, data))
        assert 'NEEDS A PERSON TO CHECK: screw 3' in text


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok  ', name)
