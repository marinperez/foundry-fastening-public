"""Overall verdict for a screw run: did each screw go all the way in, and does a person need to look at it?

Combines, per screw (hole id):
  * the camera check   (seat_check: parallax from views A and B -> seated / proud / empty / unknown),
  * the controller     (OK status, torque, tightening angle),
  * the arm            (how far the bit travelled during the feed),
and prints  OK  or  CHECK  with the reasons, plus the dict {hole id: 'seated' | 'proud' | 'empty' | 'unknown'}.

A screw is OK only if EVERY available check agrees it is in. Anything missing, unknown or in disagreement is CHECK:
a screw nobody has looked at is not a good screw. Angle and travel limits are OFF until there is data from real
runs (a Limits file, see below); until then they are only printed.

Controller/arm results come from a JSON file written during the run (RunLog below):
    {"1": {"ok": true, "torque_nm": 0.21, "angle_deg": 8964, "travel_mm": 11.3, "time_s": 10.8}, ...}
Limits file (optional):   {"angle_deg": [min, max], "travel_mm": [min, max]}

    cd ~/ros_workspace/src/screw_perception
    PYTHONPATH=$PWD:$HOME/ros_workspace/src/screw_tightening:$PYTHONPATH /usr/bin/python3 -m screw_perception.verify_run \\
        two --dir ~/robot_starter/cap2 --results run_results.json [--limits limits.json] [--json verdict.json]
"""
import argparse
import json
import os
import sys


class RunLog:
    """Write one record per screw as the run goes (the screw cell can call add() after each screw)."""

    def __init__(self, path):
        self.path, self.data = path, {}

    def add(self, hole_id, ok, torque_nm=None, angle_deg=None, travel_mm=None, time_s=None):
        self.data[str(hole_id)] = dict(ok=bool(ok), torque_nm=torque_nm, angle_deg=angle_deg, travel_mm=travel_mm,
                                       time_s=time_s)
        tmp = self.path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.data, f, indent=1)
        os.replace(tmp, self.path)


def _in_band(value, band):
    return band is None or value is None or band[0] <= value <= band[1]


def verify(parallax, results=None, limits=None, rise_mm=None, use_controller=True):
    """parallax {id: state}; results {id: record} or None; limits {'angle_deg': [a, b], 'travel_mm': [a, b]} or None.

    Returns {id: {'verdict': 'OK' | 'CHECK' | 'EMPTY', 'reasons': [...], 'camera': state, 'controller': record | None}}.
    """
    results = {int(k): v for k, v in (results or {}).items()}
    limits, rise_mm, out = limits or {}, rise_mm or {}, {}
    for i, state in sorted(parallax.items()):
        if state == 'empty':
            out[i] = dict(verdict='EMPTY', reasons=['no screw in this hole'], camera=state, controller=results.get(i))
            continue
        why, r = [], results.get(i)
        if state == 'proud':
            why.append(f"the head sits {rise_mm[i]:.1f} mm above the seated ones: not all the way in" if i in rise_mm
                       else 'the head sits above the seated ones: not all the way in')
        elif state == 'unknown':
            why.append('the camera check could not judge this screw')
        elif state != 'seated':
            why.append(f'unexpected camera state {state!r}')
        if not use_controller:
            r = None
        elif r is None:
            why.append('no controller result recorded for this screw')
        else:
            if not r.get('ok'):
                why.append('the controller did not report a good tightening'
                           + (f" ({r['torque_nm']:.2f} Nm)" if r.get('torque_nm') is not None else ''))
            elif state == 'proud':
                why.insert(0, 'torque was reached but the head is high: possible cross-thread or stripped thread')
            if not _in_band(r.get('angle_deg'), limits.get('angle_deg')):
                why.append(f"tightening angle {r['angle_deg']} deg is outside {limits['angle_deg']}")
            if not _in_band(r.get('travel_mm'), limits.get('travel_mm')):
                why.append(f"arm travel {r['travel_mm']:.1f} mm is outside {limits['travel_mm']}")
        out[i] = dict(verdict='CHECK' if why else 'OK', reasons=why, camera=state, controller=r, camera_only=not use_controller)
    return out


def report(verdicts, rise_mm=None):
    """Printable text, one line per screw and a summary line."""
    lines = []
    for i, v in verdicts.items():
        r = v['controller']
        cam = v['camera'] + (f" ({rise_mm[i]:+.1f} mm)" if rise_mm and i in rise_mm else '')
        ctl = 'not used' if r is None and v.get('camera_only') else 'no result' if r is None else ', '.join(filter(None, [
            'OK' if r.get('ok') else 'NOT OK',
            f"{r['torque_nm']:.2f} Nm" if r.get('torque_nm') is not None else None,
            f"{r['angle_deg']} deg" if r.get('angle_deg') is not None else None,
            f"travel {r['travel_mm']:.1f} mm" if r.get('travel_mm') is not None else None]))
        lines.append(f"  screw {i}: {v['verdict']:5s}  camera: {cam};  controller: {ctl}")
        for why in v['reasons'] if v['verdict'] != 'OK' else []:
            lines.append(f"            - {why}")
    ok = [i for i, v in verdicts.items() if v['verdict'] == 'OK']
    bad = [i for i, v in verdicts.items() if v['verdict'] == 'CHECK']
    empty = [i for i, v in verdicts.items() if v['verdict'] == 'EMPTY']
    text = f"{len(ok)} of {len(verdicts) - len(empty)} screws OK"
    if bad:
        text += '; NEEDS A PERSON TO CHECK: screw ' + ', '.join(map(str, bad))
    if empty:
        text += '; empty hole(s): ' + ', '.join(map(str, empty))
    return '\n'.join(lines + ['  ' + text])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('state', help='capture set name: <state>_A_f*.npz and <state>_B_f*.npz')
    ap.add_argument('--dir', default=os.path.expanduser('~/robot_starter/cap2'))
    ap.add_argument('--frames', type=int, default=4)
    ap.add_argument('--results', help='JSON of controller/arm results per hole id (RunLog)')
    ap.add_argument('--camera-only', action='store_true', help='judge by the camera alone (no controller results yet)')
    ap.add_argument('--limits', help='JSON with angle_deg / travel_mm bands')
    ap.add_argument('--json', help='write the verdicts here')
    ap.add_argument('--seated-z', type=float, help='fixed height of a seated head top, mm (world z)')
    ap.add_argument('--abs-tol', type=float, help='mm above --seated-z that counts as proud (default 2.5)')
    args = ap.parse_args()
    from screw_perception.seat_check_offline import check_state
    states, info, _ = check_state(args.dir, args.state, args.frames,
                                  seated_z=None if args.seated_z is None else args.seated_z / 1000,
                                  abs_tol=None if args.abs_tol is None else args.abs_tol / 1000)
    results = json.load(open(args.results)) if args.results else None
    limits = json.load(open(args.limits)) if args.limits else None
    verdicts = verify(states, results, limits, info['rise_mm'], use_controller=not args.camera_only)
    print(f"\n{args.state}:")
    print(report(verdicts, info['rise_mm']))
    print('  ' + str(states))
    for n in info['notes']:
        print('  note:', n)
    if args.camera_only:
        print('  note: CAMERA ONLY: the controller result, angle and arm travel were not used')
    elif not limits:
        print('  note: no angle/travel limits set: those two are printed but not judged')
    if args.json:
        json.dump(dict(states=states, verdicts={str(k): v for k, v in verdicts.items()}), open(args.json, 'w'), indent=1)
    sys.exit(0 if all(v['verdict'] in ('OK', 'EMPTY') for v in verdicts.values()) else 1)


if __name__ == '__main__':
    main()
