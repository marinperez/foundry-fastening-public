"""Seating check on saved captures (no robot): reads <state>_A_f*.npz and <state>_B_f*.npz from capture_rgbd.py.

    cd ~/ros_workspace/src/screw_perception
    PYTHONPATH=$PWD:$HOME/ros_workspace/src/screw_tightening:$PYTHONPATH /usr/bin/python3 \\
        -m screw_perception.seat_check_offline seated one two --dir ~/robot_starter/cap2 [--json out.json]

Per state it prints each hole's status and the dict {hole id: 'seated' | 'proud' | 'empty' | 'unknown'}.
Hole ids follow the screw cell's rule (screw_tightening.perception.find_holes_in_frame): each hole's angle is measured
counter-clockwise from the +x axis of base_link around the centre of the 4 holes, and id 1 is the smallest angle.
The captures are in `world`, which is base_link turned by 90 deg about z (checked with the live TF on 11 Dec), so positions
are converted first. In the live cell the ids come from the cell itself (and are kept by keep_ids if the ring turns).
"""
import argparse
import glob
import json
import os
from collections import Counter
from types import SimpleNamespace

import numpy as np

from screw_perception import pipeline
from screw_perception.screw_heads import pixel_ray
from screw_perception.seat_check import judge, summary, triangulate


def read_view(folder, state, view, frames):
    """Holes (kind, pixel) fused over the first `frames` captures of one view, plus the camera pose and intrinsics."""
    from screw_tightening import config
    from screw_tightening.perception import find_holes_in_frame
    files = sorted(glob.glob(os.path.join(folder, f'{state}_{view}_f*.npz')))[:frames]
    if not files:
        raise RuntimeError(f'no files {state}_{view}_f*.npz in {folder}')
    seen, pose, zface = [], None, []
    for path in files:
        d = np.load(path)
        T = d['T_world_frame']
        R, t, K = T[:3, :3], T[:3, 3], d['K']
        res = pipeline.run(d['depth'], K, R, t, pipeline.Params(min_top_height=config.MIN_TOP_HEIGHT,
                                                                max_top_height=config.MAX_TOP_HEIGHT))
        if not res.ok:
            continue
        part = SimpleNamespace(center=res.top_center, normal=res.top_n, d=res.top_d, radius=res.top_radius)
        image = np.ascontiguousarray(d['color'][..., ::-1])
        holes, _, _ = find_holes_in_frame(image, d['depth'].shape, K, R, t, part)
        if holes is None:
            continue
        seen.append([(h.kind, np.array(h.px, float)) for h in holes])
        pose, zface = (R, t, K), zface + [res.top_center[2]]
    if not seen:
        raise RuntimeError(f'{state} view {view}: no usable frame')
    ref = seen[0]
    out = []
    for k, (_, px0) in enumerate(ref):
        group = [min(frame, key=lambda h: np.linalg.norm(h[1] - px0)) for frame in seen]
        kind = Counter(g[0] for g in group).most_common(1)[0][0]
        out.append((kind, np.median([g[1] for g in group if g[0] == kind], axis=0)))
    return dict(holes=out, R=pose[0], t=pose[1], K=pose[2], z=float(np.median(zface)), n=len(seen))


def check_state(folder, state, frames, up=np.array([0.0, 0.0, 1.0]), seated_z=None, abs_tol=None):
    A, B = read_view(folder, state, 'A', frames), read_view(folder, state, 'B', frames)

    def ray(view, px):
        return view['R'] @ pixel_ray(view['K'], *px)

    def on_level(view, px):
        d = ray(view, px)
        return (view['t'] + d * (A['z'] - view['t'][2]) / d[2])[:2]
    pa = np.array([on_level(A, h[1]) for h in A['holes']])
    pb = np.array([on_level(B, h[1]) for h in B['holes']])
    match = [int(np.argmin(np.linalg.norm(pb - q, axis=1))) for q in pa]
    if len(set(match)) != len(match):
        raise RuntimeError(f'{state}: could not pair the holes between views A and B')
    tops, miss = {}, {}
    base = np.column_stack((-pa[:, 1], pa[:, 0]))              # world -> base_link: a turn of +90 deg about z
    centre = base.mean(0)
    angle = np.degrees(np.arctan2(base[:, 1] - centre[1], base[:, 0] - centre[0])) % 360
    for rank, i in enumerate(np.argsort(angle), start=1):
        j = match[i]
        ka, kb = A['holes'][i][0], B['holes'][j][0]
        if ka == 'hole' and kb == 'hole':
            tops[rank] = None
        elif ka != kb:
            tops[rank] = 'unknown'
        else:
            p, m = triangulate(A['t'], ray(A, A['holes'][i][1]), B['t'], ray(B, B['holes'][j][1]))
            tops[rank], miss[rank] = p, m
    kw = {} if abs_tol is None else dict(abs_tol=abs_tol)
    states, info = judge(tops, seated_z=seated_z, **kw)
    return states, info, dict(angle={r + 1: float(angle[i]) for r, i in enumerate(np.argsort(angle))}, miss=miss,
                              frames=(A['n'], B['n']))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('states', nargs='+')
    ap.add_argument('--dir', default=os.path.expanduser('~/robot_starter/cap2'))
    ap.add_argument('--frames', type=int, default=4, help='captures per view to use')
    ap.add_argument('--json', help='write {state: {hole id: status}} here')
    ap.add_argument('--seated-z', type=float, help='fixed height of a seated head top, mm (world z), see seat_check.judge')
    ap.add_argument('--abs-tol', type=float, help='mm above --seated-z that counts as proud (default 2.5)')
    args = ap.parse_args()
    allstates = {}
    for state in args.states:
        try:
            states, info, extra = check_state(args.dir, state, args.frames,
                                              seated_z=None if args.seated_z is None else args.seated_z / 1000,
                                              abs_tol=None if args.abs_tol is None else args.abs_tol / 1000)
        except RuntimeError as error:
            print(f'\n{state}: {error}')
            continue
        allstates[state] = states
        print(f"\n{state}  (frames A/B {extra['frames'][0]}/{extra['frames'][1]})")
        for i, s in states.items():
            r = info['rise_mm'].get(i)
            print(f"  hole {i}  angle {extra['angle'][i]:5.1f}  {s:8s}" + ('' if r is None else f'  {r:+.2f} mm above the reference'))
        print('  ' + summary(states))
        print('  ' + str(states))
        for n in info['notes']:
            print('  note:', n)
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(allstates, f, indent=1)
        print(f'\nwrote {args.json}')


if __name__ == '__main__':
    main()
