"""Screw head 3D poses + seating check on a saved capture (no robot).

    cd ~/ros_workspace/src/screw_perception
    PYTHONPATH=$PWD:$PYTHONPATH /usr/bin/python3 -m screw_perception.screw_heads_offline ~/robot_starter/rgbd_capture.npz
"""
import argparse

import cv2
import numpy as np

from screw_perception import model_guided_v2 as detector
from screw_perception import pipeline, screw_heads


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('capture')
    ap.add_argument('--min_top_height', type=float, default=0.07)
    ap.add_argument('--max_top_height', type=float, default=0.13)
    ap.add_argument('--table_tol', type=float, default=0.005)
    ap.add_argument('--head_height', type=float, default=screw_heads.HEAD_HEIGHT)
    ap.add_argument('--pixels', type=float, nargs='+', default=None,
                    help='skip the 2D detector: u1 v1 r1 u2 v2 r2 ... (full-res pixels)')
    ap.add_argument('--save', default=None, help='write an annotated image here')
    a = ap.parse_args()

    data = np.load(a.capture)
    T = data['T_world_frame']
    R, t, K, depth = T[:3, :3], T[:3, 3], data['K'], data['depth']
    params = pipeline.Params(min_top_height=a.min_top_height, max_top_height=a.max_top_height,
                             table_tol=a.table_tol)
    res = pipeline.run(depth, K, R, t, params)
    print(res.message)
    if not res.ok:
        return

    bgr = cv2.cvtColor(data['color'], cv2.COLOR_RGB2BGR)
    if a.pixels:
        v = a.pixels
        screws = [{'x': v[i], 'y': v[i + 1], 'r': v[i + 2]} for i in range(0, len(v), 3)]
    else:
        cands = detector.find_candidates(bgr)
        screws = detector.find_best_group(cands)
        if screws is None:
            print(f'{len(cands)} candidates, no valid four-screw group: rescan')
            return

    heads = screw_heads.measure_heads(depth, K, R, t, res.top_n, res.top_d, screws,
                                      ring_center=res.top_center, head_height=a.head_height)
    ok, text = screw_heads.check_circle(heads)
    print(f'bolt circle check: {"OK" if ok else "FAIL"}: {text}')
    print(f'face {res.top_height * 1000:.1f} mm above table; expected seated head {a.head_height * 1000:.1f} mm')
    print('id  angle  radius   proud(global)  proud(local)   gap     noise  pixels   point (world)')
    for h in heads:
        print(f'S{h.id}  {h.angle_deg:5.1f}  {h.radius_m * 1000:5.1f}   {h.proud * 1000:8.2f} mm  '
              f'{h.proud_local * 1000:8.2f} mm  {h.gap * 1000:+6.2f}  {h.spread * 1000:5.2f}  '
              f'{h.n_pixels:5d}   {np.round(h.point, 4)}')
    gaps = np.array([h.proud_local for h in heads])
    print(f'spread between heads: {1000 * (gaps.max() - gaps.min()):.2f} mm (max - min)')

    if a.save:
        for h in heads:
            c = (round(h.px[0]), round(h.px[1]))
            cv2.circle(bgr, c, 14, (0, 255, 0), 2)
            cv2.putText(bgr, f'S{h.id} {h.proud_local * 1000:.1f}mm', (c[0] + 16, c[1] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imwrite(a.save, bgr)
        print('saved', a.save)


if __name__ == '__main__':
    main()
