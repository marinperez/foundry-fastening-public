"""Plan side-view camera poses on a saved capture (no robot). Same inputs as screw_heads_offline.

    PYTHONPATH=$PWD:$PYTHONPATH /usr/bin/python3 -m screw_perception.side_view_offline ~/robot_starter/rgbd_capture.npz \
        --pixels 1025 558 14 1140 600 14 985 665 14 1095 712 14
"""
import argparse

import numpy as np

from screw_perception import pipeline, screw_heads, side_view


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('capture')
    ap.add_argument('--pixels', type=float, nargs='+', required=True)
    ap.add_argument('--standoff', type=float, default=0.25)
    ap.add_argument('--elevation', type=float, default=15.0)
    a = ap.parse_args()
    d = np.load(a.capture)
    T = d['T_world_frame']
    R, t, K, depth = T[:3, :3], T[:3, 3], d['K'], d['depth']
    res = pipeline.run(depth, K, R, t, pipeline.Params(min_top_height=0.07, max_top_height=0.13,
                                                        table_tol=0.005))
    print(res.message)
    v = a.pixels
    screws = [{'x': v[i], 'y': v[i + 1], 'r': v[i + 2]} for i in range(0, len(v), 3)]
    heads = screw_heads.measure_heads(depth, K, R, t, res.table_n, res.table_d, screws,
                                      ring_center=res.top_center)
    cyl = side_view.cylinder_from_pipeline(res)
    print(f'cylinder: radius {cyl.radius * 1000:.1f} mm, height {cyl.height * 1000:.1f} mm, '
          f'axis through {np.round(cyl.axis_point, 4)}')
    np.set_printoptions(precision=3, suppress=True)
    for sv in side_view.side_views(cyl, heads, res.table_n, res.table_d, a.standoff, a.elevation):
        p = sv.T_world_ctrl[:3, 3]
        print(f'S{sv.screw_id}: {"OK " if sv.ok else "BAD"} roll {sv.roll_deg:3.0f}  '
              f'table clearance {sv.clearance_table * 1000:5.0f} mm, part clearance {sv.clearance_part * 1000:5.0f} mm '
              f'(closest: {sv.worst})  tool0_ctrl at {p}')


if __name__ == '__main__':
    main()
