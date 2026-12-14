"""Run the part-finding pipeline on a saved capture (no robot, no camera, no ROS graph).

    cd ~/ros_workspace/src/screw_perception
    python3 -m screw_perception.offline ~/robot_starter/rgbd_capture.npz

The .npz comes from capture_rgbd.py: depth, color (RGB), K, T_world_frame (camera -> world).
Any pipeline.Params number can be overridden, e.g.  --table_tol 0.004 --roi_min_x -0.2
"""
import argparse
from dataclasses import fields

import numpy as np

from screw_perception import pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('capture')
    defaults = pipeline.Params()
    for f in fields(pipeline.Params):
        if f.name == 'seed':
            continue
        parser.add_argument(f'--{f.name}', type=type(getattr(defaults, f.name)),
                            default=getattr(defaults, f.name))
    args = parser.parse_args()

    data = np.load(args.capture)
    values = {f.name: getattr(args, f.name) for f in fields(pipeline.Params)
              if hasattr(args, f.name)}
    params = pipeline.Params(**values)
    T = data['T_world_frame']
    result = pipeline.run(data['depth'], data['K'], T[:3, :3], T[:3, 3], params)

    print(result.message)
    if result.ok:
        np.set_printoptions(precision=4, suppress=True)
        print(f'table normal {result.table_n} (tilt {np.degrees(np.arccos(result.table_n[2])):.2f} deg)')
        print(f'top   normal {result.top_n}')
        print(f'part centre (circle fit) {result.top_center}   radius {result.top_radius * 1000:.1f} mm')
        print(f'part centre (plain mean) {result.top_centroid}   '
              f'difference {np.linalg.norm(result.top_center - result.top_centroid) * 1000:.1f} mm')
        b = result.object_box
        print(f'object crop box x {b[0]:.3f}..{b[1]:.3f}  y {b[2]:.3f}..{b[3]:.3f}  '
              f'({len(result.object_pts)} pts)')


if __name__ == '__main__':
    main()
