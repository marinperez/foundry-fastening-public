"""Replay the screw order on a saved capture (no robot): labels, drive order, and a step-by-step video.

    cd ~/ros_workspace/src/screw_perception
    PYTHONPATH=$PWD:$PYTHONPATH /usr/bin/python3 -m screw_perception.screw_order_offline \
        ~/robot_starter/rgbd_capture.npz --out /tmp/order     # writes order.png, order.mp4, order.json
S<id> = label (counter-clockwise from above); the big number in the circle = drive order.
"""
import argparse
import json

import cv2
import numpy as np

from screw_perception import model_guided_v2 as detector
from screw_perception import pipeline, screw_heads
from screw_perception.geometry import frame_from_normal
from screw_perception.screw_order import order_heads
from screw_perception.screw_overlay import draw


def ring_guided(bgr, res, K, R, t, ring_radius=0.046, inner=0.43, outer=0.88):
    """ring_guided_live's detector on a capture: project the top-face annulus, crop, pick four."""
    from screw_perception import ring_guided_live as rg     # imports rclpy: ROS must be sourced
    C, F = np.asarray(res.top_center), frame_from_normal(res.top_n)
    ang = np.linspace(0, 2 * np.pi, 96, endpoint=False)

    def px(world):
        c = (world - t) @ R
        return np.column_stack([K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]])

    def ring(r):
        return np.rint(px(C + (np.cos(ang)[:, None] * F[:, 0] + np.sin(ang)[:, None] * F[:, 1]) * r)).astype(np.int32)
    out_px, in_px = ring(ring_radius * outer), ring(ring_radius * inner)
    center = px(C[None, :])[0]
    mask = np.zeros(bgr.shape[:2], np.uint8)
    cv2.fillPoly(mask, [out_px], 255)
    cv2.fillPoly(mask, [in_px], 0)
    ys, xs = np.where(mask > 0)
    if len(xs) < 50:
        return None
    pad = 35
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    crop = bgr[y0:ys.max() + pad + 1, x0:xs.max() + pad + 1]
    cands = []
    for c in rg.internal_candidates(crop):
        c = dict(c, x=float(c['x']) + x0, y=float(c['y']) + y0, quality=float(c.get('quality', c.get('score', .5))))
        if mask[round(c['y']), round(c['x'])]:
            cands.append(c)
    group, _ = rg.pick_four(cands, center, out_px)
    return group


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('capture')
    ap.add_argument('--out', default='order', help='output prefix')
    ap.add_argument('--mode', default='cross', choices=['cross', 'cw', 'ccw'])
    ap.add_argument('--start-id', type=int, default=None)
    ap.add_argument('--min_top_height', type=float, default=0.07)
    ap.add_argument('--max_top_height', type=float, default=0.13)
    ap.add_argument('--table_tol', type=float, default=0.005)
    ap.add_argument('--detector', default='ring', choices=['ring', 'v2'],
                    help='ring: ring_guided_live (default); v2: model_guided_v2 on the whole image')
    ap.add_argument('--pixels', type=float, nargs='+', default=None,
                    help='skip the 2D detector: u1 v1 r1 u2 v2 r2 ... (full-res pixels)')
    ap.add_argument('--width', type=int, default=960, help='output image width')
    ap.add_argument('--step-seconds', type=float, default=1.5)
    a = ap.parse_args()

    data = np.load(a.capture)
    T = data['T_world_frame']
    R, t, K, depth = T[:3, :3], T[:3, 3], data['K'], data['depth']
    res = pipeline.run(depth, K, R, t, pipeline.Params(
        min_top_height=a.min_top_height, max_top_height=a.max_top_height, table_tol=a.table_tol))
    print(res.message)
    if not res.ok:
        return
    bgr = cv2.cvtColor(data['color'], cv2.COLOR_RGB2BGR)
    if a.pixels:
        v = a.pixels
        screws = [{'x': v[i], 'y': v[i + 1], 'r': v[i + 2]} for i in range(0, len(v), 3)]
    else:
        screws = (ring_guided(bgr, res, K, R, t) if a.detector == 'ring'
                  else detector.find_best_group(detector.find_candidates(bgr)))
    if screws is None:
        print('no valid four-screw group: rescan')
        return
    heads = screw_heads.measure_heads(depth, K, R, t, res.top_n, res.top_d, screws, ring_center=res.top_center)
    print('circle check:', screw_heads.check_circle(heads)[1])
    seq = order_heads(heads, a.mode, start_id=a.start_id)
    print('label -> drive order:', ', '.join(f'#{i + 1}=S{h.id}' for i, h in enumerate(seq)))

    scale = a.width / bgr.shape[1]
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(a.out + '.png', draw(small, seq, None, scale))
    json.dump([{'order': i + 1, 'label': h.id, 'angle_deg': h.angle_deg, 'point_world': h.point.tolist()}
               for i, h in enumerate(seq)], open(a.out + '.json', 'w'), indent=1)

    vw = cv2.VideoWriter(a.out + '.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 10, (small.shape[1], small.shape[0]))
    if vw.isOpened():
        for step in range(-1, len(seq) + 1):
            frame = draw(small, seq, step, scale)
            for _ in range(int(a.step_seconds * 10)):
                vw.write(frame)
        vw.release()
    else:
        print('could not open a video writer; use the PNG')
    print('wrote', a.out + '.png', a.out + '.json', a.out + '.mp4')


if __name__ == '__main__':
    main()
