"""Live screw labels + drive order, drawn on the camera image (no robot motion).

Consumes ring_guided_live (2D screw pixels + annotated image) and screw_detector (face pose):
  /screw_heads/centers_json        pixels of the four screws (provisional ids, ignored here)
  /screw_heads/debug/compressed    annotated image (we draw on top of it)
  /screw_perception/part_pose      top-face centre, z = face normal (up)
Each detection is put on the face plane (ray x plane, world frame). The first good set of four is labelled once
(S1..S4 counter-clockwise from above) and the drive order is fixed (cross pattern by default, start = screw
nearest the bit tip). After that the labels are matched to detections by world position, so they do not change
while the arm moves, and they are drawn by projecting the locked positions into every image.
Outputs:
  /screw_order/image/compressed    annotated image (Foxglove)
  /screw_order/markers             MarkerArray in `target_frame`: spheres, "S<label> #<order>", the path
  /screw_order/order_json          std_msgs/String: locked, order [{order, label, point}] (target_frame)
  TF  target_frame -> screw_<label>  (z = face normal, out of the part)
  /screw_order/relabel             std_srvs/Trigger: forget the labels and lock again
"""
import argparse
import json

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from screw_perception.geometry import frame_from_normal, quat_to_rot, rot_to_quat
from screw_perception.screw_heads import pixel_ray, ray_plane
from screw_perception.screw_labels import LabelTracker
from screw_perception.screw_overlay import draw


def tf_to_rt(tf):
    q, p = tf.transform.rotation, tf.transform.translation
    return quat_to_rot(q.x, q.y, q.z, q.w), np.array([p.x, p.y, p.z])


class ScrewOrderLive(Node):
    def __init__(self, args):
        super().__init__('screw_order_live')
        self.args = args
        self.tracker = LabelTracker(mode=args.mode, direction=-1 if args.clockwise else +1,
                                    match_dist=args.match_dist)
        self.pose = None            # (centre, normal) in target_frame
        self.K = None
        self.images = {}            # stamp -> decoded debug image (last few)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)
        self.tf_out = TransformBroadcaster(self)

        self.create_subscription(PoseStamped, args.pose_topic, self.on_pose, 10)
        self.create_subscription(CameraInfo, args.info_topic, self.on_info, qos_profile_sensor_data)
        self.create_subscription(CompressedImage, args.image_topic, self.on_image, 5)
        self.create_subscription(String, args.centers_topic, self.on_centers, 10)
        self.image_pub = self.create_publisher(CompressedImage, '/screw_order/image/compressed', 5)
        self.marker_pub = self.create_publisher(MarkerArray, '/screw_order/markers', 5)
        self.json_pub = self.create_publisher(String, '/screw_order/order_json', 5)
        self.create_service(Trigger, '/screw_order/relabel', self.on_relabel)
        self.get_logger().info(f'waiting for {args.pose_topic}, {args.info_topic}, {args.centers_topic}')

    # ---- inputs ----------------------------------------------------------------------------------------------
    def on_relabel(self, _req, resp):
        self.tracker.reset()
        resp.success, resp.message = True, 'labels cleared; will lock on the next good set of four'
        return resp

    def on_info(self, msg):
        self.K = np.array(msg.k, dtype=float).reshape(3, 3)

    def on_pose(self, msg):
        try:
            if msg.header.frame_id == self.args.target_frame:
                R, t = np.eye(3), np.zeros(3)
            else:
                R, t = tf_to_rt(self.tf_buffer.lookup_transform(
                    self.args.target_frame, msg.header.frame_id, Time(), timeout=Duration(seconds=0.2)))
        except TransformException as e:
            self.get_logger().warn(f'part_pose: {e}', throttle_duration_sec=3.0)
            return
        o = msg.pose.orientation
        c = msg.pose.position
        n = R @ quat_to_rot(o.x, o.y, o.z, o.w)[:, 2]
        self.pose = (R @ np.array([c.x, c.y, c.z]) + t, n / np.linalg.norm(n))

    def on_image(self, msg):
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        self.images[(msg.header.stamp.sec, msg.header.stamp.nanosec)] = img
        while len(self.images) > 4:
            self.images.pop(next(iter(self.images)))

    def on_centers(self, msg):
        if self.pose is None or self.K is None:
            self.get_logger().warn('waiting for part_pose and camera_info', throttle_duration_sec=3.0)
            return
        data = json.loads(msg.data)
        stamp = data['stamp']
        frame = data['frame_id']
        try:
            Rc, tc = tf_to_rt(self.tf_buffer.lookup_transform(
                self.args.target_frame, frame, Time(seconds=stamp['sec'], nanoseconds=stamp['nanosec']),
                timeout=Duration(seconds=0.25)))
        except TransformException as e:
            self.get_logger().warn(f'TF {frame}: {e}', throttle_duration_sec=3.0)
            return
        centre, n = self.pose
        d = -float(n @ centre)
        points = [ray_plane(tc, Rc @ pixel_ray(self.K, det['u'], det['v']), n, d)
                  for det in data.get('detections', [])]

        start_point = None
        if not self.tracker.locked and len(points) == 4:
            try:
                tip = self.tf_buffer.lookup_transform(self.args.target_frame, self.args.start_frame, Time())
                start_point = np.array([tip.transform.translation.x, tip.transform.translation.y,
                                        tip.transform.translation.z])
            except TransformException:
                pass
        if self.tracker.update(points, centre, n, start_point=start_point):
            order = ', '.join(f'#{i + 1}=S{h.id}' for i, h in enumerate(self.tracker.order))
            self.get_logger().info(f'locked labels; drive order {order}')

        if self.args.debug:
            self.debug_log(data, points, centre, n, Rc, tc)
        self.publish_world(n)
        img = self.images.get((stamp['sec'], stamp['nanosec']))
        if img is not None:
            self.publish_image(img, Rc, tc, msg_stamp=stamp, frame=frame, seen=len(points))

    def debug_log(self, data, points, centre, n, Rc, tc):
        pts = ' '.join(f'({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})' for p in points)
        self.get_logger().info(
            f'DBG cam t=({tc[0]:.3f},{tc[1]:.3f},{tc[2]:.3f}) zaxis=({Rc[0, 2]:.2f},{Rc[1, 2]:.2f},{Rc[2, 2]:.2f}) '
            f'face c=({centre[0]:.3f},{centre[1]:.3f},{centre[2]:.3f}) n=({n[0]:.2f},{n[1]:.2f},{n[2]:.2f}) '
            f'K fx={self.K[0, 0]:.1f} cx={self.K[0, 2]:.1f} cy={self.K[1, 2]:.1f} world: {pts}')
        if self.tracker.locked:
            det_px = np.array([[d['u'], d['v']] for d in data.get('detections', [])])
            for h in self.tracker.heads:
                c = (h.point - tc) @ Rc
                if c[2] <= 0:
                    continue
                uv = np.array([self.K[0, 0] * c[0] / c[2] + self.K[0, 2], self.K[1, 1] * c[1] / c[2] + self.K[1, 2]])
                near = '' if not len(det_px) else f'  nearest detection {np.linalg.norm(det_px - uv, axis=1).min():.0f}px'
                self.get_logger().info(f'DBG label S{h.id} world=({h.point[0]:.3f},{h.point[1]:.3f},{h.point[2]:.3f}) '
                                       f'-> px=({uv[0]:.0f},{uv[1]:.0f}){near}')

    # ---- outputs ---------------------------------------------------------------------------------------------
    def publish_world(self, n):
        tr = self.tracker
        if not tr.locked:
            return
        now = self.get_clock().now().to_msg()
        frame = self.args.target_frame
        face = frame_from_normal(n)
        q = rot_to_quat(face)
        out = MarkerArray()
        path = Marker(ns='path', id=0, type=Marker.LINE_STRIP, action=Marker.ADD)
        path.header.frame_id, path.header.stamp = frame, now
        path.scale.x = 0.002
        path.color.r, path.color.g, path.color.b, path.color.a = 1.0, 0.9, 0.0, 1.0
        order_json, tfs = [], []
        for i, h in enumerate(tr.order):
            p = h.point
            sph = Marker(ns='screw', id=h.id, type=Marker.SPHERE, action=Marker.ADD)
            sph.header.frame_id, sph.header.stamp = frame, now
            sph.pose.position.x, sph.pose.position.y, sph.pose.position.z = (float(v) for v in p)
            sph.pose.orientation.w = 1.0
            sph.scale.x = sph.scale.y = sph.scale.z = 0.008
            sph.color.r, sph.color.g, sph.color.b, sph.color.a = 1.0, 0.9, 0.0, 1.0
            txt = Marker(ns='text', id=h.id, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
            txt.header = sph.header
            txt.pose.position.x, txt.pose.position.y = float(p[0]), float(p[1])
            txt.pose.position.z = float(p[2]) + 0.015
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.012
            txt.color.r = txt.color.g = txt.color.b = txt.color.a = 1.0
            txt.text = f'S{h.id} #{i + 1}'
            out.markers += [sph, txt]
            pt = sph.pose.position
            path.points.append(pt)
            order_json.append({'order': i + 1, 'label': h.id, 'point': [float(v) for v in p]})
            tf = TransformStamped()
            tf.header.stamp, tf.header.frame_id, tf.child_frame_id = now, frame, f'screw_{h.id}'
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = (
                float(v) for v in p)
            (tf.transform.rotation.x, tf.transform.rotation.y,
             tf.transform.rotation.z, tf.transform.rotation.w) = (float(v) for v in q)
            tfs.append(tf)
        out.markers.append(path)
        self.marker_pub.publish(out)
        self.tf_out.sendTransform(tfs)
        self.json_pub.publish(String(data=json.dumps(
            {'locked': True, 'frame_id': frame, 'mode': self.args.mode, 'order': order_json})))

    def publish_image(self, img, Rc, tc, msg_stamp, frame, seen):
        tr = self.tracker
        if tr.locked:
            seq = []
            for h in tr.order:
                c = (h.point - tc) @ Rc      # world -> camera
                if c[2] <= 0:
                    continue
                u = self.K[0, 0] * c[0] / c[2] + self.K[0, 2]
                v = self.K[1, 1] * c[1] / c[2] + self.K[1, 2]
                seq.append(type('P', (), {'id': h.id, 'px': (u, v)}))
            img = draw(img, seq, None, 1.0)
            text = f'LOCKED  {tr.last_matched}/{len(tr.heads)} matched this frame'
        else:
            text = f'not locked: need 4 screws, see {seen}'
        cv2.putText(img, text, (12, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4)
        ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            msg = CompressedImage()
            msg.header.stamp.sec, msg.header.stamp.nanosec = msg_stamp['sec'], msg_stamp['nanosec']
            msg.header.frame_id = frame
            msg.format, msg.data = 'jpeg', jpg.tobytes()
            self.image_pub.publish(msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--mode', default='cross', choices=['cross', 'cw', 'ccw'])
    ap.add_argument('--clockwise', action='store_true',
                    help='cross pattern: the neighbour after the first pair is clockwise')
    ap.add_argument('--match-dist', type=float, default=0.02, help='m, detection -> locked label')
    ap.add_argument('--debug', action='store_true', help='log world points and reprojection error every frame')
    ap.add_argument('--target-frame', default='world')
    ap.add_argument('--start-frame', default='screwdriver_frame', help='first screw = nearest this frame at lock time')
    ap.add_argument('--pose-topic', default='/screw_perception/part_pose')
    ap.add_argument('--centers-topic', default='/screw_heads/centers_json')
    ap.add_argument('--image-topic', default='/screw_heads/debug/compressed')
    ap.add_argument('--info-topic', default='/camera_1/zed_node/rgb/color/rect/camera_info')
    args = ap.parse_args(rclpy.utilities.remove_ros_args()[1:])
    rclpy.init()
    node = ScrewOrderLive(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
