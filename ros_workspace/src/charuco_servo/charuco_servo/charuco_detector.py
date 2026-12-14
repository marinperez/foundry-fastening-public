#!/usr/bin/env python3
"""
Detects the Standard Bots ChArUco board in the wrist camera and publishes its pose:
  TF  <image frame, e.g. camera_1_left_camera_frame_optical>  ->  charuco_board
  /charuco_pose (PoseStamped, same pose, for plotting/debugging)
  /charuco_debug_image/compressed (JPEG, detected corners and axes drawn; for Foxglove)

This replaces ar_track_alvar's `ar_marker_10` from the UR lab.
charuco_board: origin at the board center, z up out of the board.

ros2 run charuco_servo charuco_detector --ros-args \
    -p square_length:=0.0XX -p marker_length:=0.0XX
"""
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo, CompressedImage
from geometry_msgs.msg import TransformStamped, PoseStamped
from tf2_ros import TransformBroadcaster

from charuco_servo.charuco_pose import CharucoPoseEstimator, rot_to_quat, image_to_gray


class CharucoDetector(Node):
    def __init__(self):
        super().__init__('charuco_detector')
        p = self.declare_parameter
        image_topic = p('image_topic', '/camera_1/zed_node/rgb/color/rect/image').value
        # 'auto': raw image, switch to <image_topic>/compressed if no raw image arrives
        # within 3 s (large raw images often don't make it through DDS). 'raw' / 'compressed'
        # to force one.
        self.transport = p('image_transport', 'auto').value
        self.image_topic = image_topic
        info_topic = p('info_topic', '/camera_1/zed_node/rgb/color/rect/camera_info').value
        square = p('square_length', 0.0).value     # m, measure with calipers
        marker = p('marker_length', 0.0).value     # m, measure with calipers
        self.board_frame = p('board_frame', 'charuco_board').value
        self.min_corners = p('min_corners', 8).value
        self.max_err = p('max_reproj_error_px', 2.0).value
        self.period = 1.0 / p('max_rate_hz', 10.0).value
        self.debug = p('publish_debug_image', True).value
        self.debug_scale = p('debug_image_scale', 0.5).value   # shrink for the websocket

        self.est = CharucoPoseEstimator(square, marker, min_corners=self.min_corners)
        self.K = self.D = None
        self.last_t = 0.0
        self.misses = 0

        self.tf_br = TransformBroadcaster(self)
        self.pose_pub = self.create_publisher(PoseStamped, 'charuco_pose', 10)
        self.dbg_pub = (self.create_publisher(CompressedImage, 'charuco_debug_image/compressed', 1)
                        if self.debug else None)
        self.create_subscription(CameraInfo, info_topic, self.on_info, 10)
        self.got_image = False
        self.compressed_sub = None
        if self.transport in ('auto', 'raw'):
            self.create_subscription(Image, image_topic, self.on_image, qos_profile_sensor_data)
        if self.transport == 'compressed':
            self.use_compressed()
        elif self.transport == 'auto':
            self.start_time = None
            self.create_timer(1.0, self.check_stream)
        self.get_logger().info(
            f"Board 5x7 DICT_6X6, square={square} m, marker={marker} m "
            f"({'legacy' if self.est.legacy else 'new'} OpenCV aruco API {cv2.__version__}). "
            f"Listening on {image_topic}")

    def use_compressed(self):
        topic = self.image_topic + '/compressed'
        self.compressed_sub = self.create_subscription(
            CompressedImage, topic, self.on_compressed, qos_profile_sensor_data)
        self.get_logger().info(f"Using compressed images from {topic}")

    def check_stream(self):
        if self.got_image or self.compressed_sub is not None or self.K is None:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.start_time is None:
            self.start_time = now
        elif now - self.start_time > 3.0:
            self.get_logger().warn("No raw image in 3 s; switching to the compressed stream")
            self.use_compressed()

    def on_compressed(self, msg):
        if not self.ready():
            return
        gray = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            self.get_logger().error(f"could not decode compressed image ({msg.format})",
                                    throttle_duration_sec=5.0)
            return
        self.process(msg.header, gray)

    def ready(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.K is None or now - self.last_t < self.period:
            return False
        self.last_t = now
        return True

    def on_info(self, msg):
        if self.K is None:
            self.get_logger().info(f"Got camera intrinsics from {msg.header.frame_id}")
        self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.D = np.array(msg.d, dtype=np.float64) if len(msg.d) else np.zeros(5)

    def on_image(self, msg):
        self.got_image = True
        if self.compressed_sub is not None or not self.ready():
            return
        try:
            gray = image_to_gray(msg.encoding, msg.height, msg.width, msg.step, msg.data)
        except ValueError as e:
            self.get_logger().error(f"{e}; use -p image_transport:=compressed",
                                    throttle_duration_sec=5.0)
            return
        self.process(msg.header, gray)

    def process(self, header, gray):
        msg = type('ImageHeader', (), {'header': header})()

        r = self.est.estimate(gray, self.K, self.D)
        if r is None or r['err'] > self.max_err:
            self.misses += 1
            why = 'not seen' if r is None else f"reprojection error {r['err']:.2f} px"
            self.get_logger().warn(f"Board {why}", throttle_duration_sec=2.0)
            self.publish_debug(msg, gray, None)
            return
        self.misses = 0

        T = r['T']
        q = rot_to_quat(T[:3, :3])
        t = TransformStamped()
        t.header.stamp = msg.header.stamp          # pose is valid at image capture time
        t.header.frame_id = msg.header.frame_id    # camera_1_left_camera_frame_optical
        t.child_frame_id = self.board_frame
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, T[:3, 3])
        (t.transform.rotation.x, t.transform.rotation.y,
         t.transform.rotation.z, t.transform.rotation.w) = map(float, q)
        self.tf_br.sendTransform(t)

        ps = PoseStamped()
        ps.header = t.header
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, T[:3, 3])
        (ps.pose.orientation.x, ps.pose.orientation.y,
         ps.pose.orientation.z, ps.pose.orientation.w) = map(float, q)
        self.pose_pub.publish(ps)
        self.get_logger().info(
            f"board at {np.round(T[:3, 3], 3)} m from camera, {r['n']} corners, "
            f"err {r['err']:.2f} px", throttle_duration_sec=2.0)
        self.publish_debug(msg, gray, r)

    def publish_debug(self, msg, gray, r):
        if not self.dbg_pub or self.dbg_pub.get_subscription_count() == 0:
            return
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if r is not None:
            for c in r['corners']:
                cv2.circle(img, tuple(int(v) for v in c), 4, (0, 255, 0), -1)
            T = r['T']
            rvec = cv2.Rodrigues(T[:3, :3])[0]
            cv2.drawFrameAxes(img, self.K, self.D, rvec, T[:3, 3], 0.05, 3)
        if self.debug_scale != 1.0:
            img = cv2.resize(img, None, fx=self.debug_scale, fy=self.debug_scale,
                             interpolation=cv2.INTER_AREA)
        label = 'board NOT seen' if r is None else f"{r['n']} corners, {np.round(r['T'][:3, 3], 3)} m"
        cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 255) if r is None else (0, 255, 0), 2)
        ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        out = CompressedImage()
        out.header = msg.header
        out.format = 'jpeg'
        out.data = jpg.tobytes()
        self.dbg_pub.publish(out)


def main():
    rclpy.init()
    node = CharucoDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()