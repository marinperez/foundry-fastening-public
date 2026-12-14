"""ROS node: find the part and its top face, publish a pose to center the screwdriver on.

All the logic is in pipeline.py (table plane, object grouping + crop, top-face plane, circle).
This node only does ROS: subscribe, look up TF at the image time, run the pipeline, publish.

Inputs
  /camera_1/zed_node/depth/depth_registered   full-res depth, meters
  /camera_1/zed_node/depth/camera_info        intrinsics
Outputs, all in `target_frame` (default `world`; Foxglove: Display frame `world`)
  /screw_perception/part_pose       PoseStamped: centre of the part's top face; z = face normal
                                    (pointing up, out of the part) = the screw axis
  /screw_perception/hover_pose      PoseStamped: where the bit tip should be to sit centred
                                    `hover_height` above the face; z = -normal (the bit points down)
  /screw_perception/table_points    RANSAC inliers of the table
  /screw_perception/object_points   the chosen object (the crop)
  /screw_perception/top_points      RANSAC inliers of its top face
  /screw_perception/depth_world     thinned cloud of the whole view
  /screw_perception/markers         normal arrow, face circle, crop box, text

Run:
    ros2 run screw_perception screw_detector
Tune live, e.g.:  ros2 param set /screw_detector top_tol 0.002
Crop to a work area: ros2 param set /screw_detector roi_min_x -0.2   (also roi_max_x, roi_min_y, ...)
"""
import time
from dataclasses import fields

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from screw_perception import pipeline
from screw_perception.geometry import frame_from_normal, quat_to_rot, rot_to_quat


def depth_image_to_array(msg: Image):
    """sensor_msgs/Image (32FC1 meters, or 16UC1 millimeters) -> float32 HxW meters."""
    if msg.encoding == '32FC1':
        dtype, scale = np.dtype('<f4'), 1.0
    elif msg.encoding == '16UC1':
        dtype, scale = np.dtype('<u2'), 0.001
    else:
        raise ValueError(f'unsupported depth encoding {msg.encoding!r}')
    if msg.is_bigendian:
        dtype = dtype.newbyteorder('>')
    # step is bytes per row; it can be larger than width * itemsize
    row = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    depth = row[:, :msg.width * dtype.itemsize].copy().view(dtype).reshape(msg.height, msg.width)
    return depth.astype(np.float32) * scale


def make_cloud_xyz(header, points):
    """Fast PointCloud2 (x, y, z float32) from an Nx3 array. create_cloud_xyz32 is slow in Python."""
    cloud = PointCloud2()
    cloud.header = header
    cloud.height = 1
    cloud.width = int(len(points))
    cloud.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                    for i, n in enumerate('xyz')]
    cloud.is_bigendian = False
    cloud.point_step = 12
    cloud.row_step = 12 * cloud.width
    cloud.is_dense = True
    cloud.data = np.ascontiguousarray(points, dtype=np.float32).tobytes()
    return cloud


def make_pose(position, rotation_matrix):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in position)
    q = rot_to_quat(rotation_matrix)
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = (
        float(v) for v in q)
    return pose


class ScrewDetector(Node):
    def __init__(self):
        super().__init__('screw_detector')
        self.declare_parameter('depth_topic', '/camera_1/zed_node/depth/depth_registered')
        self.declare_parameter('info_topic', '/camera_1/zed_node/depth/camera_info')
        self.declare_parameter('target_frame', 'world')
        self.declare_parameter('max_rate_hz', 1.0)
        self.declare_parameter('view_points', 20000)    # per cloud sent to Foxglove
        self.declare_parameter('tf_timeout', 0.2)
        self.declare_parameter('hover_height', 0.05)    # m above the top face for hover_pose
        # Every pipeline.Params field is a ROS parameter with the same name (tune live).
        self.defaults = pipeline.Params()
        for f in fields(pipeline.Params):
            if f.name != 'seed':
                self.declare_parameter(f.name, getattr(self.defaults, f.name))

        self.target_frame = self.get_parameter('target_frame').value
        self.K = None
        self.last_run = 0.0
        self.rng = np.random.default_rng(0)

        self.tf_buffer = Buffer()
        # spin_thread=True so lookup_transform can wait for TF inside our callback
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)

        out = '/screw_perception/'
        self.pubs = {
            'part_pose': self.create_publisher(PoseStamped, out + 'part_pose', 1),
            'hover_pose': self.create_publisher(PoseStamped, out + 'hover_pose', 1),
            'depth_world': self.create_publisher(PointCloud2, out + 'depth_world', 1),
            'table_points': self.create_publisher(PointCloud2, out + 'table_points', 1),
            'object_points': self.create_publisher(PointCloud2, out + 'object_points', 1),
            'top_points': self.create_publisher(PointCloud2, out + 'top_points', 1),
            'markers': self.create_publisher(MarkerArray, out + 'markers', 1),
        }
        self.create_subscription(CameraInfo, self.get_parameter('info_topic').value,
                                 self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, self.get_parameter('depth_topic').value,
                                 self.on_depth, qos_profile_sensor_data)
        self.get_logger().info('Waiting for depth and camera_info')

    def params(self):
        values = {f.name: self.get_parameter(f.name).value
                  for f in fields(pipeline.Params) if f.name != 'seed'}
        return pipeline.Params(**values, seed=None)

    def on_info(self, msg: CameraInfo):
        if self.K is None:
            self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
            self.get_logger().info(
                f'Intrinsics for {msg.width}x{msg.height}: fx={self.K[0, 0]:.1f} '
                f'cx={self.K[0, 2]:.1f} cy={self.K[1, 2]:.1f}')

    def on_depth(self, msg: Image):
        if time.monotonic() - self.last_run < 1.0 / max(
                float(self.get_parameter('max_rate_hz').value), 1e-3):
            return
        if self.K is None:
            self.get_logger().warn('No camera_info yet', throttle_duration_sec=2.0)
            return
        self.last_run = time.monotonic()
        t0 = time.monotonic()

        try:
            depth = depth_image_to_array(msg)
        except ValueError as error:
            self.get_logger().error(str(error), throttle_duration_sec=5.0)
            return

        # Use the image's own timestamp: the arm may have moved since capture.
        try:
            tf = self.tf_buffer.lookup_transform(
                self.target_frame, msg.header.frame_id, msg.header.stamp,
                timeout=Duration(seconds=float(self.get_parameter('tf_timeout').value)))
        except TransformException as error:
            self.get_logger().warn(
                f'No transform {msg.header.frame_id} -> {self.target_frame}: {error}',
                throttle_duration_sec=2.0)
            return
        q, p = tf.transform.rotation, tf.transform.translation
        R, t = quat_to_rot(q.x, q.y, q.z, q.w), np.array([p.x, p.y, p.z])

        result = pipeline.run(depth, self.K, R, t, self.params(), self.rng)
        self.publish(msg.header, result)
        message = f'{result.message} ({(time.monotonic() - t0) * 1000:.0f} ms)'
        # Two separate call sites: rclpy raises if one throttled call site changes severity.
        if result.ok:
            self.get_logger().info(message, throttle_duration_sec=1.0)
        else:
            self.get_logger().warn(message, throttle_duration_sec=1.0)

    def publish(self, depth_header, result):
        header = depth_header
        header.frame_id = self.target_frame
        limit = int(self.get_parameter('view_points').value)
        rng = np.random.default_rng()

        def thin(points):
            return points if len(points) <= limit else points[
                rng.choice(len(points), limit, replace=False)]

        for name, points in (('depth_world', result.world), ('table_points', result.table_pts),
                             ('object_points', result.object_pts), ('top_points', result.top_pts)):
            if points is not None:
                self.pubs[name].publish(make_cloud_xyz(header, thin(points)))
        if not result.ok:
            return

        normal = result.top_n
        up = frame_from_normal(normal)                  # z = face normal, out of the part
        down = frame_from_normal(-normal)               # z = into the part: the bit's direction
        hover = result.top_center + float(self.get_parameter('hover_height').value) * normal
        for name, position, rotation in (('part_pose', result.top_center, up),
                                         ('hover_pose', hover, down)):
            stamped = PoseStamped()
            stamped.header = header
            stamped.pose = make_pose(position, rotation)
            self.pubs[name].publish(stamped)

        self.publish_markers(header, result, up)

    def publish_markers(self, header, result, frame):
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        # An ARROW points along its own +x axis, so turn the frame so that x = the face normal.
        arrow_frame = np.column_stack((frame[:, 2], frame[:, 1], -frame[:, 0]))
        arrow = self.marker(header, 0, Marker.ARROW, result.top_center, arrow_frame,
                            (0.0, 0.4, 1.0), 0.9)
        arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.08, 0.006, 0.006
        disc = self.marker(header, 1, Marker.CYLINDER, result.top_center, frame, (0.0, 1.0, 0.0), 0.35)
        disc.scale.x = disc.scale.y = 2 * result.top_radius
        disc.scale.z = 0.002
        # crop box around the chosen object, from the table up to the top face
        x0, x1, y0, y1 = result.object_box
        centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2,
                           result.top_center[2] - result.top_height / 2])
        box = self.marker(header, 2, Marker.CUBE, centre, np.eye(3), (1.0, 1.0, 0.0), 0.12)
        box.scale.x, box.scale.y, box.scale.z = x1 - x0, y1 - y0, max(result.top_height, 0.002)
        text = self.marker(header, 3, Marker.TEXT_VIEW_FACING,
                           result.top_center + 0.03 * result.top_n, frame, (1.0, 1.0, 1.0), 1.0)
        text.scale.z = 0.014
        text.text = (f'top {result.top_height * 1000:.1f} mm, r {result.top_radius * 1000:.0f} mm, '
                     f'tilt {np.degrees(np.arccos(np.clip(result.top_n @ result.table_n, -1, 1))):.1f} deg')
        markers.markers += [arrow, disc, box, text]
        self.pubs['markers'].publish(markers)

    @staticmethod
    def marker(header, marker_id, kind, position, rotation_matrix, rgb, alpha):
        m = Marker()
        m.header = header
        m.ns = 'part'
        m.id = marker_id
        m.type = kind
        m.action = Marker.ADD
        m.pose = make_pose(position, rotation_matrix)
        m.color.r, m.color.g, m.color.b = rgb
        m.color.a = alpha
        return m


def main(args=None):
    rclpy.init(args=args)
    node = ScrewDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
