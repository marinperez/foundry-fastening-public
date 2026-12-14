
#!/usr/bin/env python3
"""Live 3D screw localization using local depth point clouds.

Read-only. Does not move the robot.
Publishes measured coordinates and quality diagnostics.
"""

import json
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener, TransformException


CENTERS_TOPIC = "/screw_heads/centers_json"
DEPTH_TOPIC = "/camera_1/zed_node/depth/depth_registered"
DEPTH_INFO = "/camera_1/zed_node/depth/camera_info"
RGB_INFO = "/camera_1/zed_node/rgb/color/rect/camera_info"

RESULT_TOPIC = "/screw_heads/pointcloud_json"
POSE_TOPIC = "/screw_heads/pointcloud_poses"

WORLD_FRAME = "world"

# Localization quality settings, not accuracy guarantees.
PATCH_RADIUS_PX = 5
MIN_VALID_POINTS = 25
MIN_VALID_FRACTION = 0.65
MAX_DEPTH_MAD_M = 0.002
MAX_TIME_DIFFERENCE_S = 0.08
MAX_FRAME_SPREAD_M = 0.002
FRAMES_TO_VALIDATE = 5


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def rotation_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w

    norm = np.linalg.norm([x, y, z, w])
    if norm < 1e-9:
        raise ValueError("Invalid TF quaternion")

    x, y, z, w = np.array([x, y, z, w]) / norm

    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + z*z)]
    ])


def read_depth(msg):
    if msg.encoding != "32FC1":
        raise ValueError(f"Expected 32FC1, got {msg.encoding}")

    dtype = ">f4" if msg.is_bigendian else "<f4"
    stride = msg.step // 4

    if msg.step % 4 or stride < msg.width:
        raise ValueError("Invalid depth image stride")

    data = np.frombuffer(msg.data, dtype=dtype)

    if data.size != msg.height * stride:
        raise ValueError("Invalid depth image size")

    return data.reshape(msg.height, stride)[:, :msg.width]


def get_centers(data):
    """Accept common center formats without changing the RGB detector."""

    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = None

        for key in ("detections", "centers", "screws", "candidates"):
            if isinstance(data.get(key), list):
                items = data[key]
                break

        if items is None:
            raise ValueError(
                "Could not find screw centers. JSON keys: "
                + str(list(data.keys()))
            )
    else:
        raise ValueError("Unexpected screw JSON format")

    if len(items) != 4:
        raise ValueError(f"Expected 4 screws, received {len(items)}")

    centers = []

    for item in items:
        if isinstance(item, dict):
            if "u" in item and "v" in item:
                u, v = item["u"], item["v"]
            elif "x" in item and "y" in item:
                u, v = item["x"], item["y"]
            elif "center" in item:
                c = item["center"]
                if isinstance(c, dict):
                    u = c.get("u", c.get("x"))
                    v = c.get("v", c.get("y"))
                else:
                    u, v = c[:2]
            elif "center_px" in item:
                u, v = item["center_px"][:2]
            else:
                raise ValueError(
                    f"Unknown screw fields: {list(item.keys())}"
                )
        else:
            u, v = item[:2]

        u, v = float(u), float(v)

        if not np.isfinite([u, v]).all():
            raise ValueError("Non-finite screw center")

        centers.append((u, v))

    return centers


def measure_patch(depth, K, u, v):
    """Estimate a screw's local 3D point from a small depth patch."""

    height, width = depth.shape
    radius = PATCH_RADIUS_PX

    cx, cy = int(round(u)), int(round(v))

    x0 = max(0, cx - radius)
    x1 = min(width, cx + radius + 1)
    y0 = max(0, cy - radius)
    y1 = min(height, cy + radius + 1)

    yy, xx = np.mgrid[y0:y1, x0:x1]

    disk = (xx - u)**2 + (yy - v)**2 <= radius**2

    values = depth[y0:y1, x0:x1]

    valid = (
        disk
        & np.isfinite(values)
        & (values > 0.05)
        & (values < 3.0)
    )

    total = int(disk.sum())
    count = int(valid.sum())

    if count < MIN_VALID_POINTS:
        raise ValueError(f"Only {count} valid depth points")

    fraction = count / max(total, 1)

    if fraction < MIN_VALID_FRACTION:
        raise ValueError(
            f"Only {fraction:.0%} of depth patch is valid"
        )

    zs = values[valid].astype(float)

    median_z = float(np.median(zs))
    mad = float(np.median(np.abs(zs - median_z)))

    if mad > MAX_DEPTH_MAD_M:
        raise ValueError(
            f"Depth MAD {mad * 1000:.2f} mm"
        )

    # Remove points far from the local median.
    tolerance = max(0.001, 3 * 1.4826 * mad)
    keep = np.abs(zs - median_z) <= tolerance

    zs = zs[keep]
    us = xx[valid][keep].astype(float)
    vs = yy[valid][keep].astype(float)

    if len(zs) < MIN_VALID_POINTS:
        raise ValueError("Not enough points after filtering")

    fx, fy = K[0, 0], K[1, 1]
    cx0, cy0 = K[0, 2], K[1, 2]

    # Back-project the filtered points into camera coordinates.
    xs = (us - cx0) * zs / fx
    ys = (vs - cy0) * zs / fy

    cloud = np.column_stack((xs, ys, zs))

    # The robust patch depth is placed on the detected center ray.
    # This avoids bias from unevenly distributed valid pixels.
    z = float(np.median(cloud[:, 2]))

    point = np.array([
        (u - cx0) * z / fx,
        (v - cy0) * z / fy,
        z
    ])

    return point, {
        "valid_points": int(len(cloud)),
        "valid_fraction": round(fraction, 3),
        "depth_mad_mm": round(mad * 1000, 3)
    }


class ScrewPointCloud(Node):

    def __init__(self):
        super().__init__("screw_3d_pointcloud")

        self.depth_info = None
        self.rgb_info = None

        self.depth_frames = deque(maxlen=15)
        self.pending = None
        self.history = deque(maxlen=FRAMES_TO_VALIDATE)
        self.previous_stamp = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(
            self.tf_buffer, self
        )

        self.create_subscription(
            CameraInfo, DEPTH_INFO,
            self.depth_info_callback,
            qos_profile_sensor_data
        )

        self.create_subscription(
            CameraInfo, RGB_INFO,
            self.rgb_info_callback,
            qos_profile_sensor_data
        )

        self.create_subscription(
            Image, DEPTH_TOPIC,
            self.depth_callback,
            qos_profile_sensor_data
        )

        self.create_subscription(
            String, CENTERS_TOPIC,
            self.centers_callback,
            10
        )

        self.result_pub = self.create_publisher(
            String, RESULT_TOPIC, 10
        )

        self.pose_pub = self.create_publisher(
            PoseArray, POSE_TOPIC, 10
        )

        self.get_logger().info(
            "Point-cloud screw localization started. Robot motion OFF."
        )

    def depth_info_callback(self, msg):
        self.depth_info = msg

    def rgb_info_callback(self, msg):
        self.rgb_info = msg

    def depth_callback(self, msg):
        self.depth_frames.append(msg)
        self.try_process()

    def centers_callback(self, msg):
        try:
            data = json.loads(msg.data)
            centers = get_centers(data)

            stamp = data.get("stamp")

            if not isinstance(stamp, dict):
                raise ValueError("Missing timestamp in screw JSON")

            stamp_s = (
                float(stamp["sec"])
                + float(stamp["nanosec"]) * 1e-9
            )

            self.pending = (
                stamp_s,
                data.get("frame_id", ""),
                centers
            )

            self.try_process()

        except (ValueError, KeyError, TypeError) as error:
            self.get_logger().warn(
                f"RGB detection rejected: {error}",
                throttle_duration_sec=2.0
            )
            self.history.clear()

    def try_process(self):
        if (
            self.pending is None
            or self.depth_info is None
            or self.rgb_info is None
            or not self.depth_frames
        ):
            return

        stamp_s, frame, centers = self.pending

        closest = min(
            self.depth_frames,
            key=lambda msg: abs(
                stamp_seconds(msg.header.stamp) - stamp_s
            )
        )

        difference = abs(
            stamp_seconds(closest.header.stamp) - stamp_s
        )

        if difference > MAX_TIME_DIFFERENCE_S:
            newest = stamp_seconds(
                self.depth_frames[-1].header.stamp
            )

            if newest - stamp_s > MAX_TIME_DIFFERENCE_S:
                self.pending = None
                self.history.clear()

            return

        self.pending = None

        try:
            self.process(closest, frame, centers)

        except (ValueError, TransformException) as error:
            self.history.clear()
            self.get_logger().warn(
                f"3D measurement rejected: {error}",
                throttle_duration_sec=2.0
            )

    def process(self, depth_msg, frame, centers):
        depth_info = self.depth_info
        rgb_info = self.rgb_info

        if not frame:
            raise ValueError("RGB detector did not provide frame_id")

        if (
            frame != rgb_info.header.frame_id
            or frame != depth_msg.header.frame_id
            or frame != depth_info.header.frame_id
        ):
            raise ValueError(
                "Camera frames differ; registered alignment not verified"
            )

        if (
            depth_msg.width != depth_info.width
            or depth_msg.height != depth_info.height
        ):
            raise ValueError("Depth calibration size mismatch")

        depth = read_depth(depth_msg)

        K = np.array(
            depth_info.k, dtype=float
        ).reshape(3, 3)

        K_rgb = np.array(
            rgb_info.k, dtype=float
        ).reshape(3, 3)

        if (
            K[0, 0] <= 0 or K[1, 1] <= 0
            or K_rgb[0, 0] <= 0 or K_rgb[1, 1] <= 0
        ):
            raise ValueError("Invalid camera intrinsics")

        tf = self.tf_buffer.lookup_transform(
            WORLD_FRAME,
            depth_msg.header.frame_id,
            Time.from_msg(depth_msg.header.stamp),
            timeout=Duration(seconds=0.2)
        )

        R = rotation_matrix(tf.transform.rotation)
        translation = tf.transform.translation

        t = np.array([
            translation.x, translation.y, translation.z
        ])

        world_points = []
        diagnostics = []

        for i, (u_rgb, v_rgb) in enumerate(centers, 1):

            # Map rectified RGB coordinates into registered-depth pixels.
            nx = (u_rgb - K_rgb[0, 2]) / K_rgb[0, 0]
            ny = (v_rgb - K_rgb[1, 2]) / K_rgb[1, 1]

            u = K[0, 0] * nx + K[0, 2]
            v = K[1, 1] * ny + K[1, 2]

            if not (0 <= u < depth_msg.width and
                    0 <= v < depth_msg.height):
                raise ValueError(f"S{i} outside depth image")

            camera_point, quality = measure_patch(
                depth, K, u, v
            )

            world_point = R @ camera_point + t

            world_points.append(world_point)
            diagnostics.append(quality)

        points = np.array(world_points)

        timestamp = stamp_seconds(depth_msg.header.stamp)

        if (
            self.previous_stamp is not None
            and timestamp - self.previous_stamp > 2
        ):
            self.history.clear()

        self.previous_stamp = timestamp

        if self.history:
            previous = self.history[-1]

            # Provisional IDs must remain in the same order.
            # A changed ordering is treated as unstable.
            displacements = np.linalg.norm(
                points - previous, axis=1
            )

            if np.max(displacements) > MAX_FRAME_SPREAD_M:
                self.history.clear()

        self.history.append(points)

        stack = np.array(self.history)
        average = stack.mean(axis=0)

        spread = np.linalg.norm(
            stack - average[None, :, :],
            axis=2
        ).max(axis=0)

        validated = (
            len(self.history) == FRAMES_TO_VALIDATE
            and float(np.max(spread)) <= MAX_FRAME_SPREAD_M
        )

        result = {
            "frame_id": WORLD_FRAME,
            "status": (
                "REPEATABLE_NOT_CALIBRATED"
                if validated
                else "MEASURING"
            ),
            "frames": len(self.history),
            "validated_repeatability": validated,
            "note": (
                "Measured local depth surfaces. "
                "Physical screw-center accuracy not verified."
            ),
            "screws": []
        }

        for i in range(4):
            p = average[i]

            result["screws"].append({
                "id": i + 1,
                "x_m": round(float(p[0]), 6),
                "y_m": round(float(p[1]), 6),
                "z_m": round(float(p[2]), 6),
                "spread_mm": round(
                    float(spread[i]) * 1000, 2
                ),
                **diagnostics[i]
            })

        message = String()
        message.data = json.dumps(result)
        self.result_pub.publish(message)

        # PoseArray is only published after repeatability checks pass.
        # It is still NOT a certified robot-motion target.
        if validated:
            poses = PoseArray()
            poses.header.frame_id = WORLD_FRAME
            poses.header.stamp = depth_msg.header.stamp

            for point in average:
                pose = Pose()
                pose.position.x = float(point[0])
                pose.position.y = float(point[1])
                pose.position.z = float(point[2])
                pose.orientation.w = 1.0
                poses.poses.append(pose)

            self.pose_pub.publish(poses)

        summary = " | ".join(
            f"S{i+1}: {average[i, 0]:.4f}, "
            f"{average[i, 1]:.4f}, "
            f"{average[i, 2]:.4f}"
            for i in range(4)
        )

        self.get_logger().info(
            f"{len(self.history)}/5 "
            f"{'REPEATABLE' if validated else 'MEASURING'} "
            f"| {summary}",
            throttle_duration_sec=1.0
        )


def main():
    rclpy.init()
    node = ScrewPointCloud()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
