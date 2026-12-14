#!/usr/bin/env python3
import sys

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node


class TfEchoNode(Node):
    def __init__(self, target_frame, source_frame):
        super().__init__("tf_echo_node")

        # TODO: Create a buffer and listener
        self.tf_buffer = tf2_ros.Buffer()                                   #create buffer
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)  #create listener TransformListener(instance that will store the TF date, node)

        self.target_frame = target_frame
        self.source_frame = source_frame

        # Timer to print transform repeatedly
        self.timer = self.create_timer(0.5, self.print_transform)

    def quaternion_to_rotation_matrix(self, x, y, z, w):
        """Convert quaternion (x, y, z, w) to a 3x3 rotation matrix."""
        norm = np.sqrt(x * x + y * y + z * z + w * w)
        if norm > 0:
            x, y, z, w = x / norm, y / norm, z / norm, w / norm
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )

    def print_transform(self):
        # Attempt to look up the transform from the source frame to the target frame
        try:
            transform: TransformStamped = self.tf_buffer.lookup_transform(
                self.target_frame,
                self.source_frame,
                rclpy.time.Time(),
            )

            #Extract translation (x, y, z)
            trans = transform.transform.translation
            p = np.array([trans.x, trans.y, trans.z])

            # Extract rotation (quaternion) and convert to rotation matrix
            rot = transform.transform.rotation
            R = self.quaternion_to_rotation_matrix(rot.x, rot.y, rot.z, rot.w)

            # Construct the homogeneous transformation matrix
            g_target_source = np.eye(4)
            g_target_source[:3, :3] = R
            g_target_source[:3, 3] = p

            #print results to terminal
            self.get_logger().info(
                f"\nTransform from '{self.source_frame}' to '{self.target_frame}':\n"
                f"Translation (p):\n{p}\n"
                f"Rotation Matrix (R):\n{R}\n"
                f"Homogeneous Matrix (g):\n{g_target_source}\n"
            )

        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ) as e:
            self.get_logger().warn(f"Could not lookup transform: {e}")


def main(args=None):
    rclpy.init(args=args)

    if len(sys.argv) < 3:
        print("Usage: ros2 run <package> tf_listener <target_frame> <source_frame>")
        return

    target_frame = sys.argv[1]
    source_frame = sys.argv[2]

    node = TfEchoNode(target_frame, source_frame)
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
