
"""Capture one RGB image from the ZED camera."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class ScrewImageCapture(Node):
    def __init__(self, output_path):
        super().__init__("screw_image_capture")

        self.output_path = Path(output_path).expanduser()
        self.saved = False

        self.subscription = self.create_subscription(
            Image,
            "/camera_1/zed_node/rgb/color/rect/image",
            self.capture_image,
            qos_profile_sensor_data
        )

        print("Waiting for ZED camera image...", flush=True)

    def capture_image(self, msg):
        if self.saved:
            return

        encoding = msg.encoding.lower()

        channels = {
            "bgra8": 4,
            "rgba8": 4,
            "bgr8": 3,
            "rgb8": 3
        }.get(encoding)

        if channels is None:
            self.get_logger().error(
                f"Unsupported image encoding: {msg.encoding}"
            )
            return

        # Convert ROS image bytes into a NumPy array.
        raw = np.frombuffer(msg.data, dtype=np.uint8)

        image = raw.reshape(msg.height, msg.step)
        image = image[:, :msg.width * channels]
        image = image.reshape(msg.height, msg.width, channels)

        # Convert camera image into OpenCV BGR format.
        if encoding == "bgra8":
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        elif encoding == "rgba8":
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        elif encoding == "rgb8":
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        self.output_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        if cv2.imwrite(str(self.output_path), image):
            self.saved = True
            print(f"Image saved: {self.output_path}", flush=True)
        else:
            self.get_logger().error("Failed to save image")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        required=True,
        help="Where to save the captured image"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Maximum seconds to wait for a camera frame"
    )

    args = parser.parse_args()

    rclpy.init()
    node = ScrewImageCapture(args.output)

    start = node.get_clock().now().nanoseconds
    timeout_ns = int(args.timeout * 1e9)

    try:
        while rclpy.ok() and not node.saved:
            rclpy.spin_once(node, timeout_sec=0.5)

            elapsed = node.get_clock().now().nanoseconds - start
            if elapsed >= timeout_ns:
                print("No image received. Check camera launch.")
                break

    except KeyboardInterrupt:
        print("Capture cancelled.")

    finally:
        success = node.saved
        node.destroy_node()
        rclpy.shutdown()

    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
