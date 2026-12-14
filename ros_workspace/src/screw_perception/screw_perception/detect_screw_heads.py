
import argparse
import math

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage


# Temporary screw locations relative to the ring center.
# Measured approximately from our 1920x1200 test image.
# These will eventually come from the team's ring geometry.
REFERENCE_OFFSETS = [
    (-90, -195),   # upper-left
    (155, -85),    # upper-right
    (-180, 90),    # lower-left
    (105, 185),    # lower-right
]


def detect_screws(image, cx=0.575, cy=0.50, rotation_deg=0.0):
    """Find screw-head boundaries near predicted bolt positions."""

    height, width = image.shape[:2]
    sx = width / 1920.0
    sy = height / 1200.0
    scale = min(sx, sy)

    ring_center = (cx * width, cy * height)

    # Grayscale lets us use edges instead of just brightness.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Improve contrast on the darker screw heads.
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    enhanced = clahe.apply(gray)
    enhanced = cv2.GaussianBlur(enhanced, (5, 5), 0)

    # Show the edges that OpenCV is using.
    edges = cv2.Canny(enhanced, 60, 130)

    debug = image.copy()
    detections = []

    # Rotate the expected bolt positions with the ring if needed.
    angle = math.radians(rotation_deg)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)

    for screw_id, (dx, dy) in enumerate(REFERENCE_OFFSETS, 1):
        rotated_x = dx * cos_a - dy * sin_a
        rotated_y = dx * sin_a + dy * cos_a

        expected_x = ring_center[0] + rotated_x * sx
        expected_y = ring_center[1] + rotated_y * sy

        # Restrict the search to one predicted screw location.
        half = max(25, round(65 * scale))

        x1 = max(0, round(expected_x) - half)
        y1 = max(0, round(expected_y) - half)
        x2 = min(width, round(expected_x) + half)
        y2 = min(height, round(expected_y) + half)

        roi = enhanced[y1:y2, x1:x2]
        roi_edges = edges[y1:y2, x1:x2]

        if roi.size == 0:
            continue

        # Blue box: where OpenCV searched for this screw.
        cv2.rectangle(
            debug, (x1, y1), (x2, y2),
            (255, 180, 0), 2
        )

        # Generate possible screw-head circles from image edges.
        circles = cv2.HoughCircles(
            roi,
            cv2.HOUGH_GRADIENT,
            dp=1.0,
            minDist=max(15, round(25 * scale)),
            param1=110,
            param2=18,
            minRadius=max(5, round(15 * scale)),
            maxRadius=max(10, round(45 * scale))
        )

        if circles is None:
            cv2.putText(
                debug, f"S{screw_id}: NOT FOUND",
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 255), 2
            )
            continue

        best = None
        best_score = -float("inf")

        for local_x, local_y, radius in circles[0]:
            u = float(x1 + local_x)
            v = float(y1 + local_y)
            radius = float(radius)

            distance = math.hypot(
                u - expected_x,
                v - expected_y
            )

            # Reject candidates far from the predicted screw.
            if distance > 40 * scale:
                continue

            # Check how much of the circular boundary has edges.
            # A screw top should have more boundary support than
            # a small isolated reflection.
            support = 0
            samples = 72

            for theta in np.linspace(
                0, 2 * math.pi, samples, endpoint=False
            ):
                px = round(local_x + radius * math.cos(theta))
                py = round(local_y + radius * math.sin(theta))

                # Allow a small margin around the proposed circle.
                xa = max(0, px - 2)
                xb = min(roi_edges.shape[1], px + 3)
                ya = max(0, py - 2)
                yb = min(roi_edges.shape[0], py + 3)

                if xa < xb and ya < yb:
                    if np.any(roi_edges[ya:yb, xa:xb] > 0):
                        support += 1

            edge_support = support / samples

            # Prefer a supported boundary close to the prediction
            # and near the expected screw-head size.
            expected_radius = 28 * scale
            radius_error = abs(radius - expected_radius)

            score = (
                100 * edge_support
                - 0.6 * distance / scale
                - 0.5 * radius_error / scale
            )

            if score > best_score:
                best_score = score
                best = (u, v, radius, edge_support)

        if best is None:
            continue

        u, v, radius, edge_support = best

        # Reject weak boundary evidence.
        if edge_support < 0.20:
            continue

        detections.append((screw_id, u, v, radius, edge_support))

        point = (round(u), round(v))

        # Green circle: estimated screw-top boundary.
        cv2.circle(
            debug, point, round(radius),
            (0, 255, 0), 2
        )

        # Red dot: estimated center.
        cv2.circle(debug, point, 4, (0, 0, 255), -1)

        cv2.putText(
            debug,
            f"S{screw_id} ({point[0]}, {point[1]})",
            (point[0] + 12, point[1] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 255, 0), 2
        )

    # Keep the original four-value format used by the script.
    screws = [
        (u, v, radius, support)
        for _, u, v, radius, support in detections
    ]

    return screws, debug, edges


class ScrewDetector(Node):
    """ROS 2 node that processes live compressed ZED images."""

    def __init__(self):
        super().__init__("opencv_screw_detector")

        self.publisher = self.create_publisher(
            CompressedImage,
            "/screw_detection/debug/compressed",
            10
        )

        self.subscription = self.create_subscription(
            CompressedImage,
            "/camera_1/zed_node/rgb/color/rect/image/compressed",
            self.on_image,
            qos_profile_sensor_data
        )

        self.get_logger().info(
            "Waiting for ZED camera images..."
        )

    def on_image(self, msg):
        image = cv2.imdecode(
            np.frombuffer(bytes(msg.data), dtype=np.uint8),
            cv2.IMREAD_COLOR
        )

        if image is None:
            self.get_logger().warn("Could not decode camera image")
            return

        screws, debug, _ = detect_screws(image)

        ok, encoded = cv2.imencode(".jpg", debug)

        if ok:
            output = CompressedImage()
            output.header = msg.header
            output.format = "jpeg"
            output.data = encoded.tobytes()
            self.publisher.publish(output)

        if len(screws) != 4:
            self.get_logger().warn(
                f"Detected {len(screws)}/4 candidates",
                throttle_duration_sec=3.0
            )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--image", default=None)
    parser.add_argument("--cx", type=float, default=0.575)
    parser.add_argument("--cy", type=float, default=0.50)
    parser.add_argument("--rotation-deg", type=float, default=0.0)

    args, ros_args = parser.parse_known_args()

    if args.image:
        image = cv2.imread(args.image)

        if image is None:
            raise FileNotFoundError(args.image)

        screws, debug, edges = detect_screws(
            image,
            cx=args.cx,
            cy=args.cy,
            rotation_deg=args.rotation_deg
        )

        cv2.imwrite(
            "/home/foundry/screw_images/detection_result.png",
            debug
        )

        cv2.imwrite(
            "/home/foundry/screw_images/detection_mask.png",
            edges
        )

        print(f"Detected {len(screws)}/4 candidate screw heads:")

        for i, (u, v, radius, support) in enumerate(screws, 1):
            print(
                f"Candidate {i}: "
                f"center=({u:.1f}, {v:.1f}), "
                f"radius={radius:.1f}, "
                f"edge support={support:.2f}"
            )

        print("Saved detection_result.png and detection_mask.png")
        return

    rclpy.init(args=ros_args)
    node = ScrewDetector()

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
