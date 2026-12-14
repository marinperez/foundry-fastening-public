
"""
Task 7: Live ring-guided screw-head detection.

Uses Task 6's 3D part_pose to project the housing into RGB,
detect four screw heads, refine their centers using circle fitting,
and stabilize the results across live frames.

Publishes:
    /screw_heads/debug/compressed
    /screw_heads/centers_json

Does not command robot motion.
"""

import argparse
import itertools
import json
import math
import time

import cv2
import numpy as np
import rclpy

from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, CameraInfo, CompressedImage
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener, TransformException


def quaternion_to_matrix(q):
    """Convert a ROS quaternion into a rotation matrix."""

    x, y, z, w = q.x, q.y, q.z, q.w
    n = math.sqrt(x*x + y*y + z*z + w*w)

    if n < 1e-9:
        raise ValueError("Invalid quaternion")

    x, y, z, w = x/n, y/n, z/n, w/n

    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
    ], dtype=np.float64)


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def image_to_bgr(msg):
    """Decode ZED RGB images without cv_bridge."""

    enc = msg.encoding.lower()

    channels = {
        "bgra8": 4,
        "rgba8": 4,
        "bgr8": 3,
        "rgb8": 3
    }

    if enc not in channels:
        raise ValueError(f"Unsupported encoding: {msg.encoding}")

    n = channels[enc]

    data = np.frombuffer(
        msg.data, dtype=np.uint8
    ).reshape(msg.height, msg.step)

    image = data[:, :msg.width*n].reshape(
        msg.height, msg.width, n
    )

    if enc == "bgra8":
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    if enc == "rgba8":
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)

    if enc == "rgb8":
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    return image.copy()


def find_candidates(crop):
    """Detect possible screw-head circles within the housing crop."""

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

    proposals = []

    for threshold in (12, 17, 22):
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.1,
            minDist=14,
            param1=100,
            param2=threshold,
            minRadius=7,
            maxRadius=55
        )

        if circles is None:
            continue

        for x, y, radius in circles[0]:
            x, y, radius = float(x), float(y), float(radius)

            rr = max(2, round(radius * 0.65))
            xi, yi = round(x), round(y)

            x0 = max(0, xi-rr)
            x1 = min(crop.shape[1], xi+rr+1)
            y0 = max(0, yi-rr)
            y1 = min(crop.shape[0], yi+rr+1)

            tile = hsv[y0:y1, x0:x1]

            if tile.size == 0:
                continue

            brightness = float(np.mean(
                (tile[:, :, 2] > 130)
                & (tile[:, :, 1] < 150)
            ))

            if brightness < 0.18:
                continue

            proposals.append({
                "x": x,
                "y": y,
                "r": radius,
                "quality": brightness
            })

    proposals.sort(
        key=lambda c: c["quality"], reverse=True
    )

    unique = []

    for candidate in proposals:
        if all(
            math.hypot(
                candidate["x"] - old["x"],
                candidate["y"] - old["y"]
            ) > 12
            for old in unique
        ):
            unique.append(candidate)

    return unique[:55]


def choose_four(candidates, ring_center, ring_outline):
    """Choose a geometrically consistent group around the ring."""

    if len(candidates) < 4:
        return None, None

    center = np.asarray(ring_center, dtype=float)
    outline = np.asarray(ring_outline, dtype=float)

    extent = max(
        float(np.linalg.norm(
            outline - center, axis=1
        ).max()),
        1.0
    )

    ranked = sorted(
        candidates,
        key=lambda c: c["quality"],
        reverse=True
    )[:24]

    best_group = None
    best_score = -float("inf")

    for group in itertools.combinations(ranked, 4):
        points = np.array(
            [[c["x"], c["y"]] for c in group],
            dtype=float
        )

        radii = np.array(
            [c["r"] for c in group],
            dtype=float
        )

        if radii.min() <= 0:
            continue

        if radii.max() / radii.min() > 2.2:
            continue

        angles = np.arctan2(
            points[:, 1] - center[1],
            points[:, 0] - center[0]
        )

        order = np.argsort(angles)
        ordered = points[order]

        sorted_angles = np.sort(angles)

        gaps = np.diff(np.r_[
            sorted_angles,
            sorted_angles[0] + 2*math.pi
        ])

        if gaps.min() < 0.35 or gaps.max() > 2.6:
            continue

        midpoint_error = np.linalg.norm(
            (
                ordered[0] + ordered[2]
                - ordered[1] - ordered[3]
            ) / 2
        ) / extent

        if midpoint_error > 0.30:
            continue

        score = (
            np.mean([c["quality"] for c in group])
            - 0.8 * midpoint_error
            - 0.2 * np.std(gaps)
        )

        if score > best_score:
            best_score = float(score)
            best_group = [dict(c) for c in group]

    return best_group, (
        best_score if best_group is not None else None
    )


def refine_screw_center(image, x, y, radius):
    """Refine the center with a least-squares fit to circle edges.

    Uses only edge pixels near the existing Hough circle and
    rejects poorly distributed or implausibly shifted fits.
    """

    height, width = image.shape[:2]

    margin = max(12, int(radius * 1.6))

    x0 = max(0, int(x - margin))
    x1 = min(width, int(x + margin + 1))
    y0 = max(0, int(y - margin))
    y1 = min(height, int(y + margin + 1))

    crop = image[y0:y1, x0:x1]

    if crop.size == 0:
        return float(x), float(y), False

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, 45, 120)

    yy, xx = np.nonzero(edges)

    xx = xx.astype(np.float64) + x0
    yy = yy.astype(np.float64) + y0

    distances = np.hypot(xx - x, yy - y)

    keep = (
        (distances > radius * 0.75)
        & (distances < radius * 1.25)
    )

    xx = xx[keep]
    yy = yy[keep]

    if len(xx) < 12:
        return float(x), float(y), False

    # Require edge evidence around most of the circle.
    angles = np.mod(
        np.arctan2(yy - y, xx - x),
        2 * math.pi
    )

    bins = np.unique(
        np.floor(angles / (2*math.pi) * 12).astype(int)
    )

    if len(bins) < 7:
        return float(x), float(y), False

    # Algebraic least-squares circle fit.
    # 2*x*cx + 2*y*cy + c = x^2 + y^2
    A = np.column_stack([
        2*xx,
        2*yy,
        np.ones(len(xx))
    ])

    b = xx**2 + yy**2

    try:
        solution, _, rank, _ = np.linalg.lstsq(
            A, b, rcond=None
        )

        if rank < 3:
            return float(x), float(y), False

        new_x = float(solution[0])
        new_y = float(solution[1])

        new_radius = float(np.median(
            np.hypot(xx - new_x, yy - new_y)
        ))

        shift = math.hypot(
            new_x - x, new_y - y
        )

        if not np.isfinite(
            [new_x, new_y, new_radius]
        ).all():
            return float(x), float(y), False

        if shift > radius * 0.30:
            return float(x), float(y), False

        if not (
            radius * 0.75
            <= new_radius
            <= radius * 1.25
        ):
            return float(x), float(y), False

        return new_x, new_y, True

    except np.linalg.LinAlgError:
        return float(x), float(y), False


class RingGuided(Node):

    def __init__(self, args):
        super().__init__("ring_guided_live")

        self.args = args
        self.pose = None
        self.camera_info = None
        self.last_processed = 0.0

        # Previous centers are stored relative to the ring
        # so translation of the camera/part is handled.
        self.previous_offsets = None
        self.previous_time = None

        self.tf_buffer = Buffer()

        self.tf_listener = TransformListener(
            self.tf_buffer,
            self,
            spin_thread=True
        )

        self.create_subscription(
            PoseStamped,
            args.pose_topic,
            self.on_pose,
            10
        )

        self.create_subscription(
            CameraInfo,
            args.info_topic,
            self.on_info,
            qos_profile_sensor_data
        )

        self.create_subscription(
            Image,
            args.image_topic,
            self.on_image,
            qos_profile_sensor_data
        )

        self.image_pub = self.create_publisher(
            CompressedImage,
            "/screw_heads/debug/compressed",
            10
        )

        self.centers_pub = self.create_publisher(
            String,
            "/screw_heads/centers_json",
            10
        )

        self.get_logger().info(
            "Ring-guided screw detector started"
        )

    def on_pose(self, msg):
        self.pose = msg

    def on_info(self, msg):
        self.camera_info = msg

    def project_ring(self, image_msg, image_shape):
        """Project Task 6's ring plane into RGB pixels."""

        if self.pose is None or self.camera_info is None:
            raise ValueError(
                "Waiting for ring pose and camera calibration"
            )

        pose = self.pose
        info = self.camera_info

        camera_frame = image_msg.header.frame_id
        pose_frame = pose.header.frame_id

        if not camera_frame or not pose_frame:
            raise ValueError("Missing coordinate frame")

        if (
            info.width != image_shape[1]
            or info.height != image_shape[0]
        ):
            raise ValueError(
                "RGB image and CameraInfo resolution mismatch"
            )

        if info.header.frame_id != camera_frame:
            raise ValueError(
                "CameraInfo frame does not match RGB frame"
            )

        age = abs(
            stamp_seconds(image_msg.header.stamp)
            - stamp_seconds(pose.header.stamp)
        )

        if age > self.args.max_pose_age:
            raise ValueError(
                f"Ring pose is {age:.2f}s from RGB frame"
            )

        position = pose.pose.position

        center_world = np.array([
            position.x,
            position.y,
            position.z
        ])

        R = quaternion_to_matrix(
            pose.pose.orientation
        )

        angles = np.linspace(
            0, 2*math.pi, 96, endpoint=False
        )

        def ring(radius):
            local = np.column_stack([
                radius * np.cos(angles),
                radius * np.sin(angles),
                np.zeros_like(angles)
            ])

            return local @ R.T + center_world

        outer = ring(
            self.args.ring_radius * self.args.outer_fraction
        )

        inner = ring(
            self.args.ring_radius * self.args.inner_fraction
        )

        center_3d = center_world[None, :]

        if pose_frame != camera_frame:
            tf = self.tf_buffer.lookup_transform(
                camera_frame,
                pose_frame,
                Time.from_msg(image_msg.header.stamp),
                timeout=Duration(seconds=0.25)
            )

            Rt = quaternion_to_matrix(
                tf.transform.rotation
            )

            t = tf.transform.translation

            offset = np.array([t.x, t.y, t.z])

            outer = outer @ Rt.T + offset
            inner = inner @ Rt.T + offset
            center_3d = center_3d @ Rt.T + offset

        P = np.array(
            info.p, dtype=float
        ).reshape(3, 4)

        if P[0, 0] <= 0 or P[1, 1] <= 0:
            raise ValueError("Invalid RGB intrinsics")

        if (
            abs(P[0, 3]) > 1e-4
            or abs(P[1, 3]) > 1e-4
        ):
            raise ValueError(
                "Unexpected stereo translation in RGB projection"
            )

        def project(points):
            z = points[:, 2]

            if np.any(z <= 0):
                raise ValueError(
                    "Ring projects behind RGB camera"
                )

            u = P[0, 0] * points[:, 0] / z + P[0, 2]
            v = P[1, 1] * points[:, 1] / z + P[1, 2]

            return np.rint(
                np.column_stack([u, v])
            ).astype(np.int32)

        outer_px = project(outer)
        inner_px = project(inner)
        center_px = project(center_3d)[0]

        mask = np.zeros(
            image_shape[:2], dtype=np.uint8
        )

        cv2.fillPoly(mask, [outer_px], 255)
        cv2.fillPoly(mask, [inner_px], 0)

        return mask, outer_px, inner_px, center_px

    def smooth_centers(self, group, center, stamp):
        """Reduce jitter without freezing screw locations."""

        current_time = stamp_seconds(stamp)

        current = np.array([
            [s["x"], s["y"]] for s in group
        ], dtype=float)

        offsets = current - np.asarray(center, dtype=float)

        # Only smooth recent, nearby matches.
        can_smooth = (
            self.previous_offsets is not None
            and self.previous_time is not None
            and 0 <= current_time - self.previous_time <= 2.0
        )

        if can_smooth:
            previous = self.previous_offsets.copy()
            used = set()

            for i in range(4):
                options = [
                    j for j in range(4)
                    if j not in used
                ]

                if not options:
                    break

                j = min(
                    options,
                    key=lambda j: np.linalg.norm(
                        offsets[i] - previous[j]
                    )
                )

                distance = float(np.linalg.norm(
                    offsets[i] - previous[j]
                ))

                used.add(j)

                if distance < self.args.match_radius:
                    offsets[i] = (
                        self.args.smoothing_alpha * offsets[i]
                        + (1 - self.args.smoothing_alpha)
                        * previous[j]
                    )

        self.previous_offsets = offsets.copy()
        self.previous_time = current_time

        smoothed = offsets + np.asarray(center, dtype=float)

        for screw, point in zip(group, smoothed):
            screw["x"] = float(point[0])
            screw["y"] = float(point[1])

        return group

    def publish(self, image, header, detections, status, score=None):
        """Publish annotated RGB and screw center coordinates."""

        ok, jpeg = cv2.imencode(
            ".jpg",
            image,
            [cv2.IMWRITE_JPEG_QUALITY, 75]
        )

        if ok:
            msg = CompressedImage()
            msg.header = header
            msg.format = "jpeg"
            msg.data = jpeg.tobytes()

            self.image_pub.publish(msg)

        output = {
            "stamp": {
                "sec": header.stamp.sec,
                "nanosec": header.stamp.nanosec
            },
            "frame_id": header.frame_id,
            "status": status,
            "valid": len(detections) == 4,
            "ids_stable": False,
            "geometry_score": score,
            "detections": detections
        }

        msg = String()
        msg.data = json.dumps(output)

        self.centers_pub.publish(msg)

    def on_image(self, msg):
        """Main live frame processing."""

        now = time.monotonic()

        if now - self.last_processed < 1.0 / self.args.fps:
            return

        self.last_processed = now

        try:
            image = image_to_bgr(msg)
            annotated = image.copy()

            mask, outer, inner, center = self.project_ring(
                msg, image.shape
            )

            # Blue: ring location from teammate's depth pipeline.
            cv2.polylines(
                annotated, [outer], True,
                (255, 160, 0), 3
            )

            cv2.polylines(
                annotated, [inner], True,
                (255, 160, 0), 2
            )

            ys, xs = np.where(mask > 0)

            if len(xs) < 50:
                raise ValueError(
                    "Projected housing outside image"
                )

            pad = 35

            x0 = max(0, int(xs.min()) - pad)
            x1 = min(image.shape[1], int(xs.max()) + pad + 1)

            y0 = max(0, int(ys.min()) - pad)
            y1 = min(image.shape[0], int(ys.max()) + pad + 1)

            crop = image[y0:y1, x0:x1]

            candidates = find_candidates(crop)

            valid_candidates = []

            for candidate in candidates:
                c = dict(candidate)

                c["x"] += x0
                c["y"] += y0

                px = round(c["x"])
                py = round(c["y"])

                if not (
                    0 <= px < mask.shape[1]
                    and 0 <= py < mask.shape[0]
                ):
                    continue

                if mask[py, px] == 0:
                    continue

                valid_candidates.append(c)

                # Yellow: all possible screw heads.
                cv2.circle(
                    annotated,
                    (px, py),
                    round(c["r"]),
                    (0, 255, 255),
                    1
                )

            group, score = choose_four(
                valid_candidates, center, outer
            )

            detections = []

            if group is not None:
                # Refine each screw's center from its edges.
                for screw in group:
                    rx, ry, refined = refine_screw_center(
                        image,
                        screw["x"],
                        screw["y"],
                        screw["r"]
                    )

                    screw["x"] = rx
                    screw["y"] = ry
                    screw["refined"] = refined

                # Reduce frame-to-frame movement.
                group = self.smooth_centers(
                    group,
                    center,
                    msg.header.stamp
                )

                # Provisional IDs only.
                group.sort(
                    key=lambda c: (c["y"], c["x"])
                )

                for i, screw in enumerate(group, 1):
                    x = screw["x"]
                    y = screw["y"]

                    point = (round(x), round(y))

                    cv2.circle(
                        annotated,
                        point,
                        round(screw["r"]),
                        (0, 255, 0),
                        2
                    )

                    cv2.circle(
                        annotated,
                        point,
                        4,
                        (0, 0, 255),
                        -1
                    )

                    cv2.putText(
                        annotated,
                        f"S{i}",
                        (point[0] + 8, point[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                    detections.append({
                        "id": f"S{i}",
                        "u": round(float(x), 3),
                        "v": round(float(y), 3),
                        "radius_px": round(
                            float(screw["r"]), 2
                        ),
                        "edge_refined": bool(
                            screw["refined"]
                        )
                    })

                status = "FOUR CANDIDATES - VERIFY"

            else:
                self.previous_offsets = None
                self.previous_time = None

                status = (
                    f"NO VALID GROUP "
                    f"({len(valid_candidates)} candidates)"
                )

            cv2.putText(
                annotated,
                status,
                (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 255),
                2
            )

            self.publish(
                annotated,
                msg.header,
                detections,
                status,
                score
            )

        except (ValueError, TransformException) as exc:
            self.previous_offsets = None
            self.previous_time = None

            self.get_logger().warn(
                str(exc),
                throttle_duration_sec=3.0
            )

            try:
                image = image_to_bgr(msg)

                cv2.putText(
                    image,
                    "NO VALID RING PROJECTION",
                    (25, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 0, 255),
                    2
                )

                self.publish(
                    image,
                    msg.header,
                    [],
                    str(exc)
                )
            except Exception:
                pass

        except Exception as exc:
            self.previous_offsets = None
            self.previous_time = None

            self.get_logger().error(
                f"Detection error: {exc}",
                throttle_duration_sec=3.0
            )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pose-topic",
        default="/screw_perception/part_pose"
    )

    parser.add_argument(
        "--image-topic",
        default="/camera_1/zed_node/rgb/color/rect/image"
    )

    parser.add_argument(
        "--info-topic",
        default="/camera_1/zed_node/rgb/color/rect/camera_info"
    )

    parser.add_argument(
        "--ring-radius",
        type=float,
        default=0.046
    )

    parser.add_argument(
        "--inner-fraction",
        type=float,
        default=0.43
    )

    parser.add_argument(
        "--outer-fraction",
        type=float,
        default=0.88
    )

    parser.add_argument(
        "--max-pose-age",
        type=float,
        default=1.5
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=1.0
    )

    # How much of each new detection to use.
    # 1.0 = no smoothing; 0.35 = moderate smoothing.
    parser.add_argument(
        "--smoothing-alpha",
        type=float,
        default=0.35
    )

    parser.add_argument(
        "--match-radius",
        type=float,
        default=8.0
    )

    args = parser.parse_args()

    if not (
        0 < args.inner_fraction
        < args.outer_fraction <= 1
    ):
        parser.error("Invalid ring fractions")

    if not 0 < args.smoothing_alpha <= 1:
        parser.error("Smoothing alpha must be in (0, 1]")

    if args.fps <= 0:
        parser.error("FPS must be positive")

    rclpy.init()
    node = None

    try:
        node = RingGuided(args)
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
