
#!/usr/bin/env python3
"""Live ring-guided screw detector with four-screw geometry locking.

Run after cameras, world TF and /screw_perception/part_pose are publishing.
Publishes /screw_heads/debug/compressed and /screw_heads/centers_json.
No robot-control commands are sent.
"""

import argparse
import itertools
import json
import math
import time
from dataclasses import dataclass

import cv2
import numpy as np
import rclpy

from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener


RGB_TOPIC = '/camera_1/zed_node/rgb/color/rect/image'
INFO_TOPIC = '/camera_1/zed_node/rgb/color/rect/camera_info'
POSE_TOPIC = '/screw_perception/part_pose'
DEBUG_TOPIC = '/screw_heads/debug/compressed'
JSON_TOPIC = '/screw_heads/centers_json'


def rotate(q, points):
    """Rotate (...,3) vectors using quaternion x,y,z,w."""
    q = np.asarray(q, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)

    xyz = q[:3]
    p = np.asarray(points, dtype=np.float64)

    return p + 2 * (
        q[3] * np.cross(xyz, p)
        + np.cross(xyz, np.cross(xyz, p))
    )


def gray_image(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    gray = clahe.apply(gray)

    return cv2.GaussianBlur(gray, (5, 5), 0)


def circle_refine(gray, x, y, radius):
    """Fit a circle to nearby edges, with Hough fallback."""
    h, w = gray.shape
    pad = int(max(7, radius + 5))

    x0 = max(0, int(x) - pad)
    x1 = min(w, int(x) + pad + 1)
    y0 = max(0, int(y) - pad)
    y1 = min(h, int(y) + pad + 1)

    cut = gray[y0:y1, x0:x1]

    if min(cut.shape) < 5:
        return float(x), float(y), float(radius)

    edges = cv2.Canny(cut, 55, 130)
    yy, xx = np.nonzero(edges)

    xx = xx.astype(float) + x0
    yy = yy.astype(float) + y0

    distance = np.hypot(xx - x, yy - y)

    good = np.abs(distance - radius) <= max(
        1.7, 0.25 * radius
    )

    xx = xx[good]
    yy = yy[good]

    if len(xx) < 9:
        return float(x), float(y), float(radius)

    try:
        a = np.column_stack((
            2 * xx,
            2 * yy,
            np.ones(len(xx))
        ))

        b = xx * xx + yy * yy

        result, _, rank, _ = np.linalg.lstsq(
            a, b, rcond=None
        )

        if rank != 3:
            raise ValueError('Ill-conditioned circle')

        cx, cy = result[:2]

        rr = math.sqrt(
            max(0, result[2] + cx * cx + cy * cy)
        )

        residual = np.median(
            np.abs(np.hypot(xx - cx, yy - cy) - rr)
        )

        valid = (
            np.isfinite([cx, cy, rr]).all()
            and math.hypot(cx - x, cy - y) <= 3.0
            and 0.65 * radius <= rr <= 1.35 * radius
            and residual <= 2.5
        )

        if valid:
            return float(cx), float(cy), float(rr)

    except (ValueError, np.linalg.LinAlgError):
        pass

    return float(x), float(y), float(radius)


@dataclass
class Candidate:
    x: float
    y: float
    r: float
    score: float = 0.0

    @property
    def xy(self):
        return np.array([self.x, self.y], dtype=float)


def candidates_in_crop(
    bgr,
    rect,
    r_min,
    r_max,
    min_dist=9
):
    """Detect circles inside an ROI and return image coordinates."""
    h, w = bgr.shape[:2]

    x0, y0, x1, y1 = [
        int(round(z)) for z in rect
    ]

    x0 = max(0, x0)
    x1 = min(w, x1)
    y0 = max(0, y0)
    y1 = min(h, y1)

    if x1 - x0 < 10 or y1 - y0 < 10:
        return []

    crop = bgr[y0:y1, x0:x1]
    gray = gray_image(crop)

    r_min = max(3, int(r_min))
    r_max = max(r_min + 2, int(r_max))

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.1,
        minDist=max(5, int(min_dist)),
        param1=110,
        param2=12,
        minRadius=r_min,
        maxRadius=r_max
    )

    if circles is None:
        return []

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    result = []

    for xx, yy, rr in circles[0]:
        cx, cy, rad = circle_refine(
            gray,
            float(xx),
            float(yy),
            float(rr)
        )

        ix = int(round(cx))
        iy = int(round(cy))

        if not (
            0 <= ix < gray.shape[1]
            and 0 <= iy < gray.shape[0]
        ):
            continue

        # Metal is often bright and low saturation.
        # This is only a preference, not a hard filter.
        v = float(hsv[iy, ix, 2]) / 255.0
        sat = float(hsv[iy, ix, 1]) / 255.0

        quality = 0.3 * v + 0.15 * (1.0 - sat)

        result.append(
            Candidate(
                cx + x0,
                cy + y0,
                rad,
                quality
            )
        )

    result.sort(key=lambda c: -c.score)

    deduped = []

    for c in result:
        is_new = all(
            np.linalg.norm(c.xy - a.xy)
            > max(4, min(c.r, a.r) * 0.7)
            for a in deduped
        )

        if is_new:
            deduped.append(c)

    return deduped


def order_clockwise(points):
    center = np.mean(points, axis=0)

    angles = np.arctan2(
        points[:, 1] - center[1],
        points[:, 0] - center[0]
    )

    return points[np.argsort(angles)]


def select_four(
    candidates,
    ring_center,
    ring_radius,
    expected_fraction
):
    """Select four separated screws with matching ring geometry."""
    if len(candidates) < 4:
        return None

    rc = np.asarray(ring_center, dtype=float)
    target = ring_radius * expected_fraction

    usable = []

    for c in candidates:
        d = np.linalg.norm(c.xy - rc)

        if abs(d - target) <= max(
            7, 0.27 * ring_radius
        ):
            usable.append((
                abs(d - target),
                c
            ))

    usable.sort(
        key=lambda t: t[0] - 2 * t[1].score
    )

    usable = [
        c for _, c in usable[:18]
    ]

    if len(usable) < 4:
        return None

    best = None
    best_loss = float('inf')

    for group in itertools.combinations(usable, 4):
        pts = order_clockwise(
            np.array([c.xy for c in group])
        )

        angles = np.sort(
            np.arctan2(
                pts[:, 1] - rc[1],
                pts[:, 0] - rc[0]
            )
        )

        gaps = np.diff(
            np.r_[angles, angles[0] + 2 * math.pi]
        )

        radial = np.linalg.norm(
            pts - rc,
            axis=1
        )

        min_sep = min(
            np.linalg.norm(pts[i] - pts[j])
            for i in range(4)
            for j in range(i + 1, 4)
        )

        if min_sep < max(8, 0.7 * target):
            continue

        radial_loss = np.mean(
            ((radial - target) / max(target, 1)) ** 2
        )

        angle_loss = np.mean(
            ((gaps - math.pi / 2) / (math.pi / 2)) ** 2
        )

        loss = radial_loss + 0.8 * angle_loss

        if loss < best_loss:
            best = pts
            best_loss = loss

    if best is None or best_loss > 0.24:
        return None

    return best


def align_to_reference(reference, measured):
    """Match current four detections to previous screw identities."""
    best = None
    cost = float('inf')

    for perm in itertools.permutations(range(4)):
        trial = measured[list(perm)]

        distances = np.linalg.norm(
            trial - reference,
            axis=1
        )

        total = distances.sum()

        if total < cost:
            best = trial
            cost = total

    return best


def rigid_fit(template, observations):
    """Preserve the four-screw geometry using a rigid 2D fit."""
    a0 = template.mean(axis=0)
    b0 = observations.mean(axis=0)

    a = template - a0
    b = observations - b0

    u, _, vt = np.linalg.svd(a.T @ b)

    correction = np.eye(2)
    correction[1, 1] = np.linalg.det(u @ vt)

    rot = u @ correction @ vt

    predicted = (template - a0) @ rot + b0

    residual = float(
        np.max(
            np.linalg.norm(
                predicted - observations,
                axis=1
            )
        )
    )

    return predicted, residual


class RingGuided(Node):

    def __init__(self, args):
        super().__init__('ring_guided_live')

        self.args = args
        self.bridge = CvBridge()

        self.tf_buffer = Buffer(
            cache_time=Duration(seconds=10)
        )

        self.tf_listener = TransformListener(
            self.tf_buffer,
            self
        )

        self.pose = None
        self.info = None

        # State machine:
        # SEARCHING -> VERIFYING -> LOCKED -> REACQUIRE
        self.state = 'SEARCHING'

        self.template = None
        self.positions = None
        self.verify_positions = None

        self.verify_count = 0
        self.misses = 0

        self.last_frame_time = 0.0
        self.last_ring = None
        self.last_error = ''

        self.debug_pub = self.create_publisher(
            CompressedImage,
            DEBUG_TOPIC,
            10
        )

        self.json_pub = self.create_publisher(
            String,
            JSON_TOPIC,
            10
        )

        self.create_subscription(
            PoseStamped,
            POSE_TOPIC,
            self.on_pose,
            10
        )

        self.create_subscription(
            CameraInfo,
            INFO_TOPIC,
            self.on_info,
            qos_profile_sensor_data
        )

        self.create_subscription(
            Image,
            RGB_TOPIC,
            self.on_rgb,
            qos_profile_sensor_data
        )

        self.get_logger().info(
            'Four-screw geometry tracker ready: SEARCHING'
        )

    def on_pose(self, msg):
        self.pose = msg

    def on_info(self, msg):
        self.info = msg

    def reset(self, state='REACQUIRE'):
        """Clear the lock and allow global detection again."""
        self.state = state

        self.template = None
        self.positions = None
        self.verify_positions = None

        self.verify_count = 0
        self.misses = 0

    def project_ring(self, image):
        """Project teammate's 3D ring pose into the RGB image."""
        if self.pose is None or self.info is None:
            raise ValueError(
                'Waiting for ring pose and RGB camera_info'
            )

        if self.pose.header.frame_id == '':
            raise ValueError(
                'Ring pose has no frame_id'
            )

        t_img = (
            Time.from_msg(image.header.stamp).nanoseconds
            * 1e-9
        )

        t_pose = (
            Time.from_msg(self.pose.header.stamp).nanoseconds
            * 1e-9
        )

        if (
            t_img > 0
            and t_pose > 0
            and abs(t_img - t_pose) > self.args.max_pose_age
        ):
            raise ValueError(
                'Ring pose %.1fs from RGB frame'
                % abs(t_img - t_pose)
            )

        tf = self.tf_buffer.lookup_transform(
            image.header.frame_id,
            self.pose.header.frame_id,
            Time.from_msg(image.header.stamp),
            timeout=Duration(seconds=0.2)
        )

        tq = tf.transform.rotation

        qtf = [
            tq.x,
            tq.y,
            tq.z,
            tq.w
        ]

        tv = tf.transform.translation

        translation = np.array(
            [tv.x, tv.y, tv.z],
            dtype=float
        )

        pq = self.pose.pose.orientation

        qp = [
            pq.x,
            pq.y,
            pq.z,
            pq.w
        ]

        pp = self.pose.pose.position

        origin = np.array(
            [pp.x, pp.y, pp.z],
            dtype=float
        )

        angles = np.linspace(
            0,
            2 * np.pi,
            48,
            endpoint=False
        )

        local = np.column_stack((
            self.args.ring_radius * np.cos(angles),
            self.args.ring_radius * np.sin(angles),
            np.zeros_like(angles)
        ))

        world = np.vstack([
            origin,
            origin + rotate(qp, local)
        ])

        camera = rotate(qtf, world) + translation

        if np.min(camera[:, 2]) <= 0.03:
            raise ValueError(
                'Ring projects behind camera'
            )

        k = self.info.k

        pix = np.column_stack((
            k[0] * camera[:, 0] / camera[:, 2] + k[2],
            k[4] * camera[:, 1] / camera[:, 2] + k[5]
        ))

        center = pix[0]
        circle = pix[1:]

        rad = float(
            np.mean(
                np.linalg.norm(
                    circle - center,
                    axis=1
                )
            )
        )

        if not (
            np.isfinite(center).all()
            and 10 < rad < 500
        ):
            raise ValueError(
                'Projected ring size invalid'
            )

        return center, rad, circle

    def find_global(self, bgr, center, radius):
        """Full ring search, used only before a lock or after loss."""
        half = max(30, radius * 1.25)

        rect = (
            center[0] - half,
            center[1] - half,
            center[0] + half,
            center[1] + half
        )

        rmin = max(
            3,
            radius * self.args.screw_radius_min_fraction
        )

        rmax = max(
            rmin + 2,
            radius * self.args.screw_radius_max_fraction
        )

        proposals = candidates_in_crop(
            bgr,
            rect,
            rmin,
            rmax,
            min_dist=max(6, radius * 0.14)
        )

        chosen = select_four(
            proposals,
            center,
            radius,
            self.args.bolt_fraction
        )

        return proposals, chosen

    def track_local(self, bgr):
        """Track four local windows instead of searching the whole ring."""
        observed = []

        for point in self.positions:
            window = self.args.track_window

            rect = (
                point[0] - window,
                point[1] - window,
                point[0] + window,
                point[1] + window
            )

            matches = candidates_in_crop(
                bgr,
                rect,
                self.args.track_min_radius,
                self.args.track_max_radius,
                min_dist=5
            )

            matches = [
                m for m in matches
                if np.linalg.norm(m.xy - point)
                <= self.args.max_track_shift
            ]

            if not matches:
                return None

            winner = min(
                matches,
                key=lambda c:
                    np.linalg.norm(c.xy - point) - c.score
            )

            observed.append(winner.xy)

        observed = np.array(observed)

        min_sep = min(
            np.linalg.norm(
                observed[i] - observed[j]
            )
            for i in range(4)
            for j in range(i + 1, 4)
        )

        if min_sep < 7:
            return None

        return observed

    def on_rgb(self, msg):
        """Process one RGB frame and update the detection state."""
        now = time.monotonic()

        if (
            now - self.last_frame_time
            < 1.0 / max(self.args.fps, 0.1)
        ):
            return

        self.last_frame_time = now

        try:
            bgr = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )
        except Exception as exc:
            self.get_logger().warn(
                'RGB conversion: %s' % exc
            )
            return

        canvas = bgr.copy()

        ring_center = None
        ring_radius = None
        polygon = None

        try:
            ring_center, ring_radius, polygon = (
                self.project_ring(msg)
            )

            self.last_ring = (
                ring_center,
                ring_radius
            )

            self.last_error = ''

        except (
            ValueError,
            TransformException,
            LookupError
        ) as exc:
            self.last_error = str(exc)

        except Exception as exc:
            self.last_error = (
                'Projection: %s' % exc
            )

        proposals = []

        # LOCKED:
        # Keep the original screw identities and geometry.
        # Only search small regions near those four screws.
        if (
            self.state == 'LOCKED'
            and self.positions is not None
        ):
            if ring_center is not None:
                initial_center = self.positions.mean(
                    axis=0
                )

                ring_jump = np.linalg.norm(
                    initial_center - ring_center
                )

                if (
                    ring_jump
                    > ring_radius * 0.45
                ):
                    self.reset()

            if self.state == 'LOCKED':
                measured = self.track_local(bgr)

                if measured is not None:
                    fitted, residual = rigid_fit(
                        self.template,
                        measured
                    )

                    if (
                        residual
                        <= self.args.max_geometry_residual
                    ):
                        movement = np.linalg.norm(
                            fitted - self.positions,
                            axis=1
                        )

                        if (
                            np.max(movement)
                            >= self.args.deadband
                        ):
                            self.positions += (
                                self.args.smoothing
                                * (fitted - self.positions)
                            )

                        self.misses = 0

                    else:
                        self.misses += 1

                else:
                    self.misses += 1

                if (
                    self.misses
                    >= self.args.max_misses
                ):
                    self.reset()

        # SEARCHING / VERIFYING / REACQUIRE:
        # Require repeated consistent four-screw geometry.
        if (
            self.state != 'LOCKED'
            and ring_center is not None
        ):
            proposals, measured = self.find_global(
                bgr,
                ring_center,
                ring_radius
            )

            if measured is None:
                self.verify_count = 0
                self.verify_positions = None

                if self.state == 'VERIFYING':
                    self.state = 'SEARCHING'

            elif self.verify_positions is None:
                self.verify_positions = measured
                self.verify_count = 1
                self.state = 'VERIFYING'

            else:
                matched = align_to_reference(
                    self.verify_positions,
                    measured
                )

                differences = np.linalg.norm(
                    matched - self.verify_positions,
                    axis=1
                )

                if (
                    np.max(differences)
                    <= self.args.verify_tolerance
                ):
                    self.verify_count += 1

                    self.verify_positions = (
                        0.7 * self.verify_positions
                        + 0.3 * matched
                    )

                    if (
                        self.verify_count
                        >= self.args.verify_frames
                    ):
                        self.template = (
                            self.verify_positions.copy()
                        )

                        self.positions = (
                            self.verify_positions.copy()
                        )

                        self.state = 'LOCKED'
                        self.misses = 0

                        self.get_logger().info(
                            'LOCKED: four screw centers'
                        )

                else:
                    self.verify_count = 1
                    self.verify_positions = measured
                    self.state = 'VERIFYING'

        # Draw the projected outer ring.
        if polygon is not None:
            cv2.polylines(
                canvas,
                [np.round(polygon).astype(np.int32)],
                True,
                (255, 180, 0),
                2,
                cv2.LINE_AA
            )

        # Show competing candidates only during search.
        for c in proposals:
            cv2.circle(
                canvas,
                (
                    round(c.x),
                    round(c.y)
                ),
                round(c.r),
                (0, 220, 255),
                1,
                cv2.LINE_AA
            )

        # Draw the four selected/tracked screw centers.
        if self.state == 'LOCKED':
            points = self.positions
        else:
            points = self.verify_positions

        if points is not None:
            for i, (x, y) in enumerate(points):
                p = (
                    int(round(x)),
                    int(round(y))
                )

                cv2.circle(
                    canvas,
                    p,
                    9,
                    (0, 220, 0),
                    2,
                    cv2.LINE_AA
                )

                cv2.circle(
                    canvas,
                    p,
                    2,
                    (0, 0, 255),
                    -1,
                    cv2.LINE_AA
                )

                cv2.putText(
                    canvas,
                    'S%d' % (i + 1),
                    (p[0] + 9, p[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

        status = self.state

        if self.state == 'VERIFYING':
            status += ' %d/%d' % (
                self.verify_count,
                self.args.verify_frames
            )

        if (
            self.state == 'LOCKED'
            and self.misses
        ):
            status += (
                ' (tracking lost %d/%d)'
                % (
                    self.misses,
                    self.args.max_misses
                )
            )

        status_color = (
            (0, 255, 0)
            if self.state == 'LOCKED'
            else (0, 0, 255)
        )

        cv2.putText(
            canvas,
            status,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            status_color,
            2,
            cv2.LINE_AA
        )

        if self.last_error:
            cv2.putText(
                canvas,
                self.last_error[:95],
                (12, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 0, 255),
                2,
                cv2.LINE_AA
            )

        # Publish annotated image for Foxglove.
        success, buf = cv2.imencode(
            '.jpg',
            canvas,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                self.args.jpeg_quality
            ]
        )

        if success:
            debug = CompressedImage()
            debug.header = msg.header
            debug.format = 'jpeg'
            debug.data = buf.tobytes()

            self.debug_pub.publish(debug)

        # Publish screw pixel coordinates.
        # These are image pixels, NOT robot targets.
        data = {
            'state': self.state,
            'locked': self.state == 'LOCKED',
            'frame_id': msg.header.frame_id,
            'stamp': {
                'sec': msg.header.stamp.sec,
                'nanosec': msg.header.stamp.nanosec
            },
            'centers': (
                [
                    {
                        'id': 'S%d' % (i + 1),
                        'x': round(float(pt[0]), 3),
                        'y': round(float(pt[1]), 3)
                    }
                    for i, pt in enumerate(self.positions)
                ]
                if (
                    self.state == 'LOCKED'
                    and self.positions is not None
                )
                else []
            ),
            'ring_projection_valid': (
                ring_center is not None
            ),
            'note': (
                'Pixel coordinates only; '
                'not robot targets or measured 3D positions'
            )
        }

        output = String()
        output.data = json.dumps(data)

        self.json_pub.publish(output)


def make_parser():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        '--fps',
        type=float,
        default=1.0
    )

    parser.add_argument(
        '--ring-radius',
        type=float,
        default=0.046,
        help='Outer ring radius in meters'
    )

    parser.add_argument(
        '--bolt-fraction',
        type=float,
        default=0.77,
        help='Bolt-circle radius / outer ring radius'
    )

    parser.add_argument(
        '--screw-radius-min-fraction',
        type=float,
        default=0.065
    )

    parser.add_argument(
        '--screw-radius-max-fraction',
        type=float,
        default=0.20
    )

    parser.add_argument(
        '--max-pose-age',
        type=float,
        default=2.0
    )

    parser.add_argument(
        '--verify-frames',
        type=int,
        default=5
    )

    parser.add_argument(
        '--verify-tolerance',
        type=float,
        default=9.0
    )

    parser.add_argument(
        '--track-window',
        type=float,
        default=18.0
    )

    parser.add_argument(
        '--track-min-radius',
        type=int,
        default=4
    )

    parser.add_argument(
        '--track-max-radius',
        type=int,
        default=15
    )

    parser.add_argument(
        '--max-track-shift',
        type=float,
        default=11.0
    )

    parser.add_argument(
        '--max-geometry-residual',
        type=float,
        default=4.0
    )

    parser.add_argument(
        '--max-misses',
        type=int,
        default=4
    )

    parser.add_argument(
        '--smoothing',
        type=float,
        default=0.28
    )

    parser.add_argument(
        '--deadband',
        type=float,
        default=0.45
    )

    parser.add_argument(
        '--jpeg-quality',
        type=int,
        default=85
    )

    return parser


def main():
    args, ros_args = make_parser().parse_known_args()

    rclpy.init(args=ros_args)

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


if __name__ == '__main__':
    main()
