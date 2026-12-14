"""Camera side of the cell: find the ring (depth) and its screw heads (colour + depth), in base_link.

  Camera.grab_depth()   -> a fresh depth frame with the camera pose at the image time
  Camera.grab_color()   -> a fresh colour frame
  detect_part(...)      -> ring top face centre / normal, averaged over several frames
  detect_screws(...)    -> the screw heads (ID, 3D point on the screw axis), averaged over several frames
  detect_screws_and_holes(...) -> all 4 hole positions, each kind "screw" or "hole" (empty); needs 1-4 screws
  screw_states(view_a, view_b) -> {hole id: "seated" | "proud" | "empty" | "unknown"} from two arm positions
                                  (screw_perception.seat_check: head height by parallax)

Reuses screw_perception: pipeline (table, object, top face, circle), ring_guided_live (the tested live screw
detector: circles in the ring annulus, best four, edge-refined centres), screw_heads (3D heads, IDs counter-clockwise
seen from above). The drive order comes from screw_order (see screwing_cell).
The arm must stand still while these run: frames are averaged and checked against each other.
"""
import itertools
import math
import time
from dataclasses import dataclass, replace

import cv2
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image

from charuco_servo.move_to_charuco import BASE_FRAME, tf_matrix
from screw_perception import pipeline
from screw_perception.geometry import frame_from_normal
from screw_perception.ring_guided_live import choose_four, find_candidates, refine_screw_center
from screw_perception.screw_detector import depth_image_to_array
from screw_perception.screw_heads import HEAD_HEIGHT, Head, check_circle, measure_heads, pixel_ray, ray_plane
from screw_tightening import bright_heads, config, debug_view, head_rim
from screw_tightening.errors import TryAgain


@dataclass
class Part:
    center: np.ndarray      # centre of the top face, base_link, on the face plane
    normal: np.ndarray      # unit, up out of the part = the screw axis direction
    d: float                # face plane: normal . p + d = 0
    radius: float           # m
    height: float           # face above the table, m
    face_tilt: float = 0.0  # rad between the fitted face normal and the screw axis (check only)
    table_tilt: float = 0.0 # rad between the fitted table normal and the screw axis (check only)


class Camera:
    """Latest depth / colour images from the ZED, with TF looked up at each image's own time."""

    def __init__(self, mover, vision):
        self.mover, self.node, self.vision = mover, mover.node, vision
        self.latest, self.last_stamp, self.K = {}, {}, None
        node = self.node
        node.create_subscription(CameraInfo, config.INFO_TOPIC, self._on_info, qos_profile_sensor_data)
        node.create_subscription(Image, config.DEPTH_TOPIC,
                                 lambda m: self.latest.__setitem__("depth", m), qos_profile_sensor_data)
        node.create_subscription(CompressedImage, config.COLOR_TOPIC,
                                 lambda m: self.latest.__setitem__("color", m), qos_profile_sensor_data)
        self.debug_pub = node.create_publisher(CompressedImage, config.DEBUG_TOPIC, 2)
        self.last_view = None        # (colour image, R, t) of the last screw frame, for the drive-order image

    def publish_debug(self, jpeg):
        """Publish JPEG bytes (from debug_view.to_jpeg) on config.DEBUG_TOPIC. Main thread only."""
        if jpeg is None:
            return
        msg = CompressedImage()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = "camera_1_left_camera_frame_optical"
        msg.format = "jpeg"
        msg.data = jpeg
        self.debug_pub.publish(msg)

    def _on_info(self, msg):
        self.K = np.array(msg.k, dtype=float).reshape(3, 3)

    def compute(self, function, *args):
        """Heavy computing: done in the vision process while the arm keeps being streamed (see vision_process)."""
        return self.mover.compute(lambda: self.vision.run(function, *args))

    def wait_ready(self, timeout=15.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.mover.spin_for(0.1)
            if self.K is not None and "depth" in self.latest and "color" in self.latest:
                return
        missing = [n for n, ok in (("camera_info", self.K is not None), ("depth", "depth" in self.latest),
                                   ("colour", "color" in self.latest)) if not ok]
        raise RuntimeError(f"no {', '.join(missing)} from the ZED in {timeout:.0f} s (is the camera running?)")

    def _fresh(self, key, timeout=10.0):
        """Next message of `key` that is new and recent."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.mover.spin_for(0.02)
            msg = self.latest.get(key)
            if msg is None:
                continue
            stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
            age = self.node.get_clock().now().nanoseconds * 1e-9 - (stamp[0] + stamp[1] * 1e-9)
            if stamp != self.last_stamp.get(key) and age < 1.0:
                self.last_stamp[key] = stamp
                return msg
        raise RuntimeError(f"no new {key} image from the ZED in {timeout:.0f} s")

    def grab_depth(self):
        """(depth in m, camera->base_link rotation, translation) for a fresh frame."""
        for _ in range(5):
            msg = self._fresh("depth")
            try:
                T, _ = tf_matrix(self.mover.buffer, BASE_FRAME, msg.header.frame_id,
                                 when=Time.from_msg(msg.header.stamp), timeout=0.3)
            except Exception as error:
                self.node.get_logger().warn(f"no camera pose at the image time: {error}",
                                            throttle_duration_sec=2.0)
                continue
            return depth_image_to_array(msg), T[:3, :3], T[:3, 3]
        raise RuntimeError("could not get the camera pose at the depth image time (TF problem?)")

    def grab_color(self):
        msg = self._fresh("color")
        image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"could not decode the colour image ({msg.format})")
        return image


# ---------------- the ring ----------------

def _ring_job(depth, K, R, t, params, rng):
    """Runs in the vision process. (The random generator goes back too, so the next frame draws new numbers.)"""
    result = pipeline.run(depth, K, R, t, params, rng)
    result.world = result.table_pts = result.object_pts = None      # big and not needed: don't copy them back
    return result, rng


def detect_part(camera, frames=config.PART_FRAMES):
    """Average the ring's top face over `frames` depth frames. Raises if it is not found or frames disagree."""
    params = pipeline.Params(min_top_height=config.MIN_TOP_HEIGHT, max_top_height=config.MAX_TOP_HEIGHT)
    rng = np.random.default_rng(0)
    found, last_message = [], "no frame processed"
    for _ in range(3 * frames):
        depth, R, t = camera.grab_depth()
        result, rng = camera.compute(_ring_job, depth, camera.K, R, t, params, rng)
        if result.ok:
            found.append(result)
        else:
            last_message = result.message
        if len(found) == frames:
            break
    if len(found) < max(3, frames // 2):
        raise TryAgain(f"ring not found: only {len(found)}/{frames} good frames; last: {last_message}")

    # Screw axis. The ring lies flat on the table the robot stands on, so its screws point straight up. Measured
    # normals are worse than that assumption: the 90 mm face fit leans 3-4 deg in every run (2.8, 3.2, 3.5, 3.8 deg;
    # it tilted the bit visibly), and even the big table fit wobbles 0.4-2 deg between fits on the grooved rails.
    # config.SCREW_AXIS: "vertical" (default, base_link +z) or "table" (median table normal over the frames).
    # The fits are still made and must agree with the axis, so a part that is really not flat is refused.
    table_normals = np.array([r.table_n if r.table_n[2] > 0 else -r.table_n for r in found])
    face_normals = np.array([r.top_n if r.top_n[2] > 0 else -r.top_n for r in found])
    table_normal = np.median(table_normals, axis=0)
    table_normal /= np.linalg.norm(table_normal)
    face_normal = np.median(face_normals, axis=0)
    face_normal /= np.linalg.norm(face_normal)
    axis = {"vertical": np.array([0.0, 0.0, 1.0]), "table": table_normal}[config.SCREW_AXIS]
    table_tilt = float(np.arccos(np.clip(table_normal @ axis, -1, 1)))
    face_tilt = float(np.arccos(np.clip(face_normal @ axis, -1, 1)))
    if table_tilt > config.MAX_TABLE_TILT:
        raise TryAgain(f"the table fits {math.degrees(table_tilt):.1f} deg off the screw axis "
                       f"(limit {math.degrees(config.MAX_TABLE_TILT):.0f}): table not level, or a bad table fit")
    if face_tilt > config.MAX_FACE_TILT:
        raise TryAgain(f"the ring's top face fits {math.degrees(face_tilt):.1f} deg off the screw axis "
                       f"(limit {math.degrees(config.MAX_FACE_TILT):.0f}): is the ring lying flat on the table?")

    centers = np.array([r.top_center for r in found])
    center = centers.mean(axis=0)
    spread = float(np.linalg.norm(centers - center, axis=1).max())
    if spread > config.MAX_PART_SPREAD:
        raise TryAgain(f"ring detections disagree ({spread * 1000:.1f} mm); hold the arm still and check the view")
    # the face height, on the level plane through the fitted face points (the circle centre is in the fitted plane)
    height_along_axis = float(np.mean([np.mean(r.top_pts @ axis) for r in found]))
    center = center + (height_along_axis - float(center @ axis)) * axis
    return Part(center=center, normal=axis, d=-float(axis @ center),
                radius=float(np.mean([r.top_radius for r in found])),
                height=float(np.mean([r.top_height for r in found])), face_tilt=face_tilt, table_tilt=table_tilt)


# ---------------- the screws ----------------

def ring_annulus_px(part, K, R, t):
    """The ring's top face projected into the image: (outer outline, inner outline, centre), all pixels.

    Same construction as ring_guided_live.project_ring: circles of radius RING_RADIUS * OUTER/INNER_FRACTION
    in the face plane around the face centre (the bolt circle, ~30 mm, lies between them)."""
    e1, e2, _ = frame_from_normal(part.normal).T
    angles = np.linspace(0, 2 * math.pi, 96, endpoint=False)

    def project(points):
        cam = (points - t) @ R                       # world -> camera: R^T (p - t)
        if np.any(cam[:, 2] <= 0.05):
            raise RuntimeError("the ring is behind (or touching) the camera")
        return np.rint(np.column_stack((K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2],
                                        K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]))).astype(np.int32)

    def ring(radius):
        return part.center + radius * (np.outer(np.cos(angles), e1) + np.outer(np.sin(angles), e2))

    return (project(ring(config.RING_RADIUS * config.RING_OUTER)),
            project(ring(config.RING_RADIUS * config.RING_INNER)),
            project(part.center[None, :])[0])


def find_screw_pixels(image, part, K, R, t, depth_shape):
    """(the four screw circles {x, y, r} in depth-image pixels or None, view) where view = what was searched
    (ring outlines and candidate circles, colour-image pixels) for the debug image.

    config.SCREW_CENTERS "rim" (default since 10 Dec): Hough circles inside the projected annulus only seed a rim
    fit at the predicted head size (head_rim.find_heads), then choose_four. "hough": ring_guided_live's detector as
    before (Hough centre + refine_screw_center), whose centres jumped up to 3.4 mm between still frames.
    """
    outer, inner, center = ring_annulus_px(part, K, R, t)
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [outer], 255)
    cv2.fillPoly(mask, [inner], 0)
    ys, xs = np.where(mask > 0)
    if len(xs) < 50:
        raise RuntimeError("the ring is not (fully) in the camera image")
    pad = 35
    x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x1, y1 = min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1)

    scale = depth_shape[1] / w                         # colour and depth are the same size on this ZED
    if config.SCREW_CENTERS == "rim":
        # Hough circles only seed a rim fit at the predicted head size (head_rim: why, and the measured gain)
        group, seeds, rims = head_rim.find_heads(image, mask, outer, center, K, R, t, part.normal, part.d)
        view = {"outer": outer, "inner": inner, "candidates": seeds, "rims": rims}
        if group is None and config.SCREW_FALLBACK:       # 10 Dec: light face / off-centre annulus (bright_heads)
            group, info = bright_heads.find_heads_bright(image, part, K, R, t)
            view["fallback"] = "bright_heads: " + ("found 4" if group is not None else info.get("why", "nothing"))
            view["bright_peaks"] = info.get("peaks", [])     # single spots: find_holes_in_frame uses them (1-4 screws)
        if group is None:
            return None, view
        return [{"x": s["x"] * scale, "y": s["y"] * scale, "r": s["r"] * scale, "rms": s["rms"]}
                for s in group], view

    valid = []                                         # config.SCREW_CENTERS == "hough": the 9 Dec detector
    for c in find_candidates(image[y0:y1, x0:x1]):
        c = {**c, "x": c["x"] + x0, "y": c["y"] + y0}
        px, py = round(c["x"]), round(c["y"])
        if 0 <= px < w and 0 <= py < h and mask[py, px]:
            valid.append(c)
    view = {"outer": outer, "inner": inner, "candidates": valid}
    group, _ = choose_four(valid, center, outer)
    if group is None:
        return None, view
    out = []
    for screw in group:
        x, y, _refined = refine_screw_center(image, screw["x"], screw["y"], screw["r"])
        out.append({"x": x * scale, "y": y * scale, "r": screw["r"] * scale})
    return out, view


def _screw_job(image, depth, K, R, t, part):
    """Runs in the vision process: one image + depth pair -> (heads or None, text, debug JPEG)."""
    pixels, view = find_screw_pixels(image, part, K, R, t, depth.shape)
    heads, text, ok = None, "no group of four screw circles in the image", False
    if pixels is not None:
        # ring_center=None: angles and radii are taken about the heads' own centroid. The fitted face
        # centre can sit ~3 mm off the bolt circle's centre, which would fail the square check.
        heads = measure_heads(depth, K, R, t, part.normal, part.d, pixels, ring_center=None)
        ok, text = check_circle(heads, tol_radius=0.005, tol_angle=15.0, expected_n=config.EXPECTED_SCREWS)
        if ok:
            for head in heads:
                # The circle centre is the head TOP, HEAD_HEIGHT above the face. Cut the camera ray with that
                # plane (not the face) so the point is on the screw axis, whatever angle the camera looks from.
                ray = R @ pixel_ray(K, *head.px)
                head.point = ray_plane(t, ray, part.normal, part.d - HEAD_HEIGHT)
    used = pixels is not None and ok
    jpeg = debug_view.to_jpeg(debug_view.draw_frame(image, view, heads, text, used))
    return (heads if used else None), text, jpeg


def measure_frame(camera, part):
    """One image + depth pair -> (list of Head with IDs by angle, text), or (None, why).
    Also publishes a debug image of the frame (config.DEBUG_TOPIC)."""
    image = camera.grab_color()
    depth, R, t = camera.grab_depth()
    heads, text, jpeg = camera.compute(_screw_job, image, depth, camera.K, R, t, part)
    camera.publish_debug(jpeg)
    camera.last_view = (image, R, t)
    return heads, text


def _order_job(image, K, R, t, heads_in_order):
    """Runs in the vision process."""
    return debug_view.to_jpeg(debug_view.draw_order(image, K, R, t, heads_in_order))


def publish_order_image(camera, heads_in_order):
    """The final head positions and the drive order, drawn on the last screw frame."""
    if camera.last_view is None:
        return
    image, R, t = camera.last_view
    camera.publish_debug(camera.compute(_order_job, image, camera.K, R, t, heads_in_order))


def fuse_heads(frames, match=config.SCREW_MATCH):
    """Combine heads over frames: per head the MEDIAN position of the frames that agree. Returns (heads, spread).

    Heads are matched to the first frame's by position, not by ID (an ID near the 0/360 deg boundary can flip
    between frames). A frame whose heads are more than `match` from the median is left out (a wrong circle);
    one good frame is enough. `spread` (m) is the largest distance of a kept frame's head from the median: only
    reported, the live tracker watches each screw on the way down anyway (see live_align)."""
    ref = frames[0]
    aligned = []
    for frame in frames:
        pairs = [min(frame, key=lambda o: np.linalg.norm(o.point - h.point)) for h in ref]
        if len({id(p) for p in pairs}) == len(ref):           # one-to-one with the first frame's heads
            aligned.append(pairs)
    points = np.array([[h.point for h in pairs] for pairs in aligned])          # frame x head x 3
    median = np.median(points, axis=0)
    keep = np.all(np.linalg.norm(points - median, axis=2) < match, axis=1)
    if not keep.any():
        raise TryAgain("the screw frames do not agree on any head (each one sees different circles)")
    points = points[keep]
    median = np.median(points, axis=0)
    spread = float(np.linalg.norm(points - median, axis=2).max())
    return [replace(head, point=median[i]) for i, head in enumerate(ref)], spread


def detect_screws(camera, part, frames=config.SCREW_FRAMES, log=None, tries=3 * config.SCREW_FRAMES):
    """The screw heads (median over up to `frames` image pairs; one good frame is enough; at most `tries` pairs).
    Each head.point is on its screw axis."""
    good, last_why = [], "no frame processed"
    for _ in range(tries):
        heads, why = measure_frame(camera, part)
        if heads is None:
            last_why = why
            if log:
                log.warn(f"screw frame rejected: {why}")
            continue
        good.append(heads)
        if len(good) == frames:
            break
    if not good:
        raise TryAgain(f"screws not found in any of {tries} frames; last: {last_why}")
    heads, spread = fuse_heads(good)
    if log:
        message = f"screw positions from {len(good)} frame(s), spread {spread * 1000:.1f} mm"
        if spread > config.MAX_SCREW_SPREAD:
            log.warn(message + " (noisy)")
        else:
            log.info(message)
    return heads


# ---------------- screws and empty holes ----------------
# The 4 holes are a square on the bolt circle, so the screws that are visible tell where the empty holes are.
#   3 or 4 screws: the square is fixed by the screws. 2: also (the ring centre from depth says on which side it lies).
#   1: the ring centre from depth is needed too and it can be ~8 mm off, so the HOLE positions are only rough (the
#      screw's own position is still the measured one). 0: not possible.

@dataclass
class Hole(Head):
    """One of the 4 positions on the ring. Has everything a Head has (id, px, point, angle_deg, radius_m), plus kind.
    point (base_link): screw -> top of the head on the screw axis, as detect_screws; hole -> its opening on the face."""
    kind: str = "screw"          # "screw" or "hole" (= empty)
    rough: bool = False          # True: position is only a guess (an empty hole when just 1 screw is visible)


def _fit_square(q):
    """Best square of holes through the head positions q (complex, m, in the face plane, 0 = ring centre from depth).
    Returns (the 4 hole positions, {hole index: head index}) or (None, {})."""
    corners = 1j ** np.arange(4)
    radius = config.BOLT_RADIUS

    def match(holes):
        pairs = {}
        for k, hole in enumerate(holes):
            i = int(np.argmin(np.abs(q - hole)))
            if abs(q[i] - hole) < config.HOLE_TOL:
                pairs[k] = i
        return pairs                                 # holes are 42 mm apart, so a head never matches two of them

    best = None
    for i, j in itertools.permutations(range(len(q)), 2):
        for step in (1, 2):                          # head i in hole 0, head j in hole `step` (neighbour / opposite)
            slots = {0: i, step: j}
            holes = None
            for _ in range(3):                       # fit centre + rotation (size fixed), see which heads match, refit
                k = np.array(list(slots))
                points, ideal = q[list(slots.values())], corners[k]
                turn = np.sum((points - points.mean()) * np.conj(ideal - ideal.mean()))
                turn = radius * turn / max(abs(turn), 1e-12)
                center = points.mean() - turn * ideal.mean()
                holes = center + turn * corners
                slots = match(holes)
                if len(slots) < 2:
                    break
            if len(slots) < 2 or abs(center) > config.MAX_PATTERN_OFF:
                continue
            error = float(np.sqrt(np.mean([abs(q[i2] - holes[k2]) ** 2 for k2, i2 in slots.items()])))
            score = (len(slots), -error)
            if best is None or score > best[0]:
                best = (score, holes, slots)
    if best is not None:
        return best[1], best[2]
    if len(q) == 1 and abs(abs(q[0]) - radius) < config.MAX_PATTERN_OFF:     # one screw: lean on the ring centre
        out = q[0] / abs(q[0])
        return q[0] - radius * out + radius * out * corners, {0: 0}
    return None, {}


def _bright_fraction(image, K, R, t, part, point, radius_px):
    """How much bright metal is around an unfilled hole: bright pixels / pixels of a screw head. None = out of view."""
    cam = R.T @ (point - t)
    u, v = K[0, 0] * cam[0] / cam[2] + K[0, 2], K[1, 1] * cam[1] / cam[2] + K[1, 2]
    pad = int(math.ceil(3.0 * radius_px))
    h, w = image.shape[:2]
    if not (pad <= u < w - pad and pad <= v < h - pad):
        return None
    x0, y0 = int(u) - pad, int(v) - pad
    gray = cv2.cvtColor(image[y0:y0 + 2 * pad + 1, x0:x0 + 2 * pad + 1], cv2.COLOR_BGR2GRAY)
    yy, xx = np.mgrid[0:gray.shape[0], 0:gray.shape[1]]
    dist = np.hypot(xx + x0 - u, yy + y0 - v)
    face = float(np.median(gray[(dist > 1.8 * radius_px) & (dist < 3.0 * radius_px)]))
    bright = np.count_nonzero(gray[dist < 1.8 * radius_px] > face + 40.0)
    return bright / (math.pi * radius_px ** 2)


def _head_contrast(image, u, v, radius_px):
    """Grey levels a head at pixel (u, v) is brighter than the face around it."""
    pad = int(math.ceil(3.0 * radius_px))
    x0, y0 = max(0, int(u) - pad), max(0, int(v) - pad)
    gray = cv2.cvtColor(image[y0:int(v) + pad + 1, x0:int(u) + pad + 1], cv2.COLOR_BGR2GRAY)
    yy, xx = np.mgrid[0:gray.shape[0], 0:gray.shape[1]]
    dist = np.hypot(xx + x0 - u, yy + y0 - v)
    head, face = gray[dist < 0.8 * radius_px], gray[(dist > 1.8 * radius_px) & (dist < 3.0 * radius_px)]
    return float(np.median(head)) - float(np.median(face)) if head.size and face.size else 0.0


def find_holes_in_frame(image, depth_shape, K, R, t, part, check_empty=True):
    """One image -> (4 Hole or None, text, view). No ROS. IDs are counter-clockwise seen from above, but only within
    this frame; detect_screws_and_holes numbers them at the end.
    check_empty=False: do not reject the frame when an empty-looking hole has something bright in it (the state check's
    side views: whether a hole has a screw is already known from straight above)."""
    pixels, view = find_screw_pixels(image, part, K, R, t, depth_shape)
    scale = depth_shape[1] / image.shape[1]
    # every head found, also when they are not a group of four. The brightness test matters: with screws missing,
    # find_screw_pixels' fallback (bright_heads) can complete the group of four with spots that are not there.
    # 11 Dec: with 3 screws (one proud) head_rim found no rim at all, and bright_heads wants a square of 4; so its single
    # bright spots are candidates too (refined to the head rim), after the rims. Contrast + the bolt square decide.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if view.get("bright_peaks") else None
    spots = []
    for peak in view.get("bright_peaks", []):
        x, y = bright_heads.refine_spot(gray, peak, peak["r"])
        spots.append({"x": x * scale, "y": y * scale, "r": peak["r"] * scale})
    candidates = []
    for p in [{k: rim[k] * scale for k in ("x", "y", "r")} for rim in view.get("rims", [])] + (pixels or []) + spots:
        if all(math.hypot(p["x"] - c["x"], p["y"] - c["y"]) > c["r"] for c in candidates) \
                and _head_contrast(image, p["x"] / scale, p["y"] / scale, p["r"] / scale) > config.HEAD_MIN_CONTRAST:
            candidates.append(p)
    if not candidates:
        return None, "no screw heads found (at least 1 is needed to locate the holes)", view

    e1, e2, n = frame_from_normal(part.normal).T
    tops = np.array([ray_plane(t, R @ pixel_ray(K, c["x"], c["y"]), part.normal, part.d - HEAD_HEIGHT)
                     for c in candidates])
    rel = tops - part.center
    square, filled = _fit_square(rel @ e1 + 1j * (rel @ e2))
    if square is None:
        return None, f"{len(candidates)} head(s) found, but not where screws can be on the ring", view

    middle = square.mean()
    holes = []
    for k, z in enumerate(square):
        on_face = part.center + z.real * e1 + z.imag * e2
        if k in filled:
            c = candidates[filled[k]]
            z = rel[filled[k]] @ e1 + 1j * (rel[filled[k]] @ e2)
            hole = Hole(kind="screw", px=(c["x"], c["y"]), point=tops[filled[k]])
        else:
            radius_px = candidates[0]["r"] / scale          # predicted head size
            bright = _bright_fraction(image, K, R, t, part, on_face, radius_px)
            if bright is None:
                return None, "an empty-looking hole is out of the picture", view
            if check_empty and bright > config.HOLE_MAX_BRIGHT:
                return None, f"a hole looks empty but something bright is there ({bright * 100:.0f} % of a head)", view
            cam = R.T @ (on_face - t)
            hole = Hole(kind="hole", point=on_face, rough=len(filled) == 1,
                        px=(K[0, 0] * cam[0] / cam[2] + K[0, 2], K[1, 1] * cam[1] / cam[2] + K[1, 2]))
        hole.angle_deg = float(np.degrees(np.angle(z - middle)) % 360.0)
        hole.radius_m = float(abs(z - middle))
        holes.append(hole)
    holes.sort(key=lambda h: h.angle_deg)
    for i, hole in enumerate(holes, start=1):
        hole.id = i
    return holes, f"{len(filled)} screw(s), {4 - len(filled)} empty hole(s)", view


def keep_ids(holes, known):
    """Give the holes the IDs they had before. known: {id: angle_deg} from the last look, or None (keep as numbered).

    The four holes look alike, so this picks the numbering that needs the LEAST turning of the ring since the last
    look. Right as long as it turned less than 45 deg in between; sliding the ring does not matter at all."""
    holes = sorted(holes, key=lambda h: h.angle_deg)
    if known:
        def turn(shift):                             # mean turn (deg, +-180) if holes[shift] is hole 1
            diff = [holes[(shift + i) % 4].angle_deg - known[i + 1] for i in range(4)]
            return abs(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(diff))))))
        shift = min(range(4), key=turn)
        holes = holes[shift:] + holes[:shift]
    for i, hole in enumerate(holes, start=1):
        hole.id = i
    return holes


def _holes_job(image, depth_shape, K, R, t, part, known=None, check_empty=True):
    """Runs in the vision process."""
    holes, text, view = find_holes_in_frame(image, depth_shape, K, R, t, part, check_empty)
    if holes is not None:
        holes = keep_ids(holes, known)
    return holes, text, debug_view.to_jpeg(debug_view.draw_frame(image, view, holes, text, holes is not None))


def fuse_holes(frames):
    """Combine frames of 4 Holes. Per position: screw or hole by majority, median point of the frames that voted so.
    Raises if a position has no clear majority. Returns the 4 Holes, IDs counter-clockwise seen from above."""
    ref, groups = frames[0], [[] for _ in frames[0]]
    for frame in frames:
        near = [min(frame, key=lambda o: np.linalg.norm((o.point - h.point)[:2])) for h in ref]
        if len({id(h) for h in near}) == len(ref):   # one-to-one with the first frame
            for group, hole in zip(groups, near):
                group.append(hole)
    out = []
    for group in groups:
        kinds = [h.kind for h in group]
        kind = max(("screw", "hole"), key=kinds.count)
        if 2 * kinds.count(kind) <= len(kinds):
            raise RuntimeError("the frames do not agree whether a hole has a screw in it; check the view and rerun")
        votes = [h for h in group if h.kind == kind]
        turn = np.median(np.mod([h.angle_deg - votes[0].angle_deg + 180 for h in votes], 360)) - 180
        out.append(replace(votes[0], point=np.median([h.point for h in votes], axis=0),
                           angle_deg=float((votes[0].angle_deg + turn) % 360), rough=any(h.rough for h in votes)))
    out.sort(key=lambda h: h.angle_deg)
    for i, hole in enumerate(out, start=1):
        hole.id = i
    return out


def detect_screws_and_holes(camera, part, frames=config.SCREW_FRAMES, log=None, known=None, tries=None, check_empty=True):
    """All 4 positions on the ring, as a list of Hole sorted by id (1-4, counter-clockwise seen from above).
    known: {h.id: h.angle_deg for h in <the last result>} keeps the same IDs if the ring was turned (< 45 deg) since.
    hole.kind is "screw" or "hole" (empty), hole.point its 3D position in base_link. Needs at least 1 screw."""
    good, last_why = [], "no frame processed"
    for _ in range(tries or 3 * frames):
        image = camera.grab_color()
        depth, R, t = camera.grab_depth()
        holes, text, jpeg = camera.compute(_holes_job, image, depth.shape, camera.K, R, t, part,
                                            known, check_empty)
        camera.publish_debug(jpeg)
        camera.last_view = (image, R, t)
        if holes is None:
            last_why = text
            if log:
                log.warn(f"screw/hole frame rejected: {text}")
            continue
        good.append(holes)
        if len(good) == frames:
            break
    if len(good) < 2:                                # one frame alone must not decide that a hole is empty
        raise RuntimeError(f"screws and holes not found (only {len(good)} good frame(s)); last: {last_why}")
    holes = keep_ids(fuse_holes(good), known)
    if log:
        log.info(f"{len(good)} frame(s): " + ", ".join(
            f"{h.id}={h.kind}{' (rough)' if h.rough else ''}" for h in holes))
    return holes


def look(camera, part, frames=config.SCREW_FRAMES, log=None, known=None, check_empty=True):
    """detect_screws_and_holes from where the arm is now, plus where the camera was: one "view" for screw_states.
    Returns (holes, camera origin in base_link). The arm must stand still."""
    holes = detect_screws_and_holes(camera, part, frames=frames, log=log, known=known, check_empty=check_empty)
    return holes, np.array(camera.last_view[2], float)


def screw_states(view_a, view_b, seated_z=None, kinds=None):
    """Is each hole empty, or is its screw seated or sticking up (proud)? Uses screw_perception.seat_check.

    view_a, view_b: (holes, camera origin) from look() at two arm positions far apart (the captures used ~0.36 m,
    cap2/pose_A.json and pose_B.json). Take view B with known={h.id: h.angle_deg for h in view_a[0]} so the IDs match.
    Each screw's point lies on the camera's line of sight to the head top, so the two lines cross at the real head top.
    seated_z: optional height (m, base_link z) of a SEATED head top; see seat_check.judge. Without it the two lowest
    heads are taken as seated, so at least two screws must be seated or the answer is wrong.
    kinds: optional {hole id: "screw" | "hole"} from straight above (more reliable than the side views): a hole there is
    empty; a screw that a side view missed is "unknown" (only that one).
    Returns (states {id: state}, info {'rise_mm': {id: mm}, 'notes': [...], 'miss_mm': {id: mm}})."""
    from screw_perception.seat_check import judge, triangulate
    (holes_a, cam_a), (holes_b, cam_b) = view_a, view_b
    b_by_id = {h.id: h for h in holes_b}
    if sorted(b_by_id) != sorted(h.id for h in holes_a):
        raise RuntimeError("views A and B do not have the same hole IDs")
    tops, miss = {}, {}
    for a in holes_a:
        b = b_by_id[a.id]
        if np.linalg.norm((a.point - b.point)[:2]) > config.SEAT_VIEW_GAP:
            raise RuntimeError(f"hole {a.id} is {1000 * np.linalg.norm((a.point - b.point)[:2]):.0f} mm apart in "
                               "views A and B: the IDs do not match (ring moved?)")
        if kinds is not None and kinds.get(a.id) == "hole":
            tops[a.id] = None
        elif kinds is not None and kinds.get(a.id) == "screw" and "hole" in (a.kind, b.kind):
            tops[a.id] = "unknown"                   # a side view did not see this screw
        elif a.kind == "hole" and b.kind == "hole":
            tops[a.id] = None
        elif a.kind != b.kind or a.rough or b.rough:
            tops[a.id] = "unknown"                   # one view sees a screw, the other an empty hole
        else:
            point, gap = triangulate(cam_a, a.point - cam_a, cam_b, b.point - cam_b)
            tops[a.id], miss[a.id] = point, 1000 * gap
    states, info = judge(tops, up=np.array([0.0, 0.0, 1.0]), seated_z=seated_z)
    info["miss_mm"] = miss
    return states, info
