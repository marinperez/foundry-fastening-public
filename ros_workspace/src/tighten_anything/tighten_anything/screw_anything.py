#!/usr/bin/env python3
"""Tighten the screws of a part with a flat top of ANY shape, ANY number of screws in ANY layout, in a random order.

    ros2 run tighten_anything screw_anything --dry-run                 # find the part, plan, move nothing
    ros2 run tighten_anything screw_anything --look-only               # find the part and its screws, then go home
    ros2 run tighten_anything screw_anything --no-tool --screws 1      # motion only, screwdriver never started
    ros2 run tighten_anything screw_anything --screws 1                # the real thing, first screw only
    ros2 run tighten_anything screw_anything                           # all screws
    ros2 run tighten_anything screw_anything --seed 81723              # the same order as an earlier run

Needs the same as screw_cell: robot drivers, `ros2 launch tighten_anything screw_anything.launch.py` (= screw_cell's
launch: ZED, MoveIt, TF, screw_tracker, Foxglove), SB_ROBOT_TOKEN (not for --dry-run), the screwdriver on the network.
Assumes: one part on the table, its top flat, level and the highest thing on it except the screw heads, at most
MAX_PART_SIZE across, every screw the same (M4, ~8.4 mm visible head), standing straight up out of the top.

Steps
  1. move home (always first, as screw_cell)
  2. find the part from home: 8 depth frames; the biggest object on the table, its HIGHEST flat face is the top;
     its outline (any shape), centre, size; refuse if something sticks up above it          (top_face.py)
  3. hover: bit tip 100 mm above the centre of the top, pointing down
  4. find the screws: view A (hover) and view B (LOOK_SHIFT sideways), 5 frames each. A head is kept only if both
     views put it at the same point at a sensible height above the face, which also MEASURES how far it stands up.
     IDs 1..N counter-clockwise; a RANDOM order (seed printed); screws standing up more than MAX_DRIVE_RISE are
     reported and not driven. Every move for every screw is planned and checked before the first one     (heads.py)
  5. each screw, in that order: screw_cell's own steps (screwing_cell.Cell), with "find the screws again" replaced by
     follow.py: the part is not clamped, so before each try the heads are found again from hover and the whole
     pattern is fitted as one turn + shift (any layout; at most MAX_TURN, MAX_SHIFT):
       over the screw -> live tracker locks -> 20 mm/s down to 20 mm -> 2 mm/s to 4 mm, centred -> error < 1 mm ->
       screwdriver, feed until the controller's result (or 18 mm) -> off -> up -> hover. 3 tries, then skipped.
  6. home; print what was found, the order, "x/N screws tightened" and why any was not.
ONE external-control session for the whole run, as screw_cell. No confirmation prompt: hand on the e-stop.
"""
import argparse
import math
import random
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import CompressedImage
from visualization_msgs.msg import Marker, MarkerArray

from charuco_servo.move_to_charuco import robot_token
from screw_tightening import config
from screw_tightening.motion import CellMover
from screw_tightening.perception import Camera
from screw_tightening.screwdriver import ResultWatcher, Screwdriver, tightening_host
from screw_tightening.screwing_cell import Cell
from screw_tightening.vision_process import VisionProcess
from tighten_anything import follow as follow_mod
from tighten_anything import heads as hd
from tighten_anything import settings, top_face


# ---------------- work done in the vision process (plain functions, no ROS) ----------------

def _top_job(depth, K, R, t, min_top, max_top, rng):
    return top_face.frame_job(depth, K, R, t, min_top, max_top, rng)


def _fuse_top_job(found, max_face_tilt):
    return top_face.fuse_frames(found, max_face_tilt)


def _heads_job(image, depth, K, R, t, top, outline_xy, margin, title):
    if image.shape[:2] != depth.shape[:2]:
        image = cv2.resize(image, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_LINEAR)
    heads, view = hd.find_heads(image, depth, K, R, t, top, outline_xy, margin)
    return heads, view["in_view"], [r["why"] for r in view["rejected"]], hd.to_jpeg(hd.draw_frame(image, view, title))


def _screws_image_job(image, depth_shape, K, R, t, top, screws, order, rejected, title):
    if image.shape[:2] != tuple(depth_shape[:2]):
        image = cv2.resize(image, (int(depth_shape[1]), int(depth_shape[0])), interpolation=cv2.INTER_LINEAR)
    return hd.to_jpeg(hd.draw_screws(image, K, R, t, top, screws, order, rejected, title))


def _follow_job(known, rises, rays, top, target, anchor):
    return follow_mod.follow(known, rises, rays, top, target, anchor)


class AnythingCamera(Camera):
    """screw_cell's camera (fresh frames, TF at the image time), with its own debug image topic."""

    def __init__(self, mover, vision):
        super().__init__(mover, vision)
        self.node.destroy_publisher(self.debug_pub)
        self.debug_pub = self.node.create_publisher(CompressedImage, settings.DEBUG_TOPIC, 2)


class AnythingCell(Cell):
    """screw_cell's Cell; finding the part and the screws, and finding them again, are replaced."""

    def __init__(self, node, mover, camera, driver, watcher):
        super().__init__(node, mover, camera, driver, watcher)
        self.top = None                 # top_face.Top, as found from home (its plane coordinates are used throughout)
        self.outline_xy = None          # the outline where the part is now (plane coordinates of self.top)
        self.rises = {}                 # {screw id: height of its head top above the face used for driving}
        self.found = []                 # the screws from views A + B (dicts from heads.match_views, numbered)
        self.rejected = []
        self.views = {}                 # view name -> (image, depth shape, R, t) of its last frame
        self.markers = node.create_publisher(
            MarkerArray, settings.MARKER_TOPIC,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.min_top, self.max_top = settings.MIN_TOP_HEIGHT, settings.MAX_TOP_HEIGHT

    # ---------------- the part ----------------

    def find_part(self, from_hover=False):
        """The part's top. From home: good enough to go above it (depth from there is poor on a black top). From hover:
        measured again from close up, with the strict tilt check; that one is used for everything after."""
        rough = self.top if from_hover else None
        limit = None if from_hover else settings.HOME_FACE_TILT
        camera, frames = self.camera, config.PART_FRAMES
        rng = np.random.default_rng(0)
        found, last = [], "no frame processed"
        for _ in range(3 * frames):
            depth, R, t = camera.grab_depth()
            if rough is not None and not _all_in_image(rough.outline, depth.shape, camera.K, R, t):
                raise RuntimeError("the part's top is not fully in the camera image from hover; not going on")
            out, text, rng = camera.compute(_top_job, depth, camera.K, R, t, self.min_top, self.max_top, rng)
            if out is None:
                last = text
                self.log.warn(f"part frame rejected: {text}")
            else:
                found.append(out)
            if len(found) == frames:
                break
        if len(found) < max(3, frames // 2):
            raise RuntimeError(f"part not found: only {len(found)}/{frames} good depth frames; last: {last}")
        top = camera.compute(_fuse_top_job, found, limit)
        if rough is not None:
            move = top.center - rough.center
            if np.linalg.norm(move) > settings.REFIT_MAX_SHIFT:
                raise RuntimeError(f"the top measured from hover is {np.linalg.norm(move) * 1000:.0f} mm from where it "
                                   f"was measured from home (limit {settings.REFIT_MAX_SHIFT * 1000:.0f}); not going on")
            self.log.info(f"measured again from hover: {np.linalg.norm(move[:2]) * 1000:.1f} mm sideways and "
                          f"{move[2] * 1000:+.1f} mm in height from the measurement from home")
        self.top, self.outline_xy = top, top.outline_2d()
        c = top.center
        self.log.info(
            f"part top: centre ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}) m, {top.size[0] * 1000:.0f} x "
            f"{top.size[1] * 1000:.0f} mm, {top.height * 1000:.0f} mm above the table, outline {len(top.outline)} "
            f"corners, {top.extra['area'] * 1e4:.0f} cm^2"
            + (f", {top.steps} lower level(s) skipped" if top.steps else "")
            + f"; screw axis = {config.SCREW_AXIS}; fits for comparison: table "
              f"{math.degrees(top.table_tilt):.1f} deg, face {math.degrees(top.face_tilt):.1f} deg off it")
        return top

    # ---------------- the screws ----------------

    def look(self, name, frames, outline_xy, margin):
        """`frames` colour frames from where the arm is (it holds still). Returns (heads seen in most frames, the
        part fully in view in all of them)."""
        camera, got, in_view, left_out = self.camera, [], True, []
        for k in range(frames):
            image = camera.grab_color()
            depth, R, t = camera.grab_depth()
            heads, seen_all, why_not, jpeg = camera.compute(
                _heads_job, image, depth, camera.K, R, t, self.top, outline_xy, margin,
                f"view {name}, frame {k + 1}/{frames}")
            camera.publish_debug(jpeg)
            self.views[name] = (image, depth.shape, R, t)
            got.append((heads, t))
            in_view = in_view and seen_all
            left_out.append(why_not)
        fused = hd.fuse_view(got)
        if any(left_out):                                   # once per view, not once per frame
            most = max(left_out, key=len)
            self.log.info(f"view {name}: {len(most)} head-like spot(s) left out (in up to "
                          f"{sum(1 for w in left_out if w)}/{frames} frames): " + "; ".join(most))
        self.log.info(f"view {name}: heads per frame {[len(h) for h, _ in got]}; {len(fused)} seen in at least "
                      f"{settings.MIN_FRAME_SHARE * 100:.0f} % of the frames")
        return fused, in_view

    def view_b_point(self, hover_point, R_tip, hover_joints):
        """Where view B is: LOOK_SHIFT sideways from hover, toward the robot first (other directions if that one
        cannot be planned). Returns (point, plan from hover)."""
        n, face = self.top.normal, (self.top.center, self.top.normal)
        toward = -(hover_point - n * (n @ hover_point))
        toward = toward / max(np.linalg.norm(toward), 1e-9)
        side = np.cross(n, toward)
        last = None
        for direction in (toward, -toward, side, -side):
            point = hover_point + settings.LOOK_SHIFT * direction
            try:
                return point, self.mover.plan_joint_move("to view B", point, R_tip, hover_joints, face,
                                                         config.JOINT_SPEED)
            except RuntimeError as error:
                last = error
        raise RuntimeError(f"no view B {settings.LOOK_SHIFT * 1000:.0f} mm from hover could be planned: {last}")

    def find_all_screws(self, hover_point, R_tip, b_point):
        """Views A (hover) and B. Leaves the arm at hover. Sets self.found / self.screws / self.rises."""
        mover, face = self.mover, (self.top.center, self.top.normal)
        view_a, in_view = self.look("A", settings.LOOK_FRAMES, None, settings.EDGE_MARGIN)
        if not in_view:
            raise RuntimeError("the part's top is not fully in the camera image from the hover pose: screws near its "
                               "edge could be missed; not going on")
        mover.run(mover.plan_joint_move("to view B", b_point, R_tip, mover.current_joints(), face, config.JOINT_SPEED))
        self.pause()
        view_b, in_view = self.look("B", settings.LOOK_FRAMES, None, settings.EDGE_MARGIN)
        mover.run(mover.plan_joint_move("back to hover", hover_point, R_tip, mover.current_joints(), face,
                                        config.JOINT_SPEED))
        self.pause()
        if not in_view:
            raise RuntimeError("the part's top is not fully in the camera image from view B; not going on")
        screws, rejected = hd.match_views(view_a, view_b, self.top)
        for r in rejected:
            self.log.warn(f"not a screw: {r['why']}")
        if len(screws) > settings.MAX_SCREWS:
            raise RuntimeError(f"{len(screws)} screws found, more than {settings.MAX_SCREWS}: glare? not going on")
        hd.number_screws(screws, self.top)
        self.found, self.rejected = screws, rejected
        self.screws, self.rises = {}, {}
        for s in screws:
            self.screws[s["id"]], self.rises[s["id"]] = hd.drive_point(s, self.top)
        return screws

    def confirm_screws(self, part, screw_id):
        """Before each try (screw_cell's step 1): find the heads again from hover and fit the whole pattern's turn +
        shift (follow.py). Raises TryAgain if that is not possible."""
        before = dict(self.screws)
        seen, _ = self.look("again", settings.FOLLOW_FRAMES, self.outline_xy, settings.SEARCH_GROW)
        rays = [(h["cam"], h["point"]) for h in seen]
        new, motion, text, _ = self.camera.compute(_follow_job, before, dict(self.rises), rays, self.top, screw_id,
                                                   self.last_driven)
        self.screws = new
        self.outline_xy = motion.apply(self.outline_xy)
        p = new[screw_id]
        self.log.info(f"{text}; screw {screw_id} now at ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) m, "
                      f"{np.linalg.norm(p - before[screw_id]) * 1000:.1f} mm from the last look")
        self.publish_markers(self.order_now)

    order_now = ()

    # ---------------- Foxglove ----------------

    def publish_markers(self, order):
        """3D view (Foxglove, frame base_link): the top's outline, each screw (green = will be driven, orange = not),
        labelled S<id> #<turn in the order>."""
        stamp = self.mover.node.get_clock().now().to_msg()
        rank = {sid: k for k, sid in enumerate(order, start=1)}
        out = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        out.markers.append(clear)

        def marker(kind, mid, ns, rgba):
            m = Marker()
            m.header.frame_id, m.header.stamp = "base_link", stamp
            m.ns, m.id, m.type, m.action = ns, mid, kind, Marker.ADD
            m.pose.orientation.w = 1.0
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            return m

        line = marker(Marker.LINE_STRIP, 0, "outline", (0.2, 0.5, 1.0, 1.0))
        line.scale.x = 0.002
        xy = np.vstack([self.outline_xy, self.outline_xy[:1]])
        for p in self.top.from_plane(xy):
            line.points.append(_point(p))
        out.markers.append(line)
        for sid, p in sorted(self.screws.items()):
            color = (0.1, 0.9, 0.2, 1.0) if sid in rank else (1.0, 0.55, 0.0, 1.0)
            ball = marker(Marker.SPHERE, sid, "screws", color)
            ball.pose.position = _point(p)
            ball.scale.x = ball.scale.y = ball.scale.z = 0.0084
            text = marker(Marker.TEXT_VIEW_FACING, sid, "labels", (1.0, 1.0, 1.0, 1.0))
            text.pose.position = _point(p + 0.015 * self.top.normal)
            text.scale.z = 0.008
            text.text = f"S{sid} #{rank[sid]}" if sid in rank else f"S{sid} skip"
            out.markers += [ball, text]
        self.markers.publish(out)

    def publish_found_image(self, order, title):
        if "A" not in self.views:
            return
        image, shape, R, t = self.views["A"]
        jpeg = self.camera.compute(_screws_image_job, image, shape, self.camera.K, R, t, self.top, self.found, order,
                                   self.rejected, title)
        self.camera.publish_debug(jpeg)


def _all_in_image(points, shape, K, R, t, margin=10):
    p = (points - t) @ R
    u, v = K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2], K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]
    return bool(np.all((p[:, 2] > 0) & (u > margin) & (u < shape[1] - margin) & (v > margin) & (v < shape[0] - margin)))


def _point(p):
    return Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))


def print_summary(found, done, failed, not_tried, seed, order, seconds, finished):
    print("\n==================== RESULT ====================")
    if not finished:
        print("RUN DID NOT FINISH: the arm may not be at home.")
    print(f"{len(found)} screw(s) found; drive order {order} (seed {seed})")
    print(f"{len(done)}/{len(found)} screws tightened")
    for screw_id, why in failed:
        print(f"  screw {screw_id} NOT tightened: {why}")
    for screw_id, why in not_tried:
        print(f"  screw {screw_id} not tried: {why}")
    minutes, secs = divmod(int(round(seconds)), 60)
    print(f"Time: {minutes} min {secs} s")
    print("================================================")


def main():
    parser = argparse.ArgumentParser(description="Find a flat-topped part of any shape and tighten all its screws "
                                                 "in a random order.")
    parser.add_argument("--dry-run", action="store_true",
                        help="find the part from where the arm is (home) and plan the moves to hover and view B; "
                             "move nothing (the screws are only visible from hover)")
    parser.add_argument("--look-only", action="store_true",
                        help="move home, find the part, go to hover, find the screws (views A and B), plan every "
                             "screw, go home: never goes down to a screw")
    parser.add_argument("--no-tool", action="store_true",
                        help="everything up to 4 mm above each screw, then back up; the screwdriver never starts")
    parser.add_argument("--screws", type=int, default=None,
                        help="drive only the first N screws of the order (default: all; use 1 for a first test)")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed of the random order (printed every run; give it again to repeat an order)")
    parser.add_argument("--min-height", type=float, default=settings.MIN_TOP_HEIGHT,
                        help="the part's top is at least this high above the table, m")
    parser.add_argument("--max-height", type=float, default=settings.MAX_TOP_HEIGHT,
                        help="the part's top is at most this high above the table, m")
    parser.add_argument("--speed", type=float, default=config.JOINT_SPEED,
                        help="joint-space moves: fastest joint, rad/s (max 0.3)")
    parser.add_argument("--feed-speed", type=float, default=config.FEED_SPEED,
                        help="tip speed while screwing, m/s (max 0.005)")
    parser.add_argument("--approach-height", type=float, default=config.APPROACH_HEIGHT,
                        help="tip height above the head where the tool starts, m (0.003-0.02)")
    parser.add_argument("--pause", type=float, default=config.PAUSE_S,
                        help="seconds the arm holds between motions (0-10; the session stays open)")
    parser.add_argument("--max-travel", type=float, default=config.MAX_TRAVEL,
                        help="farthest the tip may feed down from there, m (0.005-0.03)")
    parser.add_argument("--align", action=argparse.BooleanOptionalAction, default=True,
                        help="watch each screw with the live tracker on the way down and centre the bit on it (ON by "
                             "default; screw_tracker must run, the launch file starts it); --no-align turns it off")
    parser.add_argument("--align-speed", type=float, default=0.003,
                        help="live alignment: max sideways speed, m/s (max 0.005)")
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    if not 0 < args.feed_speed <= 0.005:
        sys.exit("--feed-speed must be in (0, 0.005] m/s")
    if not 0.003 <= args.approach_height <= 0.02:
        sys.exit("--approach-height must be 0.003..0.02 m")
    if not 0.005 <= args.max_travel <= 0.03:
        sys.exit("--max-travel must be 0.005..0.03 m")
    if not 0 <= args.pause <= 10:
        sys.exit("--pause must be 0..10 s")
    if args.screws is not None and args.screws < 1:
        sys.exit("--screws must be at least 1")
    if not 0.01 <= args.min_height < args.max_height <= 0.4:
        sys.exit("need 0.01 <= --min-height < --max-height <= 0.4 m")
    if args.dry_run and args.look_only:
        sys.exit("--dry-run and --look-only: choose one")
    config.JOINT_SPEED = min(args.speed, 0.3)
    config.FEED_SPEED = args.feed_speed
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(100000)

    token = None if args.dry_run else robot_token()
    use_tool = not (args.dry_run or args.look_only or args.no_tool)
    driver = Screwdriver(tightening_host()) if use_tool else None
    watcher = ResultWatcher(driver.host) if use_tool else None

    rclpy.init()
    node = rclpy.create_node("screw_anything")
    log = node.get_logger()
    if watcher is not None:
        watcher.log = log
    mover = CellMover(node, token)
    found, order, done, failed, not_tried = [], [], [], [], []
    started, finished, looked = time.monotonic(), False, False
    vision = VisionProcess()
    try:
        vision.start()
        mover.spin_for(1.0)                      # fill the TF buffer
        mover.load_tool_frames()
        camera = AnythingCamera(mover, vision)
        camera.wait_ready()
        vision.wait_ready()                      # before the session: nothing streams yet
        cell = AnythingCell(node, mover, camera, driver, watcher)
        cell.approach_height, cell.max_travel, cell.pause_s = args.approach_height, args.max_travel, args.pause
        cell.min_top, cell.max_top = args.min_height, args.max_height
        if args.align and not (args.dry_run or args.look_only):
            from screw_tightening.live_align import LiveAlign      # not imported with --no-align
            cell.align = LiveAlign(node, min(args.align_speed, 0.005), log)
            cell.align.check_tracker(mover)                         # before the session: plain spinning

        # 1-3. home, part, hover
        mover.warm_up()                          # MoveIt clients must exist before the session opens
        if use_tool:
            watcher.start()                      # network call: BEFORE the session
        if not args.dry_run:
            mover.open_session(mover.current_joints())
            log.info("External-control session open; the arm is held where it is.")
        home_joints = cell.go_home(args.dry_run)
        top = cell.find_part()
        R_tip = cell.tip_orientation(top)
        hover_point = top.center + config.HOVER_HEIGHT * top.normal
        face = (top.center, top.normal)
        to_hover = mover.plan_joint_move("to hover", hover_point, R_tip, home_joints, face, config.JOINT_SPEED)
        b_point, to_b = cell.view_b_point(hover_point, R_tip, to_hover.end)
        mover.plan_joint_move("view B back to hover", hover_point, R_tip, to_b.end, face, config.JOINT_SPEED)
        if args.dry_run:
            mover.plan_home(config.HOME_JOINTS, to_hover.end, face, config.JOINT_SPEED)      # check only
            log.info("Dry run: the part was found and the moves to hover, view B and back home were planned and "
                     "checked; nothing moved. The screws can only be found from hover (--look-only).")
            return
        mover.run(to_hover)
        cell.pause()
        # the part again, from close up (same bit direction; a few mm of move to the better centre)
        top = cell.find_part(from_hover=True)
        hover_point = top.center + config.HOVER_HEIGHT * top.normal
        face = (top.center, top.normal)
        mover.run(mover.plan_joint_move("to the measured hover", hover_point, R_tip, mover.current_joints(), face,
                                        config.JOINT_SPEED))
        cell.pause()
        hover_joints = mover.current_joints()
        b_point, _ = cell.view_b_point(hover_point, R_tip, hover_joints)

        # 4. screws: views A and B, IDs, random order; plan everything
        found = cell.find_all_screws(hover_point, R_tip, b_point)
        looked = True
        too_high = [s for s in found if s["rise"] > settings.MAX_DRIVE_RISE]
        drivable = [s["id"] for s in found if s["rise"] <= settings.MAX_DRIVE_RISE]
        order = random.Random(seed).sample(drivable, len(drivable))
        for s in too_high:
            not_tried.append((s["id"], f"its head stands {s['rise'] * 1000:.0f} mm above the top (more than "
                                       f"{settings.MAX_DRIVE_RISE * 1000:.0f} mm: barely in its hole?)"))
        if args.screws is not None:
            not_tried += [(sid, f"--screws {args.screws}") for sid in order[args.screws:]]
            order = order[:args.screws]
        lines = [f"  screw {s['id']}: ({s['point'][0]:.3f}, {s['point'][1]:.3f}, {s['point'][2]:.3f}) m, head "
                 f"{s['rise'] * 1000:.1f} mm above the top, lines of sight {s['gap'] * 1000:.2f} mm apart, "
                 f"socket seen in {s['a']['socket'] * 100:.0f} % (A) / {s['b']['socket'] * 100:.0f} % (B) of frames"
                 for s in found]
        log.info(f"{len(found)} screw(s) found:\n" + "\n".join(lines)
                 + f"\n  random order (seed {seed}): {order}")
        cell.order_now = order
        cell.publish_markers(order)
        cell.publish_found_image(order, f"{len(found)} SCREWS, ORDER {order} (seed {seed})")
        if not found:
            log.warn("No screws found on the part. Going home.")
        for sid in order:
            cell.check_screw(SimpleNamespace(id=sid, point=cell.screws[sid]), top, R_tip, hover_joints, hover_point)
        mover.plan_home(config.HOME_JOINTS, hover_joints, face, config.JOINT_SPEED)    # check only
        to_drive = order
        if args.look_only:
            log.info("--look-only: every screw was planned and checked; going home without going down.")
            not_tried = [(sid, "--look-only") for sid in order] + not_tried
            to_drive = []

        # 5. each screw (screw_cell's steps; "find again" = follow.py)
        for k, screw_id in enumerate(to_drive, start=1):
            log.info(f"===== screw {screw_id} ({k}/{len(to_drive)}) =====")
            tightened, why = cell.drive_screw(screw_id, top, R_tip, hover_point, just_found=(k == 1))
            if tightened:
                done.append(screw_id)
            else:
                failed.append((screw_id, why))
            log.info(f"screw {screw_id}: {'tightened, ' if tightened else 'NOT tightened: '}{why}")

        # 6. home
        mover.run(mover.plan_home(config.HOME_JOINTS, mover.current_joints(), face, config.JOINT_SPEED))
        cell.pause()
        finished = True
    except KeyboardInterrupt:
        log.info("Interrupted by user")
    except RuntimeError as error:
        log.error(str(error))
    finally:
        mover.close_session("finished" if finished else "script ended")   # no-op if no session is open
        vision.close()
        if watcher is not None:
            watcher.close()
        mover.close()
        node.destroy_node()
        rclpy.shutdown()
        if looked:
            print_summary(found, done, failed, not_tried, seed, order, time.monotonic() - started, finished)
        elif not args.dry_run and not finished:
            print("\nRUN DID NOT FINISH (before the screws were found): the arm may not be at home.")


if __name__ == "__main__":
    main()
