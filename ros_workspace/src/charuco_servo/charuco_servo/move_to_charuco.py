#!/usr/bin/env python3
"""
Move the arm so the screwdriver tip is 50 mm above the ChArUco board center
(the goal `center_pose` from charuco_goal_publisher), using MoveIt.

  ros2 run charuco_servo move_to_charuco --dry-run     # plan and print, do not move
  ros2 run charuco_servo move_to_charuco               # plan, ask, then move

Needs running: robot drivers + robot_state_publisher, move_group, ZED,
static_tf_transform, charuco_detector, charuco_goal_publisher.

Steps
 1. Hold still and average several fresh board detections of `center_pose` in
    base_link. Abort if they disagree (board or arm moving, bad detection).
 2. Spin the goal about the bit axis so the wrist turns as little as possible.
 3. Convert the tool0_ctrl goal to a URDF tool0 goal. MoveIt plans with the URDF,
    which differs from the controller's kinematics by a few mm (measured ~5 mm);
    using the offset measured right now cancels most of that.
 4. Two moves, planned without letting the arm change configuration, then streamed
    at 200 Hz through the RO1 external-control interface (as straight_line/move_to_pose):
       a. approach pose `--approach` m (default 0.10) up the bit axis: MoveIt IK seeded
          with the current joints, each joint unwrapped to the nearest equivalent angle,
          then a straight line in joint space. Refused if any joint turns > 120 deg.
       b. descent to the goal: straight line in 2 mm steps, MoveIt IK at every step seeded
          with the previous step's joints (unwrapped to them). No step > 3 deg, no joint
          > 45 deg over the descent; a jump is reported with where it happens.
    (A plain MoveIt pose goal may pick any IK branch, e.g. a joint +360 deg: dangerous.)
 5. Path check on both moves: MoveIt's model has no screwdriver or camera, so the
    script asks MoveIt for the flange pose along each path (/compute_fk) and checks
    that the bit tip, camera and driver body stay above the board plane.
 6. Report where the tip ended up compared with the goal.

The goal is frozen at step 1; the board is not tracked while moving.
"""
import argparse
import bisect
import threading
import json
import math
import os
import sys
import time
import urllib.request

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from geometry_msgs.msg import Pose
from moveit_msgs.msg import RobotState
from moveit_msgs.srv import GetPositionFK, GetPositionIK
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener

from charuco_servo.charuco_pose import (make_T, average_transforms, plan_goal, rot_angle, quat_to_rot,
                                      rot_to_quat)

ROBOT_URL = os.environ.get("SB_ROBOT_URL", "http://10.42.0.81:3000")
# Robot id. Set it for your own arm:  export SB_BOT_ID=bot_xxxxxxxxxxxxxxxx
# (it is the prefix of the controller topics, /<bot id>/ro1/hardware/...)
BOT_ID = os.environ.get("SB_BOT_ID", "bot_set_SB_BOT_ID")

BASE_FRAME = "base_link"
EE_LINK = "tool0"             # what MoveIt plans for (URDF)
CTRL_FRAME = "tool0_ctrl"     # what the controller reports; our goal frames use this
TARGET_FRAME = "screwdriver_frame"
CAMERA_FRAME = "camera_1_left_camera_frame_optical"
BOARD_FRAME = "charuco_board"
PLANNING_GROUP = "arm"
JOINT_NAMES = [f"joint{i}" for i in range(6)]

APPROACH_SPEED = 0.2          # rad/s, fastest joint
DESCENT_SPEED = 0.05          # rad/s, fastest joint (slow near the board)
MAX_ACCEL = 0.3               # rad/s^2
APPROACH_TIP_SPEED = 0.05     # m/s, average bit-tip speed cap, approach
DESCENT_TIP_SPEED = 0.02      # m/s, average bit-tip speed cap, descent toward the board
MAX_JOINT_CHANGE = math.radians(120.0)          # any joint, approach move
MAX_DESCENT_JOINT_CHANGE = math.radians(45.0)   # any joint, straight descent
CART_STEP = 0.002             # m between Cartesian waypoints
MAX_CART_JUMP = math.radians(3.0)               # any joint between two waypoints
PERIOD_S = 1.0 / 200.0
HOLD_S = 0.5
MAX_TRACKING_ERROR = 0.15
MAX_FEEDBACK_AGE_S = 0.3
FEEDBACK_TIMEOUT_S = 20.0

MAX_POS_SPREAD = 0.003        # m, detections must agree this well
MAX_ANG_SPREAD = math.radians(1.0)
MAX_BOARD_TILT = math.radians(20.0)   # board must face up (lies on the table)
MAX_REACH = 1.2               # m from base_link origin (Core reach is 1.3 m)

# End-effector points to keep off the table, in tool0_ctrl (flange) frame, from the CAD
# (atlas_camera_assembly STL, flange face = STL z -10.1 mm). Not in MoveIt's model.
EE_POINTS = {
    "bit tip":            (-0.0735, 0.000, 0.1453),
    "driver output end":  (-0.0735, 0.000, 0.0523),
    "camera front -x-y":  (-0.145, -0.065, 0.032),
    "camera front +x-y":  (-0.054, -0.065, 0.032),
    "camera front -x+y":  (-0.145, -0.033, 0.032),
    "camera front +x+y":  (-0.054, -0.033, 0.032),
    "mount plate +x":     (0.037, 0.000, 0.010),
    "mount plate -x":     (-0.125, 0.000, 0.010),
    "driver motor end":   (-0.0735, 0.000, -0.270),
}
MIN_CLEARANCE = 0.030         # m, any end-effector point above the board/table plane
TIP_DIP_ALLOWANCE = 0.010     # m, tip may not go below its lowest endpoint by more
FK_SAMPLES = 40               # path points checked per move


def robot_token():
    token = os.environ.get("SB_ROBOT_TOKEN")
    if token:
        return token
    try:   # reuse the token from the course's move_to_pose script
        from straight_line import move_to_pose
        token = move_to_pose.ROBOT_TOKEN
    except Exception:
        token = None
    if not token:
        sys.exit("No robot API token: export SB_ROBOT_TOKEN=... (never write it into a file)")
    return token


def api(path, body, token):
    request = urllib.request.Request(
        f"{ROBOT_URL}/api/v1/{path}", data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {token}", "robot_kind": "live",
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def joint_state(positions):
    msg = JointState()
    msg.name = list(JOINT_NAMES)
    msg.position = [float(p) for p in positions]
    return msg


def to_pose(T):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = map(float, T[:3, 3])
    q = rot_to_quat(T[:3, :3])
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, q)
    return pose


def tf_matrix(buffer, parent, child, when=None, timeout=0.5):
    tf = buffer.lookup_transform(parent, child, when if when is not None else Time(),
                                 timeout=Duration(seconds=timeout))
    t, r = tf.transform.translation, tf.transform.rotation
    return make_T([t.x, t.y, t.z], [r.x, r.y, r.z, r.w]), tf.header.stamp


# ---------------- joint-path helpers ----------------

def unwrap_to(q, seed):
    """Each joint moved by multiples of 2*pi to the angle closest to the seed."""
    return [s0 + math.atan2(math.sin(a - s0), math.cos(a - s0)) for a, s0 in zip(q, seed)]


def joint_line(q0, q1, step=0.01):
    """Straight line in joint space, points no more than `step` rad apart."""
    n = max(2, int(math.ceil(max(abs(b - a) for a, b in zip(q0, q1)) / step)) + 1)
    return [[a + f * (b - a) for a, b in zip(q0, q1)] for f in np.linspace(0.0, 1.0, n)]


def retime(positions, vmax, amax):
    """Trapezoidal timing along the path (fastest joint <= vmax, <= amax). Drops repeats."""
    pts = [list(positions[0])]
    for q in positions[1:]:
        if max(abs(b - a) for a, b in zip(pts[-1], q)) > 1e-9:
            pts.append(list(q))
    if len(pts) == 1:
        return [0.0, 0.1], [pts[0], pts[0]]
    seg = [max(abs(b - a) for a, b in zip(p, q)) for p, q in zip(pts, pts[1:])]
    s_at = np.concatenate([[0.0], np.cumsum(seg)])
    L = s_at[-1]
    ta = vmax / amax
    if L < vmax * ta:                       # never reaches full speed
        ta = math.sqrt(L / amax)
        vpk = amax * ta
        T = 2 * ta
    else:
        vpk = vmax
        T = L / vmax + ta
    s_acc = 0.5 * amax * ta * ta
    times = []
    for s in s_at:
        if s <= s_acc:
            t = math.sqrt(2 * s / amax)
        elif s <= L - s_acc:
            t = ta + (s - s_acc) / vpk
        else:
            t = T - math.sqrt(max(0.0, 2 * (L - s) / amax))
        times.append(float(t))
    return times, pts


def max_change(positions):
    q0 = positions[0]
    return max(max(abs(b - a) for a, b in zip(q0, q)) for q in positions)


def interp_pose(T0, T1, f):
    """Pose a fraction f from T0 to T1: straight-line position, slerped rotation."""
    q0, q1 = rot_to_quat(T0[:3, :3]), rot_to_quat(T1[:3, :3])
    if q0 @ q1 < 0:
        q1 = -q1
    d = float(np.clip(q0 @ q1, -1.0, 1.0))
    th = math.acos(d)
    q = q0 if th < 1e-9 else (math.sin((1 - f) * th) * q0 + math.sin(f * th) * q1) / math.sin(th)
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(q / np.linalg.norm(q))
    T[:3, 3] = (1 - f) * T0[:3, 3] + f * T1[:3, 3]
    return T


def joints_at(times, positions, t):
    if t <= times[0]:
        return positions[0]
    if t >= times[-1]:
        return positions[-1]
    i = bisect.bisect_right(times, t) - 1
    f = (t - times[i]) / (times[i + 1] - times[i])
    return [a + f * (b - a) for a, b in zip(positions[i], positions[i + 1])]


# ---------------- the node ----------------

class Mover:
    def __init__(self, node, token):
        self.node, self.token, self.log = node, token, node.get_logger()
        self.latest = {}
        node.create_subscription(JointState, f"/{BOT_ID}/ro1/hardware/joint_state",
                                 self._remember("hardware"), qos_profile_sensor_data)
        node.create_subscription(JointState, f"/{BOT_ID}/external/robot_joints",
                                 self._remember("feedback"), qos_profile_sensor_data)
        self.publisher = node.create_publisher(JointState, f"/{BOT_ID}/external/joints", 20)
        # TF gets its own node, spun in a background thread, so lookups that wait
        # for data work while this node is spun by hand below.
        self.tf_node = rclpy.create_node("move_to_charuco_tf")
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self.tf_node)
        self.tf_exec = SingleThreadedExecutor()
        self.tf_exec.add_node(self.tf_node)
        threading.Thread(target=self._spin_tf, daemon=True).start()
        self.clients = {}
        self.session = False
        self.target = None

    def _spin_tf(self):
        try:
            self.tf_exec.spin()
        except (ExternalShutdownException, Exception):
            pass   # normal at shutdown

    def close(self):
        self.tf_exec.shutdown()
        self.tf_node.destroy_node()

    def call(self, srv_type, name, req, timeout=5.0):
        if name not in self.clients:
            self.clients[name] = self.node.create_client(srv_type, name)
            if not self.clients[name].wait_for_service(timeout_sec=5.0):
                raise RuntimeError(f"MoveIt {name} not available (is move_group running?)")
        fut = self.clients[name].call_async(req)
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=timeout)
        res = fut.result()
        if res is None:
            raise RuntimeError(f"{name} did not answer")
        return res

    def ik(self, T_tool0, seed):
        """IK for tool0 seeded with `seed`; joints unwrapped to the nearest angle to the seed."""
        req = GetPositionIK.Request()
        r = req.ik_request
        r.group_name = PLANNING_GROUP
        r.robot_state = RobotState()
        r.robot_state.joint_state = joint_state(seed)
        r.avoid_collisions = False
        r.ik_link_name = EE_LINK
        r.pose_stamped.header.frame_id = BASE_FRAME
        r.pose_stamped.pose = to_pose(T_tool0)
        r.timeout.sec = 1
        res = self.call(GetPositionIK, "/compute_ik", req)
        if res.error_code.val != 1:
            raise RuntimeError(f"MoveIt IK found no solution (error_code={res.error_code.val}); "
                               "goal out of reach?")
        names = list(res.solution.joint_state.name)
        q = [res.solution.joint_state.position[names.index(n)] for n in JOINT_NAMES]
        return unwrap_to(q, seed)

    def cartesian(self, start, T_tool0):
        """Straight-line tool0 path from joints `start` to pose T_tool0: IK every CART_STEP,
        each seeded with (and unwrapped to) the previous step's joints."""
        T0 = self.fk_tool0([start])[0]
        length = float(np.linalg.norm(T_tool0[:3, 3] - T0[:3, 3]))
        n = max(2, int(math.ceil(length / CART_STEP)) + 1)
        positions = [list(start)]
        for k, f in enumerate(np.linspace(0.0, 1.0, n)[1:], start=1):
            q = self.ik(interp_pose(T0, T_tool0, f), positions[-1])
            steps = [abs(b - a) for a, b in zip(positions[-1], q)]
            j = int(np.argmax(steps))
            if steps[j] > MAX_CART_JUMP:
                raise RuntimeError(
                    f"straight descent: {JOINT_NAMES[j]} jumps {math.degrees(steps[j]):.1f} deg "
                    f"at step {k}/{n - 1} ({f * length * 1000:.0f} mm along the line); joints "
                    f"before: {[round(math.degrees(v)) for v in positions[-1]]} deg. "
                    "Near a singularity or a joint limit? Not moving.")
            positions.append(q)
        return positions

    def _remember(self, key):
        return lambda msg: self.latest.update({key: (list(msg.position[:6]), time.monotonic())})

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while (remaining := end - time.monotonic()) > 0:
            rclpy.spin_once(self.node, timeout_sec=min(remaining, 0.05))

    def current_joints(self):
        self.latest.pop("hardware", None)
        give_up = time.monotonic() + 5.0
        while "hardware" not in self.latest:
            if time.monotonic() > give_up:
                raise RuntimeError("no joint_state from the arm")
            rclpy.spin_once(self.node, timeout_sec=0.1)
        return self.latest["hardware"][0]

    def sample_goal(self, n, timeout=15.0):
        """Average `n` fresh detections of center_pose_target in base_link."""
        samples, boards, last_stamp = [], [], None
        give_up = time.monotonic() + timeout
        while len(samples) < n:
            if time.monotonic() > give_up:
                raise RuntimeError(f"only {len(samples)}/{n} board detections in {timeout:.0f} s "
                                   "(is the board in view and charuco_detector running?)")
            self.spin_for(0.05)
            try:
                _, stamp = tf_matrix(self.buffer, CAMERA_FRAME, BOARD_FRAME, timeout=0.05)
            except Exception:
                continue
            key = (stamp.sec, stamp.nanosec)
            age = self.node.get_clock().now().nanoseconds * 1e-9 - (stamp.sec + stamp.nanosec * 1e-9)
            if key == last_stamp or age > 0.5:
                continue
            last_stamp = key
            try:   # the chain at the moment the image was taken
                T, _ = tf_matrix(self.buffer, BASE_FRAME, "center_pose_target",
                                 when=Time.from_msg(stamp), timeout=0.3)
                Tb, _ = tf_matrix(self.buffer, BASE_FRAME, BOARD_FRAME,
                                  when=Time.from_msg(stamp), timeout=0.3)
            except Exception as e:
                self.log.warn(f"lookup at image time failed: {e}", throttle_duration_sec=2.0)
                continue
            samples.append(T)
            boards.append(Tb)
        T, pos_spread, ang_spread = average_transforms(samples)
        self.board = average_transforms(boards)[0]
        self.log.info(f"{n} detections agree within {pos_spread * 1000:.1f} mm, "
                      f"{math.degrees(ang_spread):.2f} deg")
        if pos_spread > MAX_POS_SPREAD or ang_spread > MAX_ANG_SPREAD:
            raise RuntimeError("board detections disagree; hold the arm and board still, "
                               "check lighting and focus")
        return T

    # ---- external-control streaming ----
    # A session can be opened once (open_session) and kept for several moves: execute() then
    # just streams the next plan with no stop/start in between. Without an open session,
    # execute() opens and closes its own, as before.

    def _publish(self, q):
        msg = joint_state(q)
        msg.header.stamp = self.node.get_clock().now().to_msg()
        self.publisher.publish(msg)

    def _sleep_until(self, deadline):
        while (remaining := deadline - time.monotonic()) > 0:
            rclpy.spin_once(self.node, timeout_sec=remaining)

    def open_session(self, q0):
        """Start external control and hold the arm at joints `q0` until feedback arrives."""
        self.latest.pop("feedback", None)
        api("external-control/start", {"controlledBy": "rosHumble", "streamType": "joints"},
            self.token)
        self.session = True
        self.target = list(q0)
        tick = time.monotonic()
        give_up = tick + FEEDBACK_TIMEOUT_S
        while "feedback" not in self.latest:
            if time.monotonic() > give_up:
                raise RuntimeError("no joint feedback from the arm")
            self._publish(self.target)
            tick += PERIOD_S
            self._sleep_until(tick)

    def close_session(self, reason="done"):
        if not self.session:
            return
        self.session = False
        try:
            api("external-control/stop", {}, self.token)
        except Exception as error:
            self.log.warn(f"Error stopping external-control session: {error}")
        self.log.info(f"External-control session stopped: {reason}")

    def _stream(self, times, positions, lead, tail):
        tick = time.monotonic()
        motion_start = tick
        while (elapsed := time.monotonic() - motion_start) < times[-1] + lead + tail:
            measured, received = self.latest["feedback"]
            error = max(abs(m - t) for m, t in zip(measured, self.target))
            if error > MAX_TRACKING_ERROR:
                raise RuntimeError(f"arm is {error:.3f} rad away from its target")
            if time.monotonic() - received > MAX_FEEDBACK_AGE_S:
                raise RuntimeError("joint feedback from the arm stopped")
            self.target = joints_at(times, positions, elapsed - lead)
            self._publish(self.target)
            tick += PERIOD_S
            self._sleep_until(tick)

    def hold_during(self, fn):
        """Call fn() in a thread while the open session keeps streaming the current target."""
        out = {}

        def work():
            try:
                out["value"] = fn()
            except BaseException as e:
                out["error"] = e

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        tick = time.monotonic()
        while thread.is_alive():
            self._publish(self.target)
            tick += PERIOD_S
            self._sleep_until(tick)
        if "error" in out:
            raise out["error"]
        return out.get("value")

    def execute(self, times, positions):
        """Stream a planned joint path at 200 Hz (same loop as straight_line/move_to_pose)."""
        if self.session:      # chained move: no start/stop, no long settle
            self._stream(times, positions, lead=0.0, tail=0.1)
            return
        reason = "arm reached the target pose"
        ok = False
        try:
            self.open_session(positions[0])
            self._stream(times, positions, lead=HOLD_S, tail=HOLD_S)
            ok = True
        except KeyboardInterrupt:
            reason = "interrupted by user"
        except RuntimeError as error:
            reason = str(error)
        finally:
            self.close_session(reason)
        if not ok:
            raise RuntimeError(reason)

    def plan_approach(self, T_tool0, start, speed):
        q_goal = self.ik(T_tool0, start)
        change = max(abs(b - a) for a, b in zip(start, q_goal))
        self.log.info("[approach] IK joint change: " + ", ".join(
            f"{math.degrees(b - a):+.0f}" for a, b in zip(start, q_goal)) + " deg")
        if change > MAX_JOINT_CHANGE:
            raise RuntimeError(f"[approach] a joint would turn {math.degrees(change):.0f} deg "
                               f"(limit {math.degrees(MAX_JOINT_CHANGE):.0f}); not moving. "
                               "Start from a pose closer to the board, wrist roughly as at the goal.")
        times, positions = retime(joint_line(start, q_goal), speed, MAX_ACCEL)
        self.log.info(f"[approach] {len(positions)} points, {times[-1]:.1f} s, "
                      f"largest joint change {math.degrees(change):.0f} deg")
        return times, positions

    def plan_descent(self, T_tool0, start, speed):
        positions = self.cartesian(start, T_tool0)
        change = max_change(positions)
        if change > MAX_DESCENT_JOINT_CHANGE:
            raise RuntimeError(f"[goal] straight descent turns a joint {math.degrees(change):.0f} "
                               f"deg (limit {math.degrees(MAX_DESCENT_JOINT_CHANGE):.0f}); not moving")
        times, positions = retime(positions, speed, MAX_ACCEL)
        self.log.info(f"[goal] straight line, {len(positions)} points, {times[-1]:.1f} s, "
                      f"largest joint change {math.degrees(change):.0f} deg")
        return times, positions

    def fk_tool0(self, joint_list):
        """tool0 poses (base_link) for a list of joint vectors, from MoveIt's /compute_fk."""
        out = []
        for q in joint_list:
            req = GetPositionFK.Request()
            req.header.frame_id = BASE_FRAME
            req.fk_link_names = [EE_LINK]
            req.robot_state = RobotState()
            req.robot_state.joint_state = joint_state(q)
            # 9 Dec 2026: tcp_tap_test twice stopped with "/compute_fk did not answer" right after a skipped tap,
            # leaving the arm hovering 20 mm over the board. move_group answered fine afterwards, so retry the
            # (read-only) query a few times with a longer wait before giving up.
            for attempt in range(3):
                try:
                    res = self.call(GetPositionFK, "/compute_fk", req, timeout=2.0 if attempt == 0 else 5.0)
                    break
                except RuntimeError as e:
                    if "did not answer" not in str(e) or attempt == 2:
                        raise
                    self.node.get_logger().warn(f"/compute_fk did not answer (try {attempt + 1}/3); retrying")
            if res.error_code.val != 1 or not res.pose_stamped:
                raise RuntimeError("compute_fk failed; cannot check the path")
            p = res.pose_stamped[0].pose
            out.append(make_T([p.position.x, p.position.y, p.position.z],
                              [p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]))
        return out

    def check_path(self, name, positions, T_ctrl_tool0, plane_point, plane_up):
        """Refuse a path that brings any end-effector point too close to the table."""
        idx = sorted(set(np.linspace(0, len(positions) - 1, min(FK_SAMPLES, len(positions)))
                         .round().astype(int).tolist()))
        poses = self.fk_tool0([positions[i] for i in idx])
        T_tool0_ctrl = np.linalg.inv(T_ctrl_tool0)
        pts = np.array(list(EE_POINTS.values()) + [(0, 0, 0)])[:, :3]
        heights = np.array([[(T @ T_tool0_ctrl @ np.r_[p, 1])[:3] - plane_point for p in pts]
                            for T in poses]) @ plane_up          # [waypoint, point]
        names = list(EE_POINTS) + ["flange"]
        lowest = np.unravel_index(np.argmin(heights), heights.shape)
        tip = heights[:, 0]
        self.log.info(f"[{name}] path check: lowest point {heights[lowest] * 1000:.0f} mm above "
                      f"the board ({names[lowest[1]]}), tip {tip.min() * 1000:.0f}-"
                      f"{tip.max() * 1000:.0f} mm")
        if heights[lowest] < MIN_CLEARANCE:
            raise RuntimeError(f"[{name}] path brings the {names[lowest[1]]} to "
                               f"{heights[lowest] * 1000:.0f} mm above the board "
                               f"(minimum {MIN_CLEARANCE * 1000:.0f} mm); not moving")
        if tip.min() < min(tip[0], tip[-1]) - TIP_DIP_ALLOWANCE:
            raise RuntimeError(f"[{name}] path dips the tip to {tip.min() * 1000:.0f} mm, below "
                               f"both ends ({tip[0] * 1000:.0f}, {tip[-1] * 1000:.0f} mm); "
                               "not moving. Start from a higher pose.")
        tip_xyz = np.array([(T @ T_tool0_ctrl @ np.r_[pts[0], 1])[:3] for T in poses])
        return float(np.sum(np.linalg.norm(np.diff(tip_xyz, axis=0), axis=1)))

    def run_stage(self, name, times, positions):
        now = self.target if self.session else self.current_joints()   # no waiting mid-session
        offset = max(abs(a - b) for a, b in zip(positions[0], now))
        if offset > 0.02:
            raise RuntimeError(f"[{name}] arm is {offset:.3f} rad from where this plan starts")
        self.log.info(f"[{name}] moving...")
        self.execute(times, positions)
        if not self.session:
            self.spin_for(0.5)


def fmt(T):
    return f"({T[0, 3]:.3f}, {T[1, 3]:.3f}, {T[2, 3]:.3f}) m"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--approach", type=float, default=0.0,
                        help="m above the goal (along the bit axis) to stop at first; "
                             "0 (default) = one continuous move to the goal")
    parser.add_argument("--samples", type=int, default=10, help="board detections to average")
    parser.add_argument("--speed", type=float, default=APPROACH_SPEED,
                        help="approach: fastest joint speed, rad/s (max 0.3)")
    parser.add_argument("--descent-speed", type=float, default=DESCENT_SPEED,
                        help="descent: fastest joint speed, rad/s (max 0.1)")
    parser.add_argument("--keep-board-yaw", action="store_true",
                        help="align with the board's x axis instead of turning the wrist least")
    parser.add_argument("--dry-run", action="store_true", help="plan and print, do not move")
    parser.add_argument("--yes", action="store_true", help="(no effect: it no longer asks before moving)")
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])

    args.speed = min(args.speed, 0.3)
    args.descent_speed = min(args.descent_speed, 0.1)
    token = None if args.dry_run else robot_token()
    rclpy.init()
    node = rclpy.create_node("move_to_charuco")
    log = node.get_logger()
    mover = Mover(node, token)
    try:
        mover.spin_for(1.0)   # fill the TF buffer

        # 1. Goal from averaged detections (arm and board must be still)
        T_target_goal = mover.sample_goal(args.samples)
        board_up = -T_target_goal[:3, 2]
        tilt = math.acos(np.clip(board_up[2], -1, 1))
        if tilt > MAX_BOARD_TILT:
            raise RuntimeError(f"board normal is {math.degrees(tilt):.0f} deg from vertical; "
                               "expected the board flat on the table")

        # 2. End-effector goal (tool0_ctrl), spun to turn the wrist least
        T_ctrl_target, _ = tf_matrix(mover.buffer, CTRL_FRAME, TARGET_FRAME)
        T_base_ctrl_now, _ = tf_matrix(mover.buffer, BASE_FRAME, CTRL_FRAME)
        goals = plan_goal(T_target_goal, T_ctrl_target, T_base_ctrl_now,
                          approach=args.approach, keep_yaw=args.keep_board_yaw)

        # 3. tool0_ctrl -> URDF tool0 (MoveIt's link), offset measured now
        T_ctrl_tool0, _ = tf_matrix(mover.buffer, CTRL_FRAME, EE_LINK)
        fk_gap = np.linalg.norm(T_ctrl_tool0[:3, 3]) * 1000
        targets = [("approach", goals["pre"] @ T_ctrl_tool0)] if args.approach > 0 else []
        targets.append(("goal", goals["goal"] @ T_ctrl_tool0))
        for name, T in targets:
            if np.linalg.norm(T[:3, 3]) > MAX_REACH:
                raise RuntimeError(f"{name} pose {fmt(T)} is beyond {MAX_REACH} m reach")

        log.info(
            f"\n  tip goal (base_link):      {fmt(goals['target_goal'])}"
            f"\n  tool0_ctrl goal:           {fmt(goals['goal'])}"
            f"\n  wrist spin vs board x:     {math.degrees(goals['psi']):.0f} deg"
            f"\n  board tilt:                {math.degrees(tilt):.1f} deg"
            f"\n  URDF vs controller tool0:  {fk_gap:.1f} mm (corrected)"
            f"\n  moves: " + " -> ".join(n for n, _ in targets))

        # 4. Plan every stage before moving; each starts where the previous one ends
        plans, start = [], mover.current_joints()
        plane_point, plane_up = mover.board[:3, 3], mover.board[:3, 2]   # board z = up
        direct = len(targets) == 1          # no approach stage: one joint-space move to the goal
        for name, T in targets:
            if name == "approach" or direct:
                times, positions = mover.plan_approach(T, start, args.speed)
            else:
                times, positions = mover.plan_descent(T, start, args.descent_speed)
            tip_len = mover.check_path(name, positions, T_ctrl_tool0, plane_point, plane_up)
            cap = APPROACH_TIP_SPEED if (name == "approach" or direct) else DESCENT_TIP_SPEED
            if times[-1] < tip_len / cap:            # slow down so the tip stays under the cap
                k = (tip_len / cap) / times[-1]
                times = [t * k for t in times]
            log.info(f"[{name}] tip travels {tip_len * 1000:.0f} mm in {times[-1]:.1f} s "
                     f"(avg {tip_len / times[-1] * 1000:.0f} mm/s)")
            plans.append((name, times, positions))
            start = positions[-1]
        if args.dry_run:
            log.info("Dry run: planned only, nothing moved.")
            return
        for name, times, positions in plans:
            mover.run_stage(name, times, positions)
        mover.spin_for(0.5)

        # 5. Where did the tip end up (controller kinematics)?
        T_tip_now, _ = tf_matrix(mover.buffer, BASE_FRAME, TARGET_FRAME)
        err = (T_tip_now[:3, 3] - goals["target_goal"][:3, 3]) * 1000
        ang = math.degrees(rot_angle(T_tip_now[:3, :3], goals["target_goal"][:3, :3]))
        log.info(f"Done. Tip vs goal: ({err[0]:.1f}, {err[1]:.1f}, {err[2]:.1f}) mm, "
                 f"{ang:.2f} deg. (This checks the arm, not the calibration: "
                 f"look at the bit over the board center.)")
    except KeyboardInterrupt:
        log.info("Interrupted by user")
    except RuntimeError as error:
        log.error(str(error))
    finally:
        mover.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()