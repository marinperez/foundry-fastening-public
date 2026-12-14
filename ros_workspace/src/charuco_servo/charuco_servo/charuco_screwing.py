#!/usr/bin/env python3
"""
Proof of concept for screwing: move the bit tip above the ChArUco board center, start the
Atlas Copco screwdriver, feed the bit straight down while it turns, then stop it.

  ros2 run charuco_servo charuco_screwing --dry-run     # plan and print, do not move
  ros2 run charuco_servo charuco_screwing               # move, screw, stop

Needs running: robot drivers, move_group, ZED, static_tf_transform, charuco_detector
(the launch file does all of these). charuco_goal_publisher is NOT needed: the goals are
computed here from the `charuco_board` frame. Needs SB_ROBOT_TOKEN unless --dry-run.

Steps
 1. Average fresh detections of the board in base_link (as move_to_charuco).
 2. Plan both moves before moving anything, with move_to_charuco's planners and path check:
      a. joint-space move to the start pose: tip `--start-height` (0.10 m) above the board
         center, bit pointing straight down, wrist turned the least.
      b. straight vertical descent of the tip to `--end-height` (0.05 m) above the center,
         at `--feed-speed` m/s.
 3. Move to the start pose. Stop.
 4. Start the screwdriver (Open Protocol over the network, as robot_starter/run_tightening.py:
    enable tool, remote start pulse), run the descent, then disable the tool (MID 0042).
    The tool is also disabled if anything fails or on Ctrl-C.
 5. Right after the descent the tool is disabled, then the arm retracts: straight vertical
    back up to `--start-height` above the center (`--retract-speed`), then a joint-space move
    to the home joint angles (`--home-speed`), both faster than the approach. Both are planned
    and path-checked before anything moves. `--no-home` stops after the vertical retraction,
    `--no-retract` skips both.
 6. Print the tip-vs-goal error and the tool's last tightening result.

Direction: the Power Focus runs its tightening program, so the tool turns whichever way
that program is set (normally clockwise = tightening). This script cannot change it.
The tool is NOT used to pull the screw in: the arm feeds at --feed-speed, which should
match the screw pitch times the tool's speed or the bit will push or lift.

The goal is frozen at step 1; the board is not tracked while moving.
"""
import argparse
import math
import os
import socket
import sys
import time

import numpy as np
import rclpy
from rclpy.time import Time

from charuco_servo.charuco_pose import average_transforms, plan_goal, rot_angle
from charuco_servo.move_to_charuco import (
    MAX_ACCEL, unwrap_to, joint_line, retime,
    APPROACH_SPEED, APPROACH_TIP_SPEED, BASE_FRAME, BOARD_FRAME, CAMERA_FRAME, CTRL_FRAME,
    DESCENT_SPEED, EE_LINK, MAX_ANG_SPREAD, MAX_BOARD_TILT, MAX_POS_SPREAD, MAX_REACH,
    TARGET_FRAME, Mover, fmt, robot_token, tf_matrix)

OPEN_PROTOCOL_PORT = 4545
HEADER_LENGTH = 20
REMOTE_START_PULSE = "007"     # digital input function 7: "Remote start pulse"
DEFAULT_FEED_SPEED = 0.01      # m/s, tip speed during the descent: 50 mm in 5 s
MAX_FEED_SPEED = 0.02
DEFAULT_RETRACT_SPEED = 0.15   # rad/s, fastest joint, straight vertical retraction (descent is 0.05)
DEFAULT_HOME_SPEED = 0.4       # rad/s, fastest joint, joint-space move to home (approach is 0.2)
MAX_RETRACT_SPEED = 0.3
DEFAULT_PAUSE = 3.0            # s between movements
MAX_HOME_SPEED = 0.6
MAX_HOME_JOINT_CHANGE = math.radians(200.0)
# Home pose (joint angles, rad), from the robot's own saved home position.
HOME_JOINTS = [1.7712204456329346, 0.5480116605758667, -2.2552692890167236,
               0.10982044041156769, 1.5544768571853638, 3.430391550064087]


# ---------------- screwdriver (Atlas Copco Power Focus, Open Protocol) ----------------

class Screwdriver:
    def __init__(self, host):
        self.host = host

    def _exchange(self, connection, mid, revision="001", data=""):
        header = f"{HEADER_LENGTH + len(data):04d}{mid}{revision}".ljust(HEADER_LENGTH)
        connection.sendall((header + data).encode() + b"\x00")
        reply = b""
        while not reply.endswith(b"\x00"):
            chunk = connection.recv(4096)
            if not chunk:
                break
            reply += chunk
        return reply.decode(errors="replace").rstrip("\x00")

    def _session(self, steps):
        """Open a session, send (label, mid, data) steps, each must be acked (MID 0005)."""
        with socket.create_connection((self.host, OPEN_PROTOCOL_PORT), timeout=5) as c:
            self._exchange(c, "0001", revision="003")
            for label, mid, data in steps:
                reply = self._exchange(c, mid, data=data)
                if reply[4:8] != "0005":
                    raise RuntimeError(f"screwdriver: {label} was not accepted: {reply!r}")

    def start(self):
        self._session([("enable tool", "0043", ""), ("start", "0224", REMOTE_START_PULSE)])

    def stop(self):
        self._session([("disable tool", "0042", "")])

    def last_tightening(self):
        with socket.create_connection((self.host, OPEN_PROTOCOL_PORT), timeout=5) as c:
            self._exchange(c, "0001", revision="003")
            reply = self._exchange(c, "0064", data="0000000000")
        if reply[4:8] != "0065":
            raise RuntimeError(f"unexpected reply to last-tightening request: {reply!r}")
        d = reply[HEADER_LENGTH:]
        return {"id": int(d[2:12]), "ok": d[52] == "1", "torque_nm": int(d[61:67]) / 100,
                "angle_deg": int(d[69:74]), "timestamp": d[76:95]}


def tightening_host():
    host = os.environ.get("SB_TIGHTENING_HOST")
    if host:
        return host
    import yaml
    for path in (os.path.expanduser("~/robot_starter/config.yaml"),):
        try:
            with open(path) as f:
                return yaml.safe_load(f)["tightening_controller"]["host"]
        except (OSError, KeyError, TypeError):
            pass
    sys.exit("No screwdriver host: export SB_TIGHTENING_HOST=... or fix robot_starter/config.yaml")


# ---------------- board only (no charuco_goal_publisher) ----------------

class BoardMover(Mover):
    def sample_board(self, n, timeout=15.0):
        """Average `n` fresh detections of charuco_board in base_link (each at its image time)."""
        boards, last_stamp = [], None
        give_up = time.monotonic() + timeout
        while len(boards) < n:
            if time.monotonic() > give_up:
                raise RuntimeError(f"only {len(boards)}/{n} board detections in {timeout:.0f} s "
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
            try:
                T, _ = tf_matrix(self.buffer, BASE_FRAME, BOARD_FRAME,
                                 when=Time.from_msg(stamp), timeout=0.3)
            except Exception as e:
                self.log.warn(f"lookup at image time failed: {e}", throttle_duration_sec=2.0)
                continue
            boards.append(T)
        T, pos_spread, ang_spread = average_transforms(boards)
        self.board = T
        self.log.info(f"{n} detections agree within {pos_spread * 1000:.1f} mm, "
                      f"{math.degrees(ang_spread):.2f} deg")
        if pos_spread > MAX_POS_SPREAD or ang_spread > MAX_ANG_SPREAD:
            raise RuntimeError("board detections disagree; hold the arm and board still, "
                               "check lighting and focus")
        return T


def tip_goal(board, height):
    """Bit-tip goal `height` m above the board center: z down (into the board), x along the board's x."""
    T = np.eye(4)
    T[:3, :3] = board[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = board[:3, 3] + height * board[:3, 2]
    return T


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--start-height", type=float, default=0.10,
                        help="m above the board center where screwing starts (default 0.10)")
    parser.add_argument("--end-height", type=float, default=0.05,
                        help="m above the board center where screwing stops (default 0.05, min 0.03)")
    parser.add_argument("--feed-speed", type=float, default=DEFAULT_FEED_SPEED,
                        help=f"tip speed down during screwing, m/s (default {DEFAULT_FEED_SPEED}, "
                             f"max {MAX_FEED_SPEED})")
    parser.add_argument("--samples", type=int, default=10, help="board detections to average")
    parser.add_argument("--speed", type=float, default=APPROACH_SPEED,
                        help="move to start: fastest joint speed, rad/s (max 0.3)")
    parser.add_argument("--retract-speed", type=float, default=DEFAULT_RETRACT_SPEED,
                        help=f"vertical retraction after screwing: fastest joint, rad/s "
                             f"(default {DEFAULT_RETRACT_SPEED}, max {MAX_RETRACT_SPEED})")
    parser.add_argument("--home-speed", type=float, default=DEFAULT_HOME_SPEED,
                        help=f"move to the home position: fastest joint, rad/s "
                             f"(default {DEFAULT_HOME_SPEED}, max {MAX_HOME_SPEED})")
    parser.add_argument("--pause", type=float, default=DEFAULT_PAUSE,
                        help=f"seconds to wait between movements, session held open (default {DEFAULT_PAUSE})")
    parser.add_argument("--no-home", action="store_true",
                        help="retract vertically but do not go to the home position")
    parser.add_argument("--no-retract", action="store_true",
                        help="stay at the end pose after screwing (no retraction, no home)")
    parser.add_argument("--keep-board-yaw", action="store_true",
                        help="align with the board's x axis instead of turning the wrist least")
    parser.add_argument("--no-tool", action="store_true",
                        help="do all the motion but never start the screwdriver")
    parser.add_argument("--dry-run", action="store_true", help="plan and print, do not move")
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])

    if args.end_height < 0.03:
        sys.exit("--end-height must be at least 0.03 m")
    if args.start_height <= args.end_height:
        sys.exit("--start-height must be above --end-height")
    if not 0 < args.feed_speed <= MAX_FEED_SPEED:
        sys.exit(f"--feed-speed must be in (0, {MAX_FEED_SPEED}] m/s")
    args.speed = min(args.speed, 0.3)
    if not 0 <= args.pause <= 30:
        sys.exit("--pause must be 0..30 s")
    if not 0 < args.retract_speed <= MAX_RETRACT_SPEED:
        sys.exit(f"--retract-speed must be in (0, {MAX_RETRACT_SPEED}] rad/s")
    if not 0 < args.home_speed <= MAX_HOME_SPEED:
        sys.exit(f"--home-speed must be in (0, {MAX_HOME_SPEED}] rad/s")

    token = None if args.dry_run else robot_token()
    driver = None if (args.dry_run or args.no_tool) else Screwdriver(tightening_host())
    rclpy.init()
    node = rclpy.create_node("charuco_screwing")
    log = node.get_logger()
    mover = BoardMover(node, token)
    tool_started = False
    tool_stopped = False
    before = None

    def pause(what):
        if args.pause > 0:
            log.info(f"Waiting {args.pause:.0f} s {what}")
            mover.hold_during(lambda: time.sleep(args.pause))   # session keeps streaming

    def stop_tool(hold=False):
        for attempt in range(3):
            try:
                # while the session is open, keep streaming so the arm does not stall
                mover.hold_during(driver.stop) if hold else driver.stop()
                log.info("Screwdriver stopped.")
                return True
            except Exception as e:
                log.error(f"FAILED to stop the screwdriver ({e}); "
                          f"{'retrying' if attempt < 2 else 'RELEASE THE TRIGGER / E-STOP NOW'}")
                time.sleep(0.3)
        return False
    try:
        mover.spin_for(1.0)   # fill the TF buffer

        # 1. Board pose
        board = mover.sample_board(args.samples)
        tilt = math.acos(np.clip(board[2, 2], -1, 1))
        if tilt > MAX_BOARD_TILT:
            raise RuntimeError(f"board normal is {math.degrees(tilt):.0f} deg from vertical; "
                               "expected the board flat on the table")

        # 2. End-effector goals (tool0_ctrl -> URDF tool0), start above end
        T_ctrl_target, _ = tf_matrix(mover.buffer, CTRL_FRAME, TARGET_FRAME)
        T_base_ctrl_now, _ = tf_matrix(mover.buffer, BASE_FRAME, CTRL_FRAME)
        T_ctrl_tool0, _ = tf_matrix(mover.buffer, CTRL_FRAME, EE_LINK)
        goals = plan_goal(tip_goal(board, args.end_height), T_ctrl_target, T_base_ctrl_now,
                          approach=args.start_height - args.end_height,
                          keep_yaw=args.keep_board_yaw)
        targets = [("start", goals["pre"] @ T_ctrl_tool0), ("screwing", goals["goal"] @ T_ctrl_tool0)]
        for name, T in targets:
            if np.linalg.norm(T[:3, 3]) > MAX_REACH:
                raise RuntimeError(f"{name} pose {fmt(T)} is beyond {MAX_REACH} m reach")
        log.info(
            f"\n  board center (base_link):  {fmt(board)}"
            f"\n  tip start ({args.start_height * 1000:.0f} mm up):  "
            f"{fmt(tip_goal(board, args.start_height))}"
            f"\n  tip end ({args.end_height * 1000:.0f} mm up):    {fmt(goals['target_goal'])}"
            f"\n  wrist spin vs board x:     {math.degrees(goals['psi']):.0f} deg"
            f"\n  board tilt:                {math.degrees(tilt):.1f} deg"
            f"\n  feed: {args.feed_speed * 1000:.1f} mm/s, "
            f"{(args.start_height - args.end_height) / args.feed_speed:.0f} s"
            f"\n  screwdriver: {'not used' if driver is None else driver.host}")

        # 3. Plan both moves before moving
        plane_point, plane_up = board[:3, 3], board[:3, 2]
        start = mover.current_joints()
        times, positions = mover.plan_approach(targets[0][1], start, args.speed)
        tip_len = mover.check_path("start", positions, T_ctrl_tool0, plane_point, plane_up)
        if times[-1] < tip_len / APPROACH_TIP_SPEED:
            k = (tip_len / APPROACH_TIP_SPEED) / times[-1]
            times = [t * k for t in times]
        log.info(f"[start] tip travels {tip_len * 1000:.0f} mm in {times[-1]:.1f} s")
        plans = [("start", times, positions)]

        times, positions = mover.plan_descent(targets[1][1], positions[-1], DESCENT_SPEED)
        tip_len = mover.check_path("screwing", positions, T_ctrl_tool0, plane_point, plane_up)
        expected = args.start_height - args.end_height
        if abs(tip_len - expected) > 0.005:
            raise RuntimeError(f"descent is {tip_len * 1000:.0f} mm long, expected "
                               f"{expected * 1000:.0f} mm; not moving")
        if times[-1] < tip_len / args.feed_speed:
            k = (tip_len / args.feed_speed) / times[-1]
            times = [t * k for t in times]
        log.info(f"[screwing] tip travels {tip_len * 1000:.0f} mm in {times[-1]:.1f} s "
                 f"(avg {tip_len / times[-1] * 1000:.1f} mm/s)")
        plans.append(("screwing", times, positions))

        if not args.no_retract:
            # straight vertical retraction back to the start pose (tip start-height above the center)
            times, positions = mover.plan_descent(targets[0][1], positions[-1], args.retract_speed)
            tip_len = mover.check_path("retract", positions, T_ctrl_tool0, plane_point, plane_up)
            expected = args.start_height - args.end_height
            if abs(tip_len - expected) > 0.005:
                raise RuntimeError(f"retraction is {tip_len * 1000:.0f} mm long, expected "
                                   f"{expected * 1000:.0f} mm; not moving")
            log.info(f"[retract] tip travels {tip_len * 1000:.0f} mm in {times[-1]:.1f} s")
            plans.append(("retract", times, positions))

            if not args.no_home:
                q_from = positions[-1]
                q_home = unwrap_to(HOME_JOINTS, q_from)
                change = max(abs(b - a) for a, b in zip(q_from, q_home))
                log.info("[home] joint change: " + ", ".join(
                    f"{math.degrees(b - a):+.0f}" for a, b in zip(q_from, q_home)) + " deg")
                if change > MAX_HOME_JOINT_CHANGE:
                    raise RuntimeError(f"[home] a joint would turn {math.degrees(change):.0f} deg "
                                       f"(limit {math.degrees(MAX_HOME_JOINT_CHANGE):.0f}); not moving")
                times, positions = retime(joint_line(q_from, q_home), args.home_speed, MAX_ACCEL)
                mover.check_path("home", positions, T_ctrl_tool0, plane_point, plane_up)
                log.info(f"[home] {len(positions)} points, {times[-1]:.1f} s")
                plans.append(("home", times, positions))

        if args.dry_run:
            log.info("Dry run: planned only, nothing moved, screwdriver not started.")
            return

        # 4. One external-control session for the whole sequence: start pose, screw, retract, home
        if driver is not None:
            try:
                before = driver.last_tightening()
            except Exception as e:
                log.warn(f"could not read the last tightening: {e}")
        mover.open_session(start)
        mover.run_stage(*plans[0])
        pause("at the start pose")
        if driver is not None:
            log.info("Starting the screwdriver.")
            tool_started = True      # set first: if start() half-worked, still send disable
            mover.hold_during(driver.start)
        mover.run_stage(*plans[1])
        T_tip_now, _ = tf_matrix(mover.buffer, BASE_FRAME, TARGET_FRAME)
        err = (T_tip_now[:3, 3] - goals["target_goal"][:3, 3]) * 1000
        ang = math.degrees(rot_angle(T_tip_now[:3, :3], goals["target_goal"][:3, :3]))
        log.info(f"Screwing done. Tip vs goal: ({err[0]:.1f}, {err[1]:.1f}, {err[2]:.1f}) mm, {ang:.2f} deg.")
        if driver is not None:
            tool_stopped = stop_tool(hold=True)     # stop the tool before the arm moves again

        # 5. Retract straight up, then home (faster than the approach)
        for plan in plans[2:]:
            if driver is not None and not tool_stopped:
                raise RuntimeError("screwdriver did not stop; not retracting")
            pause(f"before {plan[0]}")
            mover.run_stage(*plan)
        log.info("Done.")
    except KeyboardInterrupt:
        log.info("Interrupted by user")
    except RuntimeError as error:
        log.error(str(error))
    finally:
        if tool_started:
            if not tool_stopped:
                stop_tool()
            try:
                after = driver.last_tightening()
                if before is None:
                    log.info("Last tightening before the run is unknown, so this may be old: ")
                if before is None or after["id"] != before["id"]:
                    log.info(f"Last tightening #{after['id']} {after['timestamp']}: "
                             f"{after['torque_nm']:.2f} Nm, {after['angle_deg']} deg, "
                             f"{'OK' if after['ok'] else 'NOT OK'}")
                else:
                    log.info("No new tightening result recorded.")
            except Exception as e:
                log.warn(f"could not read the tightening result: {e}")
        mover.close_session("finished")
        mover.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
