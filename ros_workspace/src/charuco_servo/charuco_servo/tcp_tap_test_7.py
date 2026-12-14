#!/usr/bin/env python3
"""
TCP / hand-eye tap test: send the bit tip to known points on the ChArUco board, lower it
to ~1 mm above the paper, and record how far it misses.

  ros2 run charuco_servo tcp_tap_test --corners C5 --wrist-deg 0 90 180 --spot A --dry-run
  ros2 run charuco_servo tcp_tap_test --corners C5 --wrist-deg 0 90 180 --spot A --label cad
  ros2 run charuco_servo tap_summary                      # RMS, diagnosis, markdown table

SAFETY: screwdriver OFF. Board flat and taped down. Hand on the e-stop. This script never
touches the tool; it only moves the arm, slowly, and asks before every move that goes
down. It does not check how hard the tip presses: the camera depth is only +-5 mm, so the
lowering is done in small steps and YOU watch the tip.

Targets (board frame, mm; origin = grid center, x along the 5-square side, y along the
7-square side, z out of the board). C1-C4 are the outer interior corners, C5 is the
corner at the lower right of the center square.

What it does
 1. Averages --samples detections of the board (arm still, board in view) and FREEZES that
    board pose for the whole session. All taps in one run use the same board pose, so the
    wrist-angle comparison isolates the tip offset from camera error. Re-run the script
    from a viewing pose to re-detect (e.g. after moving the board to a new --spot).
 2. For every (corner, wrist angle): approach (--approach m above the target) -> hover
    (--hover) -> lower in the --lower-mm steps (default 4, 2, 1 mm) -> you measure
    -> retract to the approach height. The wrist angle spins the tip frame about the bit
    axis through the tip, so a correct tip offset keeps the tip on the same point.
 3. Each tap is logged to the CSV (see tap_analysis.FIELDS), with the controller's own
    belief of the tip position in the board frame next to your measured miss.

Measured miss convention (type it when asked, in mm):
   miss_x miss_y height_gap
   miss = (where the tip actually is) - (target), along board +x and +y as seen on the
   board (the ChArUco board frame; +x along the 5-square side, +y along the 7-square side,
   viewed from above).  height_gap = how far the tip is above the paper (negative = pressing).
"""
import argparse
import csv
import datetime
import math
import os
import sys
import time

import numpy as np
import rclpy
from rclpy.time import Time
from geometry_msgs.msg import TransformStamped
from tf2_ros import StaticTransformBroadcaster

from charuco_servo import move_to_charuco as mv
from charuco_servo.charuco_pose import average_transforms, rotz, rot_to_quat
from charuco_servo.tap_analysis import FIELDS

# Board-frame targets in mm (x, y).
TARGETS = {
    "C1": (-53.34, 88.90),
    "C2": (53.34, 88.90),
    "C3": (-53.34, -88.90),
    "C4": (53.34, -88.90),
    "C5": (17.78, -17.78),
}

DEFAULT_CSV = os.path.expanduser("~/docs/tcp_tap_results.csv")
TAP_SPEED = 0.02            # MoveIt speed scale for approach / hover (joint speed, before the tip limit)
LOWER_SPEED = 0.01          # MoveIt speed scale for the lowering steps
MOVE_MM_S = 30.0            # tip speed limit for approach / hover moves (mm/s)
LOWER_MM_S = 1.0            # tip speed limit while lowering onto the board (mm/s)
LOWER_MM = [4.0, 2.0, 1.0]  # heights above the board for the lowering steps; last = touch
MIN_TOUCH = 0.0005          # m; the tip is never sent lower than this above the board plane
FK_TOLERANCE = 0.002        # m; URDF FK vs controller kinematics, allowed when checking the tip
MAX_HOVER = 0.05
POS_TOL = 0.0005            # m, MoveIt goal tolerance (default 2 mm is too loose for this test)
ORI_TOL = 0.003             # rad
WARN_TIP_ERR = 0.001        # m; controller tip vs goal, warn above this


def board_tip_goal(T_base_board, x_mm, y_mm, height, psi):
    """Tip frame in base_link: over (x, y) of the board, `height` m up, z DOWN, spun by psi."""
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [x_mm / 1000.0, y_mm / 1000.0, height]
    return T_base_board @ T @ rotz(psi)


def sample_board(mover, n, timeout=15.0):
    """Average `n` fresh detections of charuco_board in base_link (each at its image time)."""
    samples, last = [], None
    give_up = time.monotonic() + timeout
    while len(samples) < n:
        if time.monotonic() > give_up:
            raise RuntimeError(f"only {len(samples)}/{n} board detections in {timeout:.0f} s "
                               "(board in view? charuco_detector running?)")
        mover.spin_for(0.05)
        try:
            _, stamp = mv.tf_matrix(mover.buffer, mv.CAMERA_FRAME, mv.BOARD_FRAME, timeout=0.05)
        except Exception:
            continue
        key = (stamp.sec, stamp.nanosec)
        age = mover.node.get_clock().now().nanoseconds * 1e-9 - (stamp.sec + stamp.nanosec * 1e-9)
        if key == last or age > 0.5:
            continue
        last = key
        try:
            T, _ = mv.tf_matrix(mover.buffer, mv.BASE_FRAME, mv.BOARD_FRAME,
                                when=Time.from_msg(stamp), timeout=0.3)
        except Exception as e:
            mover.log.warn(f"lookup at image time failed: {e}", throttle_duration_sec=2.0)
            continue
        samples.append(T)
    T, pos_spread, ang_spread = average_transforms(samples)
    mover.log.info(f"{n} detections agree within {pos_spread * 1000:.1f} mm, "
                   f"{math.degrees(ang_spread):.2f} deg")
    if pos_spread > mv.MAX_POS_SPREAD or ang_spread > mv.MAX_ANG_SPREAD:
        raise RuntimeError("board detections disagree; hold the arm and board still")
    tilt = math.acos(float(np.clip(T[2, 2], -1, 1)))     # board z (out of board) vs base up
    if tilt > mv.MAX_BOARD_TILT:
        raise RuntimeError(f"board normal is {math.degrees(tilt):.0f} deg from vertical; "
                           "expected the board flat on the table")
    return T


def publish_targets(node):
    """Show C1..C5 in Foxglove as TF frames under charuco_board (z down)."""
    br = StaticTransformBroadcaster(node)
    msgs = []
    for name, (x, y) in TARGETS.items():
        t = TransformStamped()
        t.header.stamp = node.get_clock().now().to_msg()
        t.header.frame_id = mv.BOARD_FRAME
        t.child_frame_id = f"tap_{name}"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = \
            x / 1000.0, y / 1000.0, 0.0
        q = rot_to_quat(np.diag([1.0, -1.0, -1.0]))
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, \
            t.transform.rotation.w = map(float, q)
        msgs.append(t)
    br.sendTransform(msgs)
    return br


def check_tap_path(mover, name, positions, T_ctrl_tool0, plane_point, plane_up, tip_floor):
    """
    Like Mover.check_path, but the bit tip is allowed near the board (never below
    `tip_floor`, within the URDF-vs-controller FK tolerance); every OTHER end-effector
    point must stay >= MIN_CLEARANCE above the board plane.
    """
    idx = sorted(set(np.linspace(0, len(positions) - 1, min(mv.FK_SAMPLES, len(positions)))
                     .round().astype(int).tolist()))
    poses = mover.fk_tool0([positions[i] for i in idx])
    T_tool0_ctrl = np.linalg.inv(T_ctrl_tool0)
    names = list(mv.EE_POINTS) + ["flange"]
    pts = np.array(list(mv.EE_POINTS.values()) + [(0, 0, 0)])[:, :3]
    heights = np.array([[(T @ T_tool0_ctrl @ np.r_[p, 1])[:3] - plane_point for p in pts]
                        for T in poses]) @ plane_up            # [waypoint, point]
    tip = heights[:, 0]
    rest = heights[:, 1:]
    low = np.unravel_index(np.argmin(rest), rest.shape)
    mover.log.info(f"[{name}] path check: tip {tip.min() * 1000:.1f}-{tip.max() * 1000:.1f} mm, "
                   f"lowest other point {rest[low] * 1000:.0f} mm ({names[low[1] + 1]})")
    if rest[low] < mv.MIN_CLEARANCE:
        raise RuntimeError(f"[{name}] path brings the {names[low[1] + 1]} to "
                           f"{rest[low] * 1000:.0f} mm above the board; not moving")
    if tip.min() < tip_floor - FK_TOLERANCE:
        raise RuntimeError(f"[{name}] path takes the tip to {tip.min() * 1000:.1f} mm above the "
                           f"board (floor {tip_floor * 1000:.1f} mm); not moving")
    if tip.min() < min(tip[0], tip[-1]) - mv.TIP_DIP_ALLOWANCE:
        raise RuntimeError(f"[{name}] path dips the tip below both ends; start from a higher pose")


def tip_vs_goal(mover, T_base_board, T_tip_goal):
    """Controller's tip position in the board frame, and its error vs the goal (m)."""
    T_tip, _ = mv.tf_matrix(mover.buffer, mv.BASE_FRAME, mv.TARGET_FRAME)
    in_board = np.linalg.inv(T_base_board) @ T_tip
    err = T_tip[:3, 3] - T_tip_goal[:3, 3]
    return in_board[:3, 3], err


def limit_tip_speed(mover, name, times, positions, T_ctrl_tool0, T_ctrl_target, limit):
    """
    Stretch a planned trajectory in time so the bit tip never moves faster than `limit` m/s
    (tip path from MoveIt FK, tool0 -> tip using the offsets measured now). Only slows down.
    """
    if len(positions) < 2:
        return times
    idx = sorted(set(np.linspace(0, len(positions) - 1, min(60, len(positions)))
                     .round().astype(int).tolist()))
    poses = mover.fk_tool0([positions[i] for i in idx])
    T_tool0_tip = np.linalg.inv(T_ctrl_tool0) @ T_ctrl_target
    tips = np.array([(T @ T_tool0_tip)[:3, 3] for T in poses])
    peak = max((np.linalg.norm(b - a) / (times[j] - times[i])
                for (i, a), (j, b) in zip(zip(idx, tips), zip(idx[1:], tips[1:]))
                if times[j] > times[i]), default=0.0)
    factor = max(1.0, peak / limit)
    mover.log.info(f"[{name}] tip peak {peak * 1000:.1f} mm/s planned; limit {limit * 1000:.1f} mm/s"
                   + (f" -> slowed x{factor:.1f}" if factor > 1.0 else "")
                   + f"; takes {times[-1] * factor:.1f} s")
    return [t * factor for t in times]


def append_row(path, row):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def ask_measurement():
    """Returns (miss_x, miss_y, gap, note) in mm, or None to skip."""
    while True:
        print("\nMeasure the miss. Type:  miss_x miss_y height_gap   (mm; optional note after)\n"
              "  Enter = skip this tap, q = stop the test.  > ", end="", flush=True)
        line = sys.stdin.readline().strip()
        if line == "":
            return None
        if line.lower() == "q":
            raise KeyboardInterrupt
        parts = line.split(None, 3)
        try:
            vals = [float(p) for p in parts[:3]]
            if len(vals) < 2:
                raise ValueError
        except ValueError:
            print("  could not read that; e.g.  0.8 -1.2 0.5")
            continue
        gap = vals[2] if len(vals) > 2 else math.nan
        return vals[0], vals[1], gap, parts[3] if len(parts) > 3 else ""


def confirm(prompt, default_yes=False):
    print(prompt, end="", flush=True)
    answer = sys.stdin.readline().strip().lower()
    return answer in (("", "y") if default_yes else ("y",))


def tap(mover, args, board, T_ctrl_target, corner, wrist_deg, start_joints, log):
    """One tap. Returns (end joints for chaining in dry-run, row or None)."""
    x_mm, y_mm = TARGETS[corner]
    psi = math.radians(args.yaw0 + wrist_deg)
    plane_point, plane_up = board[:3, 3], board[:3, 2]
    T_ctrl_tool0, _ = mv.tf_matrix(mover.buffer, mv.CTRL_FRAME, mv.EE_LINK)

    def tool0_goal(height):
        T_tip = board_tip_goal(board, x_mm, y_mm, height, psi)
        T = T_tip @ np.linalg.inv(T_ctrl_target) @ T_ctrl_tool0
        if np.linalg.norm(T[:3, 3]) > mv.MAX_REACH:
            raise RuntimeError(f"{corner} at {height * 1000:.0f} mm is beyond reach")
        return T_tip, T

    # heights: approach, hover, then the lowering steps (last one = touch)
    lower = [mm / 1000.0 for mm in args.lower_mm]
    stages = [("approach", args.approach, args.speed), ("hover", args.hover, args.speed)] + \
             [(f"lower {h * 1000:.1f} mm", h, min(LOWER_SPEED, args.speed)) for h in lower]
    log.info(f"\n=== {corner} ({x_mm:+.2f}, {y_mm:+.2f}) mm, wrist {args.yaw0 + wrist_deg:.0f} deg ===")
    plans, start = [], start_joints
    for name, h, speed in stages:
        T_tip, T = tool0_goal(h)
        plan = mover.plan_approach if name == "approach" else mover.plan_descent
        times, positions = plan(T, start, min(speed, args.speed))
        limit = args.lower_mm_s if name.startswith("lower") else args.move_mm_s
        times = limit_tip_speed(mover, name, times, positions, T_ctrl_tool0, T_ctrl_target,
                                limit / 1000.0)
        check_tap_path(mover, name, positions, T_ctrl_tool0, plane_point, plane_up,
                       tip_floor=args.hover if name == "approach" else args.touch)
        plans.append((name, h, T_tip, times, positions))
        start = positions[-1]
    if args.dry_run:
        # a real run retracts to the approach height before the next tap; plan that too,
        # so the next tap is planned from where the arm would really be
        T_tip, T = tool0_goal(args.approach)
        times, positions = mover.plan_descent(T, start, args.speed)
        check_tap_path(mover, "retract", positions, T_ctrl_tool0, plane_point, plane_up,
                       tip_floor=0.0)
        return positions[-1], None

    if not args.yes and not confirm(
            f"\n{corner} @ wrist {args.yaw0 + wrist_deg:.0f} deg: go to {args.hover * 1000:.0f} mm "
            "above the target? Hand on the e-stop. [y/N] "):
        raise KeyboardInterrupt
    reached = None
    first_lowering = True
    for name, h, T_tip, times, positions in plans:
        if h < args.hover - 1e-9:
            if first_lowering:
                # Extra gate: lowering is where the tip can meet the board. Default is NO.
                in_board, _ = tip_vs_goal(mover, board, T_tip)
                if not confirm(
                        f"\n  At hover. Controller says the tip is {in_board[2] * 1000:.1f} mm above "
                        f"the board (camera depth is only +-5 mm).\n  Lowering from here at "
                        f"{args.lower_mm_s:.1f} mm/s in steps to {args.touch * 1000:.1f} mm. "
                        "Hand on the e-stop, eyes on the tip. Begin lowering? [y/N] "):
                    break
                first_lowering = False
            elif not confirm(f"  lower to {h * 1000:.1f} mm above the board? "
                             "[Enter = yes, n = stop and retract] ", default_yes=True):
                break
        mover.run_stage(name, times, positions)
        in_board, err = tip_vs_goal(mover, board, T_tip)
        log.info(f"[{name}] controller tip in board frame ({in_board[0] * 1000:+.1f}, "
                 f"{in_board[1] * 1000:+.1f}, {in_board[2] * 1000:+.1f}) mm; "
                 f"vs goal {np.linalg.norm(err) * 1000:.2f} mm")
        if np.linalg.norm(err) > WARN_TIP_ERR:
            log.warn("controller tip is >1 mm from its goal (URDF vs controller model?)")
        reached = (h, in_board)

    row = None
    if reached is not None and abs(reached[0] - args.touch) < 1e-9:
        meas = ask_measurement()
        if meas is not None:
            h, in_board = reached
            row = {
                "time": datetime.datetime.now().isoformat(timespec="seconds"),
                "label": args.label, "spot": args.spot, "corner": corner,
                "target_x_mm": x_mm, "target_y_mm": y_mm,
                "wrist_deg": wrist_deg, "psi_deg": args.yaw0 + wrist_deg,
                "board_x_base_mm": f"{board[0, 3] * 1000:.1f}",
                "board_y_base_mm": f"{board[1, 3] * 1000:.1f}",
                "board_z_base_mm": f"{board[2, 3] * 1000:.1f}",
                "board_yaw_base_deg": f"{math.degrees(math.atan2(board[1, 0], board[0, 0])):.2f}",
                "touch_height_mm": f"{h * 1000:.2f}",
                "ctrl_tip_x_mm": f"{in_board[0] * 1000:.2f}",
                "ctrl_tip_y_mm": f"{in_board[1] * 1000:.2f}",
                "ctrl_tip_z_mm": f"{in_board[2] * 1000:.2f}",
                "miss_x_mm": meas[0], "miss_y_mm": meas[1],
                "height_gap_mm": "" if math.isnan(meas[2]) else meas[2], "note": meas[3],
            }
            append_row(args.csv, row)
            log.info(f"logged to {args.csv}")

    # retract from wherever the arm is, straight back up to the approach height
    T_ctrl_tool0, _ = mv.tf_matrix(mover.buffer, mv.CTRL_FRAME, mv.EE_LINK)
    T_tip, T = tool0_goal(args.approach)
    times, positions = mover.plan_descent(T, mover.current_joints(), args.speed)   # straight line up
    check_tap_path(mover, "retract", positions, T_ctrl_tool0, plane_point, plane_up,
                   tip_floor=0.0)
    mover.run_stage("retract", times, positions)
    return mover.current_joints(), row


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--corners", nargs="+", default=["C5"], choices=sorted(TARGETS),
                        help="targets to tap, in order")
    parser.add_argument("--wrist-deg", nargs="+", type=float, default=[0.0],
                        help="wrist spin about the bit axis for each tap (e.g. 0 90 180)")
    parser.add_argument("--yaw0", type=float, default=0.0,
                        help="deg added to every wrist angle (if the wrist cannot reach 0)")
    parser.add_argument("--spot", default="A", help="name of the board position (for the table)")
    parser.add_argument("--label", default="cad", help="which calibration is loaded (cad, handeye, ...)")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--approach", type=float, default=0.10, help="m above target")
    parser.add_argument("--hover", type=float, default=0.010, help="m above target")
    parser.add_argument("--lower-mm", nargs="+", type=float, default=LOWER_MM,
                        help="heights above the board (mm) for the lowering steps, descending; "
                             "the last one is the touch height (min 0.5 mm)")
    parser.add_argument("--speed", type=float, default=TAP_SPEED,
                        help="MoveIt speed scale (joint speed); lowering uses at most 0.01")
    parser.add_argument("--move-mm-s", type=float, default=MOVE_MM_S,
                        help="tip speed limit for approach/hover moves (mm/s)")
    parser.add_argument("--lower-mm-s", type=float, default=LOWER_MM_S,
                        help="tip speed limit while lowering (mm/s)")
    parser.add_argument("--dry-run", action="store_true", help="plan and print, do not move")
    parser.add_argument("--yes", action="store_true",
                        help="skip the 'go to hover' prompt (lowering still asks every step)")
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    steps = args.lower_mm
    if any(a <= b for a, b in zip([args.hover * 1000] + steps, steps)):
        sys.exit("--lower-mm must be strictly descending and below --hover")
    args.touch = steps[-1] / 1000.0
    if args.touch < MIN_TOUCH:
        sys.exit(f"the last --lower-mm value must be >= {MIN_TOUCH * 1000:.1f} mm")
    if args.hover > MAX_HOVER:
        sys.exit("--hover must be <= 50 mm")
    if args.lower_mm_s <= 0 or args.move_mm_s <= 0:
        sys.exit("tip speed limits must be > 0")
    if args.approach <= args.hover:
        sys.exit("--approach must be above --hover")

    mv.POSITION_TOLERANCE, mv.ORIENTATION_TOLERANCE = POS_TOL, ORI_TOL
    token = None if args.dry_run else mv.robot_token()
    rclpy.init()
    node = rclpy.create_node("tcp_tap_test")
    log = node.get_logger()
    mover = mv.Mover(node, token)
    done = 0
    try:
        mover.spin_for(1.0)
        publish_targets(node)
        board = sample_board(mover, args.samples)
        log.info("board pose frozen for this run (base_link): "
                 f"{mv.fmt(board)}, yaw {math.degrees(math.atan2(board[1, 0], board[0, 0])):.1f} deg")
        T_ctrl_target, _ = mv.tf_matrix(mover.buffer, mv.CTRL_FRAME, mv.TARGET_FRAME)
        start = mover.current_joints()
        for corner in args.corners:
            for wrist in args.wrist_deg:
                start, row = tap(mover, args, board, T_ctrl_target, corner, wrist, start, log)
                done += row is not None
        if args.dry_run:
            log.info("Dry run: planned every tap, nothing moved.")
        else:
            log.info(f"Finished. {done} taps logged to {args.csv}. "
                     "Run `ros2 run charuco_servo tap_summary`.")
    except KeyboardInterrupt:
        log.info("Stopped by user. The arm stays where it is.")
    except RuntimeError as error:
        log.error(str(error))
    finally:
        mover.close()          # stops the background TF thread first, as move_to_charuco does
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
