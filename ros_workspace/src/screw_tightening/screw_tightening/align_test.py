#!/usr/bin/env python3
"""Test the closed-loop alignment (screw_align) on a ChArUco board corner, before trying it on a screw.

    # terminal 1 (once): the tracker, watching the same corner
    ros2 run screw_align screw_tracker --mode board --corner C5
    # terminal 2: plan only, then the real run (moves immediately, no prompt: hand on the e-stop)
    ros2 run screw_tightening align_test --corner C5 --dry-run
    ros2 run screw_tightening align_test --corner C5                      # B: continuous servo (default)
    ros2 run screw_tightening align_test --corner C5 --method step        # A: step and check
    ros2 run screw_tightening align_test --corner C5 --follow --duration 30 --box 0.02   # keep following

Sequence (one external-control session): joint move to 100 mm above the corner -> straight down to --height ->
align (B or A) -> report -> straight back up 100 mm. Start from a high pose with the board in view and the
tracker reporting "tracking" (Foxglove: /screw_align/debug/compressed).
Needs: robot drivers, a bring-up launch (move_group, TF, static_tf_transform), SB_ROBOT_TOKEN (not for --dry-run).
"""
import argparse
import math
import sys
import time

import numpy as np
import rclpy

from charuco_servo.charuco_pose import closest_yaw
from charuco_servo.move_to_charuco import robot_token
from screw_align.servo import AlignConfig, StateListener, servo_align, step_align
from screw_perception.geometry import frame_from_normal
from screw_tightening import config
from screw_tightening.motion import CellMover, clearance_plane


def wait_for_target(mover, listener, seconds=10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        mover.spin_for(0.1)
        s = listener.latest
        if s and s.get("ok") and s.get("kind") == "board" and time.monotonic() - listener.rx < 0.5:
            return np.asarray(s["target"], float), np.asarray(s["normal"], float), s
    status = listener.latest.get("status") if listener.latest else "no /screw_align/state at all (tracker running?)"
    if listener.latest and listener.latest.get("kind") != "board":
        status = "the tracker is not in board mode (start it with --mode board --corner ...)"
    raise RuntimeError(f"the tracker has no target: {status}")


def main():
    p = argparse.ArgumentParser(description="Closed-loop alignment test on a ChArUco corner.")
    p.add_argument("--corner", default="C5", help="only for the log; the tracker's --corner decides the target")
    p.add_argument("--height", type=float, default=0.02, help="tip height above the board while aligning (m, 0.015-0.05)")
    p.add_argument("--approach", type=float, default=0.10, help="approach height above the corner (m)")
    p.add_argument("--method", choices=["servo", "step"], default="servo")
    p.add_argument("--follow", action="store_true", help="servo: keep following for --duration s")
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--max-speed", type=float, default=0.003, help="tip speed while aligning (m/s, max 0.01)")
    p.add_argument("--box", type=float, default=0.008, help="how far from the start the target may be (m, max 0.04)")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    if not 0.015 <= a.height <= 0.05:
        sys.exit("--height must be 0.015..0.05 m")
    if not 0 < a.max_speed <= 0.01 or not 0 < a.box <= 0.04:
        sys.exit("--max-speed must be <= 0.01 m/s and --box <= 0.04 m")
    cfg = AlignConfig(max_speed=a.max_speed, box=a.box, follow=a.follow, duration_s=a.duration)

    token = None if a.dry_run else robot_token()
    rclpy.init()
    node = rclpy.create_node("align_test")
    log = node.get_logger()
    mover = CellMover(node, token)
    listener = StateListener(node, kind="board")
    try:
        mover.spin_for(1.0)
        mover.load_tool_frames()
        mover.warm_up()
        target, n, s = wait_for_target(mover, listener)
        log.info(f"tracker: {a.corner} at ({target[0]:.4f}, {target[1]:.4f}, {target[2]:.4f}) m, "
                 f"tip error now {s['err_norm_mm']:.1f} mm, {s['height_mm']:.0f} mm above it")
        R_goal = frame_from_normal(-n)
        psi = closest_yaw(mover.ctrl_now()[:3, :3], R_goal, mover.T_ctrl_tip[:3, :3])
        c, si = math.cos(psi), math.sin(psi)
        R_tip = R_goal @ np.array([[c, -si, 0], [si, c, 0], [0, 0, 1]])
        p_app, p_hover = target + a.approach * n, target + a.height * n
        board = (target, n)
        approach = mover.plan_joint_move("approach", p_app, R_tip, mover.current_joints(), board, config.JOINT_SPEED)
        axis = mover.plan_axis("descent", [p_app, p_hover], R_tip, approach.end, [clearance_plane(target, n, a.height)])
        lower = axis.plan("lower", 0, len(axis.positions) - 1, 0.01)
        if a.dry_run:
            log.info(f"Dry run: approach {approach.duration:.1f} s, straight down {lower.tip_length * 1000:.0f} mm in "
                     f"{lower.duration:.1f} s, then align ({a.method}) and straight back up. Nothing moved.")
            return
        mover.open_session(mover.current_joints())
        mover.run(approach)
        mover.pause(1.0)
        mover.run(lower)
        mover.pause(1.5)                         # the tracker sees the corner from close up now
        run = f"{a.corner} {a.method}{' follow' if a.follow else ''} h{a.height * 1000:.0f}"
        result, err = (servo_align if a.method == "servo" else step_align)(mover, listener, cfg, log, run)
        mover.pause(1.0)
        s = listener.latest or {}
        log.info(f"RESULT {result}: final error {('%.2f mm' % (err * 1000)) if err is not None else 'unknown'}; tracker "
                 f"now {s.get('err_norm_mm')} mm, tip {s.get('height_mm')} mm above the board. Log: ~/docs/screw_align_log.csv")
        # straight back up from wherever the arm is now
        T_tip = mover.fk_tool0([list(mover.target)])[0] @ np.linalg.inv(mover.T_ctrl_tool0) @ mover.T_ctrl_tip
        here = T_tip[:3, 3]
        up = mover.plan_axis("retract", [here, here + (a.approach - a.height) * n], T_tip[:3, :3], list(mover.target),
                             [clearance_plane(target, n, a.height - 0.003)])
        mover.run(up.plan("retract", 0, len(up.positions) - 1, 0.02))
    except KeyboardInterrupt:
        log.info("Interrupted")
    except RuntimeError as e:
        log.error(str(e))
    finally:
        mover.close_session("align_test ended")
        mover.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
