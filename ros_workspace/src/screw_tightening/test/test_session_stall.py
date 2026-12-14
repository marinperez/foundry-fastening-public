"""Reproduces the 2026-12-09 failure: a blocking call (0.5 s) inside the open session, then a move.
Run: ROS_DOMAIN_ID=88 ROS_LOCALHOST_ONLY=1 /usr/bin/python3 test/test_session_stall.py  (isolated domain: the node must not hear the real arm)"""
import time
import rclpy
from charuco_servo.move_to_charuco import Mover
from screw_tightening.motion import CellMover, Plan

rclpy.init(); node = rclpy.create_node("stall_test"); m = CellMover(node, None)
m._publish = lambda q: m.latest.__setitem__("feedback", (list(q), time.monotonic()))   # a perfect simulated arm
q0 = [0.0] * 6
m.session, m.target = True, list(q0); m._publish(q0)
plan = Plan("test", [0.0, 0.2], [q0, [0.01] * 6])

time.sleep(0.5)                                   # e.g. watcher.start(): ~0.4 s of network, nothing streamed
try:
    Mover.run_stage(m, "old path", plan.times, plan.positions)   # what the cell did before the fix
    print("old path: no error (test is wrong)"); raise SystemExit(1)
except RuntimeError as e:
    print("old path fails as in the real run:", e)
    assert "feedback" in str(e)

m.target = list(q0); m._publish(q0)
time.sleep(0.5)
m.run(plan)                                       # the fixed path refreshes feedback first
print("fixed path: move ran after a 0.5 s stall")
m.session = False; m.close(); node.destroy_node(); rclpy.shutdown()
