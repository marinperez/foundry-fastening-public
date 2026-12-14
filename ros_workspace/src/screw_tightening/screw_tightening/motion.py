"""Arm motion for the screwing cell: charuco_servo's `Mover` plus plans in terms of the bit tip.

A `Plan` is a joint path with timing, already checked. Everything is planned before anything moves:
  * plan_joint_move : joint-space line to a tip position (fast, may swing a little)
  * plan_axis       : straight tip line(s) along the screw axis, kept as one joint-space list (`Axis`)
  * plan_home       : joint-space line to the home joints
`Axis.plan(...)` cuts timed pieces out of that list (lower, feed, retract) and `run` streams a plan.

Why one list: the retract after a screw starts wherever the feed stopped. If it were planned then, MoveIt
would be called while the tool spins and the arm session is open. Instead the whole axis is IK'd and
checked up front, and the retract is just the same waypoints walked backwards from the stop point.

All tip goals share one orientation `R_tip` (bit axis = -face normal, wrist turned least from home),
so the arm never re-twists between moves.
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np
from moveit_msgs.srv import GetPositionFK, GetPositionIK

from charuco_servo.move_to_charuco import (
    APPROACH_TIP_SPEED, BASE_FRAME, CTRL_FRAME, EE_LINK, MAX_ACCEL,
    MAX_DESCENT_JOINT_CHANGE, MAX_FEEDBACK_AGE_S, MAX_REACH, MAX_TRACKING_ERROR, MIN_CLEARANCE,
    PERIOD_S, TARGET_FRAME, Mover, fmt, joint_line, joints_at, max_change, retime, tf_matrix, unwrap_to)


@dataclass
class Plan:
    name: str
    times: list
    positions: list          # list of 6 joint angles
    tip_length: float = 0.0  # m the bit tip travels

    @property
    def end(self):
        return self.positions[-1]

    @property
    def duration(self):
        return self.times[-1]


@dataclass
class Axis:
    """Joint waypoints of straight tip lines along the screw axis, top to bottom."""
    positions: list
    s: list                                  # tip distance from the first waypoint, m (rises downward)
    corners: list = field(default_factory=list)   # waypoint index of each point the line passes through

    def plan(self, name, i_from, i_to, speed, start=None):
        """Timed path from waypoint i_from to i_to (either direction) at a constant tip speed.

        `start`: joints to begin from instead of waypoint i_from (the arm's real position, which is
        up to a millimetre off the nearest waypoint)."""
        step = 1 if i_to >= i_from else -1
        idx = list(range(i_from, i_to + step, step))
        if start is not None:
            idx = idx[1:]
        positions = ([list(start)] if start is not None else []) + [self.positions[k] for k in idx]
        dist = ([0.0] if start is not None else []) + [abs(self.s[k] - self.s[i_from]) for k in idx]
        if len(positions) < 2 or dist[-1] < 1e-4:
            raise RuntimeError(f"[{name}] straight line is shorter than 0.1 mm")
        return Plan(name, [d / speed for d in dist], positions, dist[-1])

    def nearest(self, joints):
        """Waypoint closest (in joint space) to the arm's joints."""
        return int(np.argmin([max(abs(a - b) for a, b in zip(q, joints)) for q in self.positions]))

    def index_up(self, i, distance):
        """Waypoint `distance` m above waypoint i (clamped to the top of the line)."""
        k = i
        while k > 0 and self.s[i] - self.s[k] < distance - 1e-9:
            k -= 1
        return k


def clearance_plane(face_point, up, lowest_tip_height):
    """Plane for `check_path` that lets the bit tip go down to `lowest_tip_height` above the face.

    check_path insists every end-effector point stays MIN_CLEARANCE above the plane it is given;
    the tip is the lowest point, so put the plane that far below where the tip may go.
    """
    return face_point + (lowest_tip_height - MIN_CLEARANCE - 0.001) * up, up


class CellMover(Mover):
    # While the one external-control session is open the arm must be streamed at 200 Hz ALL the time (a gap
    # could trip the controller). So everything that waits in this class keeps streaming the current target:
    # spin_for, MoveIt service calls and (via hold_during) any heavy computing. Outside a session they are
    # the plain Mover versions (dry run, or before the session opens).

    def warm_up(self):
        """Create the MoveIt clients now: the first call waits for the service, which must not happen in-session."""
        for srv, name in ((GetPositionIK, "/compute_ik"), (GetPositionFK, "/compute_fk")):
            if name not in self.clients:
                self.clients[name] = self.node.create_client(srv, name)
            if not self.clients[name].wait_for_service(timeout_sec=5.0):
                raise RuntimeError(f"MoveIt {name} not available (is move_group running?)")

    def hold_spin(self, seconds):
        """Stream the current target for `seconds` while the node keeps spinning (callbacks run)."""
        tick = time.monotonic()
        end = tick + seconds
        while tick < end:
            self._publish(self.target)
            tick += PERIOD_S
            self._sleep_until(tick)

    def spin_for(self, seconds):
        if self.session:
            self.hold_spin(seconds)
        else:
            super().spin_for(seconds)

    def current_joints(self):
        """In a session: where the arm is commanded to be (no waiting on the joint_state topic)."""
        return list(self.target) if self.session else super().current_joints()

    def call(self, srv_type, name, req, timeout=5.0):
        if not self.session:
            return super().call(srv_type, name, req, timeout)
        future = self.clients[name].call_async(req)      # clients exist: warm_up()
        deadline = time.monotonic() + timeout
        tick = time.monotonic()
        while not future.done() and time.monotonic() < deadline:
            self._publish(self.target)
            tick += PERIOD_S
            self._sleep_until(tick)
        if not future.done():
            raise RuntimeError(f"{name} did not answer")
        return future.result()

    def pause(self, seconds):
        """A pause between motions: the arm holds, the session stays open."""
        self.spin_for(seconds)

    def compute(self, fn):
        """Run heavy pure computing (no ROS calls inside fn). In a session it runs in a thread while the
        arm keeps being streamed."""
        return self.hold_during(fn) if self.session else fn()

    stop_when = None         # callable: end the move being streamed as soon as it returns True
    stopped_early = False

    def load_tool_frames(self):
        """Read tool0_ctrl -> tip and tool0_ctrl -> tool0 once (static transforms)."""
        self.T_ctrl_tip, _ = tf_matrix(self.buffer, CTRL_FRAME, TARGET_FRAME)
        self.T_ctrl_tool0, _ = tf_matrix(self.buffer, CTRL_FRAME, EE_LINK)

    def tip_now(self):
        """Pose of the bit tip in base_link right now."""
        return tf_matrix(self.buffer, BASE_FRAME, TARGET_FRAME)[0]

    def ctrl_now(self):
        return tf_matrix(self.buffer, BASE_FRAME, CTRL_FRAME)[0]

    def tip_at(self, joints):
        """Bit-tip position (base_link) for a joint vector, from MoveIt FK (no waiting on TF)."""
        T_tip = self.fk_tool0([joints])[0] @ np.linalg.inv(self.T_ctrl_tool0) @ self.T_ctrl_tip
        return T_tip[:3, 3]

    def tool0_for_tip(self, point, R_tip):
        """tool0 pose (what MoveIt plans for) that puts the bit tip at `point` with orientation R_tip."""
        T_tip = np.eye(4)
        T_tip[:3, :3], T_tip[:3, 3] = R_tip, point
        T_tool0 = T_tip @ np.linalg.inv(self.T_ctrl_tip) @ self.T_ctrl_tool0
        if np.linalg.norm(T_tool0[:3, 3]) > MAX_REACH:
            raise RuntimeError(f"goal {fmt(T_tool0)} is beyond {MAX_REACH} m reach")
        return T_tool0

    # ---------------- planning ----------------

    def plan_joint_move(self, name, point, R_tip, start, plane, speed):
        """Joint-space line from joints `start` to the tip at `point`."""
        times, positions = self.plan_approach(self.tool0_for_tip(point, R_tip), start, speed)
        return self._finish(name, times, positions, plane)

    def plan_home(self, home, start, plane, speed, max_turn=math.radians(200.0)):
        """Joint-space line to the home joints (each joint taken to the nearest turn)."""
        home = unwrap_to(home, start)
        if max_change([start, home]) > max_turn:
            raise RuntimeError(f"moving home would turn a joint {math.degrees(max_change([start, home])):.0f} deg "
                               f"(limit {math.degrees(max_turn):.0f}); move the arm closer to home first")
        times, positions = retime(joint_line(start, home), speed, MAX_ACCEL)
        return self._finish("home", times, positions, plane)

    def _finish(self, name, times, positions, plane):
        """Check the path against `plane`; slow it so the bit tip never exceeds APPROACH_TIP_SPEED."""
        length = self.check_path(name, positions, self.T_ctrl_tool0, *plane)
        if length > 1e-6 and times[-1] < length / APPROACH_TIP_SPEED:
            k = (length / APPROACH_TIP_SPEED) / times[-1]
            times = [t * k for t in times]
        self.log.info(f"[{name}] tip travels {length * 1000:.0f} mm in {times[-1]:.1f} s")
        return Plan(name, times, positions, length)

    def plan_axis(self, name, points, R_tip, start, planes):
        """Straight tip lines through `points` (first one is where joints `start` already put the tip).

        planes[k] is the check_path plane for the line points[k] -> points[k+1]. Returns an Axis whose
        `corners` are the waypoint indices of `points`."""
        positions, s, corners = [list(start)], [0.0], [0]
        for p0, p1, plane in zip(points, points[1:], planes):
            length = float(np.linalg.norm(np.asarray(p1) - np.asarray(p0)))
            line = self.cartesian(positions[-1], self.tool0_for_tip(p1, R_tip))
            change = max_change(line)
            if change > MAX_DESCENT_JOINT_CHANGE:
                raise RuntimeError(f"[{name}] straight line turns a joint {math.degrees(change):.0f} deg "
                                   f"(limit {math.degrees(MAX_DESCENT_JOINT_CHANGE):.0f}); not moving")
            checked = self.check_path(name, line, self.T_ctrl_tool0, *plane)
            if abs(checked - length) > 0.003:
                raise RuntimeError(f"[{name}] line is {checked * 1000:.0f} mm long, expected "
                                   f"{length * 1000:.0f} mm; not moving")
            n = len(line)                      # cartesian() spaces its waypoints evenly along the line
            s += [s[-1] + f * length for f in np.linspace(0.0, 1.0, n)[1:]]
            positions += line[1:]
            corners.append(len(positions) - 1)
        self.log.info(f"[{name}] {len(positions)} waypoints, {s[-1] * 1000:.0f} mm")
        return Axis(positions, s, corners)

    # ---------------- running ----------------

    def run(self, plan, stop=None):
        """Stream a plan to the arm (chained if a session is open). Returns True if `stop()` ended it early."""
        self.stop_when, self.stopped_early = stop, False
        if self.session:
            # Mover._stream refuses to start if the last joint feedback is older than 0.3 s. Whatever ran
            # just before (planning, a network call) may have delayed the node's spinning: refresh it first.
            self.hold_spin(0.05)
        try:
            self.run_stage(plan.name, plan.times, plan.positions)
        finally:
            self.stop_when = None
        return self.stopped_early

    def _stream(self, times, positions, lead, tail):
        """Mover._stream plus the optional early stop (checked every 5 ms)."""
        if self.stop_when is None:
            return super()._stream(times, positions, lead, tail)
        tick = motion_start = time.monotonic()
        while (elapsed := time.monotonic() - motion_start) < times[-1] + lead + tail:
            if self.stop_when():
                self.stopped_early = True
                return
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
