#!/usr/bin/env python3
"""Tighten the screws of the ring, start to finish.

    ros2 run screw_tightening screw_cell --dry-run                 # find the ring, plan, move nothing
    ros2 run screw_tightening screw_cell --no-tool --screws 1      # motion only, screwdriver never started
    ros2 run screw_tightening screw_cell --screws 1                # the real thing, first screw only
    ros2 run screw_tightening screw_cell                           # all 4 screws
    ros2 run screw_tightening screw_cell --proud                   # 1-4 screws: drive only the ones sticking up

The run always STARTS by moving the arm to the home position (config.HOME_JOINTS), from wherever it is. That
first move is checked only against the table height (the ring is not known yet). From home the ring and table
must be in the camera's view.
Needs: robot drivers, the charuco_servo launch file (move_group, TF, static_tf_transform; `cameras:=false`
if the ZED already runs), SB_ROBOT_TOKEN (not for --dry-run), the screwdriver on the network.
The live nodes (screw_detector, ring_guided_live, screw_order_live) are NOT needed; they can keep running
for Foxglove. This script does the same steps in-process, on frames taken while the arm stands still.

Steps
  1. move to the home position (one joint-space move, nearest turn, slow)
  2. find the ring (depth, averaged); hover the bit tip 100 mm above the centre of its top face
  3. find the screw heads (ring_guided_live's detector + depth, averaged), IDs, drive order (screw_order, cross)
     Default: 4 screws, all driven. With --proud: 1-4 screws, the rest empty holes (detect_screws_and_holes), and
  3b. (--proud only; --no-seat-check skips it) screw state check: look at the ring from two sides (config.SEAT_VIEW_A / _B), measure
     each head's height (perception.screw_states -> seat_check), drive only the PROUD screws (screw_order.drive_order);
     seated, empty and unknown ones are skipped. Needs at least 2 seated screws (they are the height reference).
     Then plan every screw before moving
  4. for each screw, in that order:
       at hover (100 mm above the ring)
         1. new images: find the heads again, confirm where this screw is now    (Cell.confirm_screws)
         2. move sideways until the bit is over it                               (Cell.approach)
         3. the live tracker finds it       (needs `ros2 run screw_align screw_tracker`; --no-align goes without)
         4. straight down at 20 mm/s to 20 mm above the head, the tracker watching
         5. down at 2 mm/s to 4 mm above the head, correcting sideways           (LiveAlign.lower)
         6. bit less than 1 mm off centre?
       then
         7. start the screwdriver, arm still for 1 s                             (Cell.tighten)
         8. down at 1.2 mm/s until the controller reports a tightening result (or 18 mm)
         9. screwdriver off, straight up 50 mm, back to hover
     If anything in 1-6 fails: straight up, back to hover, try the same screw again. After 3 tries the screw is
     skipped. Once the screwdriver has started there is no second try.           (Cell.drive_screw)
  5. home; print "x/y screws tightened" and the time taken

ONE external-control session is open from just after the home check until the end (or an error). Between
motions the arm holds its position and keeps being streamed at 200 Hz, also while the cameras are read, MoveIt
is asked for plans and the tool is started or stopped (see CellMover). There is a pause (--pause, 1 s) between motions.
"""
import argparse
import math
import sys
import time
from dataclasses import replace

import numpy as np
import rclpy

from charuco_servo.charuco_pose import closest_yaw
from charuco_servo.move_to_charuco import robot_token
from screw_perception.geometry import frame_from_normal
from screw_perception.screw_heads import HEAD_HEIGHT
from screw_perception.screw_order import drive_order, order_heads
from screw_perception.seat_check import summary as seat_summary
from screw_tightening import config
from screw_tightening.errors import TryAgain
from screw_tightening.motion import CellMover, clearance_plane
from screw_tightening.perception import (Camera, detect_part, detect_screws, detect_screws_and_holes, look,
                                         publish_order_image, screw_states)
from screw_tightening.screwdriver import ResultWatcher, Screwdriver, stop_tool, tightening_host
from screw_tightening.vision_process import VisionProcess


def ring_motion(old, new):
    """Best rigid motion (turn about vertical + shift) taking the points `old` onto `new` (same order).
    Returns (turn in rad, worst leftover distance in m, shift of the middle in m)."""
    a, b = np.array(old)[:, :2], np.array(new)[:, :2]
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    h = (a - ca).T @ (b - cb)
    turn = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    c, s = math.cos(turn), math.sin(turn)
    fit = (a - ca) @ np.array([[c, s], [-s, c]]) + cb
    return turn, float(np.max(np.linalg.norm(fit - b, axis=1))), float(np.linalg.norm(cb - ca))


def same_screws(known, heads, log=None, anchor=None):
    """Which newly seen position is which. known: {hole id: last known point}; heads: the 4 holes (screws and empty
    holes) as detect_screws_and_holes gives them.

    Both go round the ring in the same direction, so there are only as many ways to pair them up as there are screws
    (the ring turned by 0, 1, 2 ... holes). The loose ring PIVOTS about the screw being driven (11 Dec: ~23 deg, which
    moves the opposite screw 24 mm), so distance is the wrong test. Each pairing is fitted as one rigid motion of the
    ring; the pairing with the least turn wins (the others need 90 deg more). Returns {screw id: new point}.
    anchor: id of the screw driven since the last look. The ring pivots about it, so it barely moves; when the turn
    stays within MAX_ANCHOR_MOVE in another pairing than the least-turn one, the ring turned past 45 deg and that
    pairing is used instead."""
    ids, points = sorted(known), [h.point for h in sorted(heads, key=lambda h: h.angle_deg)]
    if len(points) != len(ids):
        raise TryAgain(f"{len(points)} screws seen, expected {len(ids)}")
    ways = [dict(zip(ids, points[k:] + points[:k])) for k in range(len(ids))]
    fits = [ring_motion([known[i] for i in ids], [way[i] for i in ids]) for way in ways]
    best = int(np.argmin([abs(f[0]) for f in fits]))
    turn, leftover, shift = fits[best]
    moved = max(float(np.linalg.norm(ways[best][i] - known[i])) for i in ids)
    text = (f"ring turned {math.degrees(turn):+.0f} deg, middle shifted {shift * 1000:.0f} mm, "
            f"furthest screw moved {moved * 1000:.0f} mm, fit off by {leftover * 1000:.1f} mm")
    if log is not None:
        log.info(f"screws since the last look: {text}")
    anchored = False
    if anchor in known:          # a 60 deg turn looks like -30 deg: only the pivot screw tells them apart
        stay = [float(np.linalg.norm(way[anchor] - known[anchor])) for way in ways]
        k = int(np.argmin(stay))     # a wrong pairing would move it ~42 mm (onto a neighbour's spot)
        if stay[k] < config.MAX_ANCHOR_MOVE and fits[k][1] <= config.MAX_RING_FIT and k != best:
            if log is not None:
                log.warn(f"ring turned {math.degrees(fits[k][0]):+.0f} deg: screws matched by screw {anchor}, "
                         f"the one just driven (moved {stay[k] * 1000:.1f} mm)")
            best, (turn, leftover, shift), anchored = k, fits[k], True
    if abs(turn) > config.MAX_RING_TURN and not anchored:
        raise TryAgain(f"{text}: turned more than {math.degrees(config.MAX_RING_TURN):.0f} deg, "
                       "not sure which screw is which")
    if leftover > config.MAX_RING_FIT:
        raise TryAgain(f"{text}: the four screws no longer fit the old pattern")
    if shift > config.MAX_RING_SHIFT:
        raise TryAgain(f"{text}: the ring moved too far")
    return ways[best]


def kind_of(head):
    """"screw" or "hole"; detect_screws' heads carry no kind: they are all screws."""
    return getattr(head, "kind", "screw")


class Cell:
    def __init__(self, node, mover, camera, driver, watcher):
        self.log = node.get_logger()
        self.mover, self.camera, self.driver, self.watcher = mover, camera, driver, watcher
        self.approach_height = config.APPROACH_HEIGHT
        self.max_travel = config.MAX_TRAVEL
        self.pause_s = config.PAUSE_S
        self.align = None                   # screw_tightening.live_align.LiveAlign (None = --no-align)
        self.proud = False                  # --proud: 1-4 screws + empty holes; False: 4 screws, all driven
        self.screws = {}                    # {hole id: last known point, base_link}: ALL 4 positions, screws and empty holes
        self.kinds = {}                     # {hole id: "screw" | "hole"}
        self.last_driven = None             # id of the screw the tool last ran on (the ring pivots about it)

    # ---------------- looking ----------------

    def go_home(self, dry_run):
        """The first step of every run: move to the home joints (unless the arm is already on them, < 0.5 deg).

        The ring is not known yet, so this move is only checked against the table height (config.TABLE_Z).
        Returns the joints at home (in a dry run: where the arm would be)."""
        mover = self.mover
        joints = mover.current_joints()
        off = [math.degrees(abs(a - b)) for a, b in zip(joints, config.HOME_JOINTS)]
        if max(off) <= math.degrees(config.HOME_TOLERANCE):
            self.log.info("The arm is already at the home position.")
            return joints
        self.log.info("Moving to the home position first (joint offsets in deg: "
                      + ", ".join(f"{o:.1f}" for o in off) + ").")
        table = (np.array([0.0, 0.0, config.TABLE_Z]), np.array([0.0, 0.0, 1.0]))
        plan = mover.plan_home(config.HOME_JOINTS, joints, table, config.HOME_SPEED, config.MAX_HOME_TURN)
        if dry_run:
            self.log.info("Dry run: the move home was planned, not run.")
            return plan.end
        mover.run(plan)
        self.pause()
        return mover.current_joints()

    def find_part(self):
        part = detect_part(self.camera)
        self.log.info(
            f"ring top face: centre ({part.center[0]:.3f}, {part.center[1]:.3f}, {part.center[2]:.3f}) m, "
            f"radius {part.radius * 1000:.0f} mm, {part.height * 1000:.0f} mm above the table, "
            f"screw axis = {config.SCREW_AXIS} ({math.degrees(math.acos(part.normal[2])):.1f} deg from vertical); "
            f"fits for comparison: table {math.degrees(part.table_tilt):.1f} deg, face {math.degrees(part.face_tilt):.1f} deg off it")
        return part

    def tip_orientation(self, part):
        """Bit axis = -face normal. The twist about it is free (round part): take the one that turns the wrist least."""
        R_goal = frame_from_normal(-part.normal)
        psi = closest_yaw(self.mover.ctrl_now()[:3, :3], R_goal, self.mover.T_ctrl_tip[:3, :3])
        c, s = math.cos(psi), math.sin(psi)
        return R_goal @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def detect(self, part, tries=None):
        """The 4 positions on the ring. Default: 4 screws (perception.detect_screws). --proud: 1-4 screws, the rest
        empty holes (perception.detect_screws_and_holes). Raises TryAgain if not found (a retry looks again)."""
        if not self.proud:
            return detect_screws(self.camera, part, log=self.log, tries=tries or 3 * config.SCREW_FRAMES)
        try:
            return detect_screws_and_holes(self.camera, part, log=self.log, tries=tries)
        except RuntimeError as error:
            raise TryAgain(str(error)) from error

    def find_screws(self, part):
        """The screws (1-4; empty holes left out) in drive order: cross pattern over the 4 holes, ccw, first = nearest
        the bit tip (screw_order.drive_order)."""
        holes = self.detect(part)
        self.screws = {h.id: h.point for h in holes}
        self.kinds = {h.id: kind_of(h) for h in holes}
        self.angles = {h.id: h.angle_deg for h in holes}      # the state check's side views keep these IDs
        tip = self.mover.tip_now()[:3, 3]
        if self.proud:
            order, _ = drive_order(holes, {h.id: "proud" for h in holes if h.kind == "screw"}, start_point=tip)
        else:
            order = order_heads(holes, mode="cross", start_point=tip)
        publish_order_image(self.camera, order)          # /screw_cell/debug/compressed
        lines = [f"  {'screw' if kind_of(h) == 'screw' else 'EMPTY hole'} {h.id}: ({h.point[0]:.3f}, {h.point[1]:.3f}, "
                 f"{h.point[2]:.3f}) m, {h.angle_deg:.0f} deg around the ring{' (rough)' if getattr(h, 'rough', False) else ''}"
                 for h in holes]
        self.log.info(f"{len(order)} screw(s) found:\n" + "\n".join(lines)
                      + f"\n  drive order: {[h.id for h in order]}")
        return order

    def confirm_screws(self, part, screw_id):
        """Step 1: look again from hover. The ring is loose and turns while a screw is driven, so every position is
        new; a screw is recognised by its last known position. Raises TryAgain if the screws are not found."""
        def ring_at(point):                  # the ring around `point`, its face at the same height as before
            return replace(part, center=point - ((point - part.center) @ part.normal) * part.normal)

        before = self.screws                 # all 4 holes, so their middle is the ring's centre
        try:                                 # first where the ring was last time
            holes = self.detect(ring_at(np.mean(list(before.values()), axis=0)), tries=config.SCREW_FRAMES)
            self.screws = same_screws(before, holes, self.log, self.last_driven)
        except TryAgain as why:              # then wherever the ring is now
            self.log.warn(f"{why}; looking for the ring again")
            holes = self.detect(ring_at(detect_part(self.camera).center))
            self.screws = same_screws(before, holes, self.log, self.last_driven)
        self.kinds = {i: next(kind_of(h) for h in holes if h.point is p) for i, p in self.screws.items()}
        if self.kinds[screw_id] != "screw":
            raise TryAgain(f"screw {screw_id} now looks like an empty hole")
        p = self.screws[screw_id]
        self.log.info(f"screw {screw_id}: now at ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) m, "
                      f"{np.linalg.norm(p - before[screw_id]) * 1000:.1f} mm from the last look")

    # ---------------- screw state check ----------------

    def plan_views(self, part, R_tip, start_joints):
        """The moves hover -> view A -> view B -> hover for the state check (planned, not run).
        The camera goes to config.SEAT_VIEW_A / _B (offsets from the ring centre along the image axes), the bit tip
        stays at the hover height with the usual orientation."""
        mover, n = self.mover, part.normal
        _, R_cam, t_cam = self.camera.grab_depth()            # where the camera is now (the arm stands still)
        T_cam = np.eye(4)
        T_cam[:3, :3], T_cam[:3, 3] = R_cam, t_cam
        T_ctrl_cam = np.linalg.inv(mover.ctrl_now()) @ T_cam
        R_ctrl = R_tip @ mover.T_ctrl_tip[:3, :3].T               # flange orientation for this tip orientation
        tip_to_cam = R_ctrl @ (T_ctrl_cam[:3, 3] - mover.T_ctrl_tip[:3, 3])
        R_cam_goal = R_ctrl @ T_ctrl_cam[:3, :3]

        def flat(v):
            v = v - (v @ n) * n
            return v / np.linalg.norm(v)
        ex, ey = flat(R_cam_goal[:, 0]), flat(R_cam_goal[:, 1])
        hover = part.center + config.HOVER_HEIGHT * n
        side = tip_to_cam - (tip_to_cam @ n) * n                  # camera beside the tip, horizontally

        def tip_for(view):
            return hover + view[0] * ex + view[1] * ey - side
        face = (part.center, n)
        a = mover.plan_joint_move("seat check: view A", tip_for(config.SEAT_VIEW_A), R_tip, start_joints, face,
                                  config.JOINT_SPEED)
        b = mover.plan_joint_move("seat check: view B", tip_for(config.SEAT_VIEW_B), R_tip, a.end, face,
                                  config.JOINT_SPEED)
        back = mover.plan_joint_move("seat check: back to hover", hover, R_tip, b.end, face, config.JOINT_SPEED)
        return a, b, back

    def check_states(self, part, R_tip, order):
        """Look from views A and B, judge every screw, keep only the proud ones. Ends back at hover.
        order: the screws (as find_screws gives them). Returns (screws to drive, in drive order; [(screw id, why)])."""
        mover, log = self.mover, self.log
        a, b, back = self.plan_views(part, R_tip, mover.current_joints())     # all planned before moving
        mover.run(a)
        self.pause()
        # screw or empty hole comes from straight above (find_screws); the side views only measure where each head is
        known, kinds = getattr(self, "angles", None), getattr(self, "kinds", None) or None
        view_a = look(self.camera, part, log=log, known=known, check_empty=False)
        mover.run(b)
        self.pause()
        view_b = look(self.camera, part, log=log, known=known or {h.id: h.angle_deg for h in view_a[0]},
                      check_empty=False)
        mover.run(back)
        self.pause()
        states, info = mover.compute(lambda: screw_states(view_a, view_b, kinds=kinds))

        # the state check numbers holes its own way: find the cell's screw at each hole
        screw_of = {}
        for hole in view_a[0]:
            near = min(order, key=lambda h: np.linalg.norm((h.point - hole.point)[:2]))
            if np.linalg.norm((near.point - hole.point)[:2]) < config.SEAT_MATCH:
                screw_of[hole.id] = near.id
        if len(set(screw_of.values())) != len(screw_of):
            raise RuntimeError("state check: two holes match the same screw; the ring moved? rerun")

        def name(hole_id):
            return f"screw {screw_of[hole_id]}" if hole_id in screw_of else f"hole {hole_id} (no screw found here at hover)"
        lines = []
        for hole_id, state in sorted(states.items()):
            rise = info["rise_mm"].get(hole_id)
            lines.append(f"  {name(hole_id)}: {state.upper()}" + ("" if rise is None else f", {rise:+.1f} mm above the reference"))
        log.info("screw state check:\n" + "\n".join(lines + [f"  note: {n}" for n in info["notes"]])
                 + f"\n  {seat_summary(states)}")

        holes = [replace(h, kind=kinds.get(h.id, h.kind)) if kinds else h for h in view_a[0]]   # straight above decides
        holes, skipped = drive_order(holes, states, start_point=mover.tip_now()[:3, 3])
        by_id = {h.id: h for h in order}
        drive, missing = [], []
        for hole in holes:
            if hole.id in screw_of:
                drive.append(by_id[screw_of[hole.id]])
            else:
                missing.append(hole.id)
        if missing:
            raise RuntimeError(f"state check: proud screw(s) at hole(s) {missing} do not match any screw found at hover; rerun")
        skipped = [(screw_of.get(hole_id, f"hole {hole_id}"), why) for hole_id, why in sorted(skipped.items())]
        log.info(f"drive order after the state check: {[h.id for h in drive]}"
                 + "".join(f"\n  skipping {'screw ' if isinstance(i, int) else ''}{i}: {why}" for i, why in skipped))
        return drive, skipped

    # ---------------- planning (nothing moves) ----------------

    def check_screw(self, head, part, R_tip, hover_joints, hover_point):
        """Before the first screw: can the arm reach this one, are all paths to it and back free? Raises if not."""
        mover, n, face = self.mover, part.normal, (part.center, part.normal)
        over_point = head.point + (config.HOVER_HEIGHT - HEAD_HEIGHT) * n       # 100 mm above the face
        approach = head.point + self.approach_height * n                        # tip just above the head
        deepest = approach - self.max_travel * n
        approach_h = HEAD_HEIGHT + self.approach_height                          # heights above the face
        name = f"check screw {head.id}"

        over = mover.plan_joint_move(f"{name}: over", over_point, R_tip, hover_joints, face, config.JOINT_SPEED)
        axis = mover.plan_axis(f"{name}: down", [over_point, approach, deepest], R_tip, over.end,
                               [clearance_plane(part.center, n, approach_h),
                                clearance_plane(part.center, n, approach_h - self.max_travel)])
        for i_stop in (axis.corners[1], axis.corners[2]):        # back to hover from the highest / deepest stop
            top = axis.index_up(i_stop, config.RETRACT_DISTANCE)
            mover.plan_joint_move(f"{name}: back to hover", hover_point, R_tip, axis.positions[top], face,
                                  config.JOINT_SPEED)

    # ---------------- doing ----------------

    def pause(self):
        self.mover.pause(self.pause_s)

    def drive_screw(self, screw_id, part, R_tip, hover_point, just_found):
        """Everything for one screw, starting and ending at hover. Returns (tightened, text).
        just_found: its position has just been measured, so the first try does not need to look again."""
        for attempt in range(1, config.MAX_TRIES + 1):
            try:
                if not (just_found and attempt == 1):
                    self.confirm_screws(part, screw_id)                  # step 1
                self.approach(screw_id, part, R_tip)                     # steps 2-6
            except TryAgain as error:
                why = str(error)
                self.log.warn(f"screw {screw_id}: try {attempt} of {config.MAX_TRIES} failed: {why}")
                self.back_to_hover(part, R_tip, hover_point)
                continue
            self.last_driven = screw_id                                  # from here on the ring may pivot about it
            return self.tighten(screw_id, part, R_tip, hover_point)      # steps 7-9
        return False, f"skipped after {config.MAX_TRIES} tries; the last one: {why}"

    def approach(self, screw_id, part, R_tip):
        """Steps 2-6: from hover to the bit centred just above the screw head. Raises TryAgain if that fails."""
        mover, align, n = self.mover, self.align, part.normal
        name, head = f"screw {screw_id}", self.screws[screw_id]          # head: top of the screw head

        # step 2: over the screw
        over = head + (config.HOVER_HEIGHT - HEAD_HEIGHT) * n
        mover.run(mover.plan_joint_move(f"{name}: over", over, R_tip, mover.current_joints(), (part.center, n),
                                        config.JOINT_SPEED))
        self.pause()

        # steps 3-4: the tracker finds the screw, then straight down
        low = self.approach_height if align is None else config.ALIGN_HEIGHT
        line = mover.plan_axis(f"{name}: lower", [over, head + low * n], R_tip, mover.current_joints(),
                               [clearance_plane(part.center, n, HEAD_HEIGHT + low)])
        lower = line.plan(f"{name}: lower", 0, len(line.positions) - 1, config.LOWER_SPEED)
        if align is None:                                                # --no-align: nothing watches
            mover.run(lower)
            self.pause()
            return
        align.start(mover, head, n)
        if mover.run(lower, stop=align.lost):
            raise TryAgain(f"lost sight of the screw on the way down ({align.why()})")
        self.pause()
        head = align.refit_head(mover, name, head, n)                    # step 4b: the real head, from parallax

        # step 5: slowly down, correcting sideways; step 6: centred?
        align.lower(mover, name, head, n, self.approach_height)
        self.pause()
        align.check(mover)

    def back_to_hover(self, part, R_tip, hover_point):
        """After a failed try: straight up from wherever the arm is, then to the hover pose."""
        mover, n = self.mover, part.normal
        self.pause()
        tip = mover.tip_at(mover.current_joints())
        height = float((tip - part.center) @ n)                          # above the ring's face
        if config.HOVER_HEIGHT - height > 0.001:
            up = mover.plan_axis("straight up", [tip, tip + (config.HOVER_HEIGHT - height) * n], R_tip,
                                 mover.current_joints(), [clearance_plane(part.center, n, height)])
            mover.run(up.plan("straight up", 0, len(up.positions) - 1, config.RETRACT_SPEED))
            self.pause()
        if np.linalg.norm(mover.tip_at(mover.current_joints()) - hover_point) > 0.001:
            mover.run(mover.plan_joint_move("back to hover", hover_point, R_tip, mover.current_joints(),
                                            (part.center, n), config.JOINT_SPEED))
            self.pause()

    def tighten(self, screw_id, part, R_tip, hover_point):
        """Steps 7-9; the bit is just above the screw head. Returns (tightened, text).
        The tool is disabled afterwards, whatever happens."""
        mover, driver, watcher, log, n = self.mover, self.driver, self.watcher, self.log, part.normal
        name = f"screw {screw_id}"
        here = mover.current_joints()
        tip = mover.tip_at(here)
        deepest = tip - self.max_travel * n
        deepest_h = float((deepest - part.center) @ n)          # height above the face (negative: below it)
        line = mover.plan_axis(f"{name}: feed", [tip, deepest], R_tip, here,
                               [clearance_plane(part.center, n, deepest_h)])
        feed = line.plan(f"{name}: feed", 0, len(line.positions) - 1, config.FEED_SPEED)

        before = None
        if driver is not None:
            def read_before():                     # a network call: must not block the arm stream
                try:
                    return driver.last_tightening()
                except Exception as error:
                    return error
            before = mover.hold_during(read_before)
            if isinstance(before, Exception):
                log.warn(f"could not read the last tightening: {before}")
                before = None
            watcher.arrived.clear()

        tool_on, stopped_early, outcome = False, False, (False, "tool not used (--no-tool)")
        try:
            if driver is not None:
                log.info("Starting the screwdriver (arm holds still).")
                tool_on = True                   # set first: if start() half-worked, still send disable
                watcher.mark_start()             # results report the time since this moment
                mover.hold_during(driver.start)
                mover.hold_during(lambda: time.sleep(config.SETTLE_S))
                stopped_early = mover.run(feed, stop=watcher.should_stop)
                tool_on = not mover.hold_during(lambda: stop_tool(driver, log))
                outcome = mover.hold_during(lambda: self.read_result(before, stopped_early))
            else:
                log.info("--no-tool: not feeding down (a bit that does not turn would push into the screw).")
            self.pause()

            # straight up along the screw axis from wherever the feed stopped (planned now: the tool is off)
            here = mover.current_joints()
            stop_tip = mover.tip_at(here)
            up = mover.plan_axis(f"{name}: retract", [stop_tip, stop_tip + config.RETRACT_DISTANCE * n], R_tip, here,
                                 [clearance_plane(part.center, n, deepest_h)])
            mover.run(up.plan(f"{name}: retract", 0, len(up.positions) - 1, config.RETRACT_SPEED))
        finally:
            if tool_on:
                stop_tool(driver, log)

        self.pause()
        back = mover.plan_joint_move(f"{name}: back to hover", hover_point, R_tip,
                                     mover.current_joints(), (part.center, part.normal), config.JOINT_SPEED)
        mover.run(back)
        self.pause()
        if driver is not None and watcher.lost.is_set():
            raise RuntimeError("lost the screwdriver result connection; stopping the run")
        return outcome

    def read_result(self, before, stopped_early):
        """Did the feed stop because a new, OK tightening result arrived? Returns (tightened, text)."""
        try:
            after = self.driver.last_tightening()
        except Exception as error:
            return False, f"could not read the tightening result ({error})"
        text = (f"{after['torque_nm']:.2f} Nm, {after['angle_deg']} deg, "
                f"{'OK' if after['ok'] else 'NOT OK'}")
        if not stopped_early or (before is not None and after["id"] == before["id"]):
            return False, "feed reached its travel limit with no new result"
        if not after["ok"]:
            return False, f"result NOT OK ({text})"
        return True, text


def print_summary(done, total, failed, seconds, skipped=()):
    print("\n==================== RESULT ====================")
    print(f"{len(done)}/{total} screws tightened")
    for screw_id, why in failed:
        print(f"  screw {screw_id} NOT tightened: {why}")
    for screw_id, why in skipped:
        print(f"  {'screw ' if isinstance(screw_id, int) else ''}{screw_id} not driven (state check): {why}")
    minutes, secs = divmod(int(round(seconds)), 60)
    print(f"Time: {minutes} min {secs} s")
    print("================================================")


def main():
    parser = argparse.ArgumentParser(description="Find the ring and tighten its screws.")
    parser.add_argument("--dry-run", action="store_true",
                        help="find the ring and plan the move to hover; move nothing (screws are only visible "
                             "from hover, so they are planned only if the home view happens to show them)")
    parser.add_argument("--no-tool", action="store_true", help="everything up to 4 mm above each screw, then back up; the screwdriver never starts")
    parser.add_argument("--screws", type=int, default=config.EXPECTED_SCREWS,
                        help="drive only the first N screws of the order (default: all; use 1 for a first test)")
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
                        help="watch each screw with the live tracker on the way down and centre the bit on it: ON by "
                             "default, needs `ros2 run screw_align screw_tracker` running; --no-align turns it off")
    parser.add_argument("--proud", action="store_true",
                        help="1-4 screws: find screws and empty holes, look from two sides, and drive only the screws "
                             "that stick up (needs at least 2 seated ones). Without it: all 4 screws are driven")
    parser.add_argument("--seat-check", action=argparse.BooleanOptionalAction, default=True,
                        help="only with --proud: --no-seat-check skips the look from two sides and drives every screw found")
    parser.add_argument("--align-speed", type=float, default=0.003, help="live alignment: max sideways speed, m/s (max 0.005)")
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    if not 0 < args.feed_speed <= 0.005:
        sys.exit("--feed-speed must be in (0, 0.005] m/s")
    if not 0.003 <= args.approach_height <= 0.02:
        sys.exit("--approach-height must be 0.003..0.02 m")
    if not 0.005 <= args.max_travel <= 0.03:
        sys.exit("--max-travel must be 0.005..0.03 m")
    if not 0 <= args.pause <= 10:
        sys.exit("--pause must be 0..10 s")
    if args.screws < 1:
        sys.exit("--screws must be at least 1")
    seat_check = args.proud and args.seat_check
    config.JOINT_SPEED = min(args.speed, 0.3)
    config.FEED_SPEED = args.feed_speed

    token = None if args.dry_run else robot_token()
    use_tool = not (args.dry_run or args.no_tool)
    driver = Screwdriver(tightening_host()) if use_tool else None
    watcher = ResultWatcher(driver.host) if use_tool else None

    rclpy.init()
    node = rclpy.create_node("screw_cell")
    log = node.get_logger()
    if watcher is not None:
        watcher.log = log                        # each tightening result is logged the moment it arrives
    mover = CellMover(node, token)
    done, failed, skipped, total, started = [], [], [], 0, time.monotonic()
    finished = False
    vision = VisionProcess()                     # the image work runs in its own process (vision_process.py)
    try:
        vision.start()                           # loads while we wait for the camera
        mover.spin_for(1.0)                      # fill the TF buffer
        mover.load_tool_frames()
        camera = Camera(mover, vision)
        camera.wait_ready()
        vision.wait_ready()                      # before the session: nothing streams yet
        cell = Cell(node, mover, camera, driver, watcher)
        cell.proud = args.proud
        log.info("Mode: " + ("--proud (1-4 screws" + (", only the ones sticking up)" if seat_check else ", no state check)")
                               if args.proud else "all 4 screws (--proud drives only the ones sticking up)"))
        cell.approach_height, cell.max_travel, cell.pause_s = args.approach_height, args.max_travel, args.pause
        if args.align and not args.dry_run:
            from screw_tightening.live_align import LiveAlign      # not imported with --no-align
            cell.align = LiveAlign(node, min(args.align_speed, 0.005), log)
            cell.align.check_tracker(mover)                         # before the session: plain spinning

        # 1-2. home, ring, hover
        mover.warm_up()                          # MoveIt clients must exist before the session opens
        if use_tool:
            watcher.start()                      # network call (~0.5 s): do it BEFORE the session, nothing streams yet
        if not args.dry_run:
            mover.open_session(mover.current_joints())   # the ONE session: open until the end of the run
            log.info("External-control session open; the arm is held where it is.")
        home_joints = cell.go_home(args.dry_run)         # moves home first if the arm is not there
        part = cell.find_part()
        R_tip = cell.tip_orientation(part)
        hover_point = part.center + config.HOVER_HEIGHT * part.normal
        face = (part.center, part.normal)
        to_hover = mover.plan_joint_move("to hover", hover_point, R_tip, home_joints, face, config.JOINT_SPEED)
        if args.dry_run:
            log.info("Dry run: the arm stays at home, so the screws are looked for from the home view.")
            hover_joints = to_hover.end
            if seat_check:
                cell.plan_views(part, R_tip, hover_joints)   # can the arm reach the two views? (camera offset from home)
                log.info("Dry run: the state-check views A and B were planned and checked.")
        else:
            mover.run(to_hover)
            cell.pause()                        # let the arm settle before looking again
            hover_joints = mover.current_joints()

        # 3. screws, seen from the hover pose (closer, so larger in the image); plan everything first
        try:
            order = cell.find_screws(part)
        except RuntimeError as error:
            if not args.dry_run:
                raise
            log.warn(str(error))                 # from home the heads are too small for the detector
            log.info("Dry run: screws can only be found from the hover pose, so the per-screw moves were "
                     "not planned. Ring detection and the move to hover were planned and checked.")
            return
        if seat_check and not args.dry_run:
            order, skipped = cell.check_states(part, R_tip, order)
        order = order[:args.screws]
        total = len(order)
        if not order:
            log.warn("nothing to drive: no screw was found sticking up" if seat_check else "nothing to drive")
        for head in order:
            cell.check_screw(head, part, R_tip, hover_joints, hover_point)
        mover.plan_home(config.HOME_JOINTS, hover_joints, face, config.JOINT_SPEED)   # check only
        if args.dry_run:
            log.info("Dry run: everything planned and path-checked, nothing moved.")
            return

        # 4. screws, one by one
        for k, screw_id in enumerate([head.id for head in order], start=1):
            log.info(f"===== screw {screw_id} ({k}/{total}) =====")
            tightened, why = cell.drive_screw(screw_id, part, R_tip, hover_point, just_found=(k == 1 and not seat_check))
            if tightened:
                done.append(screw_id)
            else:
                failed.append((screw_id, why))
            log.info(f"screw {screw_id}: {'tightened, ' if tightened else 'NOT tightened: '}{why}")

        # 5. home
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
        if not args.dry_run and (total or skipped):
            if not finished:
                print("\nRUN DID NOT FINISH: the arm may not be at home.")
            print_summary(done, total, failed, time.monotonic() - started, skipped)


if __name__ == "__main__":
    main()
