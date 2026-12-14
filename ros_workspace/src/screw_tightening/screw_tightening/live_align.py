"""Watching the screw with the live tracker while the bit goes down. On by default; `screw_cell --no-align` turns it off.

The tracker is a separate program that must be running: `ros2 run screw_align screw_tracker`. It looks for one screw
head in every camera image (up to 15 per second) and sends what it sees on /screw_align/state.

  LiveAlign.start(...)   step 3: tell the tracker which screw, wait until it sees it
  LiveAlign.lost()       step 4: True when there was no good sighting for config.LOST_S (0.5 s)
  LiveAlign.lower(...)   step 5: 20 mm -> 4 mm above the head. config.CORRECT_WHILE_LOWERING:
                           False = centre at 20 mm (under 0.3 mm for 1 s), then straight down
                           True  = correct sideways all the way down
  LiveAlign.check()      step 6: is the bit centred well enough to start the screwdriver?
All of them raise TryAgain when this try has failed; the cell then goes back to hover.

A GOOD SIGHTING: the tracker found the head in the newest image, with enough confidence (AlignConfig.min_conf, 0.35),
within config.MAX_SCREW_SHIFT (3 mm) of the centre that was confirmed at hover.
"""
import time

import numpy as np
from geometry_msgs.msg import PoseStamped

from charuco_servo.charuco_pose import rot_to_quat
from screw_align.servo import AlignConfig, StateListener, _Commanded, _goal_and_error, _Log
from screw_perception.geometry import frame_from_normal
from screw_tightening import config
from screw_tightening.errors import TryAgain
from screw_tightening.head_fit import fit_head

TARGET_TOPIC = "/screw_align/target"


class Sight(StateListener):
    """Judges every message of the tracker: is it a good sighting of the screw we asked for?"""

    def __init__(self, node, min_conf):
        super().__init__(node, kind="screw")
        self.min_conf = min_conf
        self.watch(None)

    def watch(self, head):
        """From now on, look for the screw whose head top is at `head` (base_link)."""
        self.head = None if head is None else np.asarray(head, float)
        self.good = None                        # the newest message if it was a good sighting, else None
        self.why = "no message from the tracker yet"
        self.shift = 0.0                        # m, how far the screw is seen from where it was confirmed at hover
        self.rays = []                          # (camera centre, point on the target plane) of every good sighting
        self.good_time = self.alive_time = time.monotonic()

    def _on(self, msg):
        super()._on(msg)                        # fills self.latest
        if self.latest is None or self.head is None:
            return
        self.good, self.shift = None, 0.0
        self.why = self._judge(self.latest)
        if self.why is None:
            self.good, self.good_time = self.latest, time.monotonic()
            if "cam" in self.latest and "meas" in self.latest:      # trackers from 11 Dec on
                self.rays.append((self.latest["cam"], self.latest["meas"]))

    def _judge(self, s):
        """None = a good sighting, else the reason why it is not."""
        sent = s.get("target_sent")
        if s.get("kind") != "screw" or sent is None or np.linalg.norm(np.array(sent) - self.head) > 1e-4:
            return "the tracker has not switched to this screw"
        if "lost_frames" not in s:              # it could not work on the image at all (no camera pose, ...)
            return s.get("status", "the tracker has no image")
        self.alive_time = time.monotonic()
        if not s["ok"] or s["lost_frames"] > 0 or s.get("conf") is None or s["conf"] < self.min_conf:
            return s.get("status", "head not seen")
        if s.get("track") == "rejected":
            return "a head was seen, but not where the screw should be"
        n = np.array(s["normal"])
        off = np.array(s["target"]) - self.head
        shift = float(np.linalg.norm(off - n * (n @ off)))
        if shift > config.MAX_SCREW_SHIFT:
            self.shift = shift
            return f"screw seen {shift * 1000:.1f} mm from the centre confirmed at hover"
        return None

    def lost(self):
        now = time.monotonic()
        if now - self.alive_time > config.TRACKER_SILENT_S:
            raise RuntimeError(f"the live tracker has not processed an image for {config.TRACKER_SILENT_S:.0f} s "
                               f"({self.why}); is screw_tracker running and the camera on?")
        return now - self.good_time > config.LOST_S


class LiveAlign:
    def __init__(self, node, max_speed, log):
        self.node, self.log = node, log
        self.cfg = AlignConfig(max_speed=max_speed)
        self.sight = Sight(node, self.cfg.min_conf)
        self.last_error = None                  # m, sideways distance bit - screw at the last good sighting
        self.pub = node.create_publisher(PoseStamped, TARGET_TOPIC, 5)

    def check_tracker(self, mover, seconds=5.0):
        """Before the session: is screw_tracker running, in screw mode?"""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            mover.spin_for(0.1)
            state = self.sight.latest
            if state is not None and state.get("kind") != "screw":
                raise RuntimeError("the running screw_tracker is not in screw mode (it is "
                                   f"'{state.get('kind')}'); restart it as `ros2 run screw_align screw_tracker`")
            if state is not None:
                return
        raise RuntimeError("live alignment needs the tracker: start `ros2 run screw_align screw_tracker` first "
                           "(or use --no-align)")

    # ---------------- step 3: find the screw ----------------

    def send_target(self, head, n):
        m = PoseStamped()
        m.header.frame_id = "base_link"
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, head)
        q = rot_to_quat(frame_from_normal(n))
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = map(float, q)
        self.pub.publish(m)

    def start(self, mover, head, n):
        """Tell the tracker which screw to watch; wait (arm holds) until it has a good sighting."""
        self.last_error = None
        self.sight.watch(head)
        self.send_target(head, n)
        end = time.monotonic() + config.LOCK_S
        while self.sight.good is None:
            if time.monotonic() > end:
                self.sight.lost()                    # raises if the tracker is dead rather than just not seeing it
                raise TryAgain(f"the live tracker did not find the screw ({self.sight.why})")
            mover.hold_spin(0.05)

    # ---------------- step 4b: where is the head really? ----------------

    def refit_head(self, mover, name, head, n):
        """At ALIGN_HEIGHT, after the descent from hover: triangulate the head from the sightings collected on the way
        down (head_fit.py). The tracker's plane was face + HEAD_HEIGHT; a head that sticks up (11 Dec logs: 2-6.5 mm)
        makes it aim ~0.5 mm sideways per mm, and makes "4 mm above the head" too low.
        Returns the head to use from now on (the old one if the fit is not trusted or config.HEAD_FROM_RAYS is off)."""
        rays = list(self.sight.rays)
        if not rays:
            self.log.warn(f"[{name}] head height not measured: the tracker sends no lines of sight "
                          "(restart screw_tracker after the 11 Dec build)")
            return head
        fit = fit_head([r[0] for r in rays], [r[1] for r in rays], head, n)
        if fit is None:
            self.log.warn(f"[{name}] head height not measured: {len(rays)} sightings, too few")
            return head
        side = fit.point - head
        side = side - n * float(n @ side)
        text = (f"head {fit.offset * 1000:+.1f} +- {fit.sigma * 1000:.1f} mm from the assumed height, "
                f"{np.linalg.norm(side) * 1000:.1f} mm sideways from where it was seen at hover; {fit.used}/{len(rays)} "
                f"sightings over {fit.baseline * 1000:.0f} mm of camera travel, scatter {fit.rms * 1000:.2f} mm")
        why = None
        if fit.used < config.HEAD_FIT_MIN_RAYS:
            why = "too few sightings"
        elif fit.baseline < config.HEAD_FIT_MIN_BASELINE:
            why = "the camera did not move far enough"
        elif fit.sigma > config.HEAD_FIT_MAX_SIGMA:
            why = "too uncertain"
        elif abs(fit.offset) > config.HEAD_FIT_MAX_OFFSET:
            why = f"more than {config.HEAD_FIT_MAX_OFFSET * 1000:.0f} mm off: not believed"
        if why is not None or not config.HEAD_FROM_RAYS:
            self.log.warn(f"[{name}] {text}; NOT used ({why or 'config.HEAD_FROM_RAYS is off'})")
            return head
        self.log.info(f"[{name}] {text}; using it")
        self.start(mover, fit.point, n)          # the tracker now cuts its lines of sight with the real head plane
        return fit.point

    # ---------------- step 4: on the way down to 20 mm ----------------

    def lost(self):
        """For mover.run(stop=...): checked every 5 ms while the arm moves."""
        return self.sight.lost()

    def why(self):
        return self.sight.why or "no new sighting"

    # ---------------- step 5: 20 mm -> 4 mm ----------------

    def _measure(self, mover):
        """(goal, sideways vector bit -> screw) from the newest sighting, or (None, None). Updates last_error."""
        obs = self.sight.good
        if obs is None or self.sight.lost():
            return None, None
        tip = mover.tip_now()[:3, 3]
        goal, side, _ = _goal_and_error(obs, self.sight, self.cfg, tip, tip)
        self.last_error = float(np.linalg.norm(side))
        return goal, side

    def lower(self, mover, name, head, n, end_height):
        """Slowly down to `end_height` above the head. The bit only goes down while the last known error is under
        config.START_MAX_ERROR (1 mm); while the screw is in view it is also moved sideways onto it.

        With config.CORRECT_WHILE_LOWERING False: it first stays at this height and is centred (error under
        config.AIM_MAX_ERROR for config.AIM_SETTLE_S), then goes straight down, watched but not corrected."""
        sight, cfg, log = self.sight, self.cfg, self.log
        arm, record = _Commanded(mover), _Log(name, "lower")
        dt = 1.0 / cfg.rate_hz
        side_start = arm.p.copy()
        began = off_since = time.monotonic()         # off_since: when the error last became 1 mm or more
        hidden, step = False, 0
        aimed, aimed_since = config.CORRECT_WHILE_LOWERING, None     # aimed: it may go down

        while True:
            height = float((arm.p - head) @ n)
            goal, side = self._measure(mover)
            lost = sight.lost()
            error = self.last_error
            centred = error is not None and error < config.START_MAX_ERROR
            error_text = "never measured" if error is None else f"{error * 1000:.2f} mm"

            # --- reasons to give up this try
            if sight.shift > 0:
                raise TryAgain(f"{sight.why} ({height * 1000:.1f} mm above the head)")
            if lost and not (centred and aimed):
                raise TryAgain(f"lost sight of the screw {height * 1000:.1f} mm above the head, last error "
                               f"{error_text} ({self.why()})")
            if error is not None and error > cfg.max_err:
                raise TryAgain(f"the bit is {error_text} off the screw")
            if centred:
                off_since = time.monotonic()
            elif time.monotonic() - off_since > config.CORRECT_S:
                raise TryAgain(f"could not centre the bit in {config.CORRECT_S:.0f} s (error {error_text})")
            if not aimed:                                # still centring at the start height
                if side is None or error >= config.AIM_MAX_ERROR:
                    aimed_since = None
                elif aimed_since is None:
                    aimed_since = time.monotonic()
                elif time.monotonic() - aimed_since >= config.AIM_SETTLE_S:
                    aimed = True
                    log.info(f"[{name}] centred at {height * 1000:.1f} mm: error {error_text}; going straight down")
                if not aimed and time.monotonic() - began > config.AIM_S:
                    raise TryAgain(f"could not centre the bit in {config.AIM_S:.0f} s (error {error_text})")
            elif not config.CORRECT_WHILE_LOWERING and time.monotonic() - off_since > 1.0:
                raise TryAgain(f"the bit is {error_text} off the screw {height * 1000:.1f} mm above the head")
            if time.monotonic() - began > config.LIVE_LOWER_S:
                raise TryAgain(f"still {height * 1000:.1f} mm above the head after {config.LIVE_LOWER_S:.0f} s")

            # --- log when the bit hides the screw, and when it comes back
            if lost and not hidden:
                log.info(f"[{name}] lost sight of the screw {height * 1000:.1f} mm above the head "
                         f"({self.why()}); last error {error_text}, going straight down")
            elif hidden and side is not None:
                log.info(f"[{name}] the screw is in view again at {height * 1000:.1f} mm, error {error_text}")
            hidden = lost or (hidden and side is None)
            record.row(step, None if side is None else error, None if side is None else sight.good, goal,
                       mover.tip_now()[:3, 3], f"height {height * 1000:.2f}" + (" not seen" if side is None else ""))
            if step % 10 == 0:
                log.info(f"[{name}] {height * 1000:.1f} mm above the head, error {error_text}"
                         + ("" if side is not None else " (not in view)"))

            # --- arrived?
            if height <= end_height + 1e-5:
                log.info(f"[{name}] {height * 1000:.1f} mm above the head, error {error_text}"
                         + ("" if side is not None else " (last one seen)"))
                if config.FINAL_AIM and not config.CORRECT_WHILE_LOWERING:
                    self._final_aim(mover, name, arm, record, step, height)
                return

            # --- one small step (0.1 s): sideways onto the screw, and down if centred
            move = np.zeros(3)
            correct = config.CORRECT_WHILE_LOWERING or not aimed
            if correct and side is not None and error > 0.5 * cfg.tol:           # tiny errors: leave it, don't dither
                move += side * min(cfg.gain * dt, cfg.max_speed * dt / error)
            if centred and aimed:
                move -= min(config.LIVE_LOWER_SPEED * dt, height - end_height) * n
            off = arm.p + move - side_start
            if np.linalg.norm(off - n * (n @ off)) > cfg.box:
                raise TryAgain(f"the correction is more than {cfg.box * 1000:.0f} mm sideways")
            if np.any(move):
                arm.move_to(arm.p + move, dt, cfg)
            else:
                mover.hold_spin(dt)
            step += 1

    def _final_aim(self, mover, name, arm, record, step, height):
        """At the start height: centre once more, sideways only (the bit does not go down).

        Why (11 Dec): centred to 0.06-0.09 mm at 20 mm, the uncorrected straight descent drifted to 0.18-0.33 mm at
        4 mm, mostly in one direction (correcting all the way down, 10 Dec evening, ended at 0.03-0.13 mm).
        If the head is hidden, the last error stands and check() decides as before."""
        cfg, sight, log = self.cfg, self.sight, self.log
        dt = 1.0 / cfg.rate_hz
        began, since, side_start = time.monotonic(), None, arm.p.copy()
        while True:
            goal, side = self._measure(mover)
            if sight.shift > 0:
                raise TryAgain(f"{sight.why} ({height * 1000:.1f} mm above the head)")
            if side is None:
                log.info(f"[{name}] final centring skipped: screw not in view ({self.why()})")
                return
            error = self.last_error
            if error > cfg.max_err:
                raise TryAgain(f"the bit is {error * 1000:.2f} mm off the screw")
            now = time.monotonic()
            if error < config.FINAL_AIM_MAX_ERROR:
                since = since or now
                if now - since >= config.AIM_SETTLE_S:
                    log.info(f"[{name}] final centring at {height * 1000:.1f} mm: error {error * 1000:.2f} mm "
                             f"after {now - began:.1f} s")
                    return
            else:
                since = None
            if now - began > config.CORRECT_S:
                log.warn(f"[{name}] final centring: still {error * 1000:.2f} mm after {config.CORRECT_S:.0f} s")
                return                                   # check() still refuses anything over 1 mm
            record.row(step, error, sight.good, goal, mover.tip_now()[:3, 3], f"height {height * 1000:.2f} final")
            step += 1
            if error > config.FINAL_AIM_DEADBAND:
                move = side * min(cfg.gain * dt, cfg.max_speed * dt / error)
                off = arm.p + move - side_start
                if np.linalg.norm(off) > cfg.box:
                    raise TryAgain(f"the correction is more than {cfg.box * 1000:.0f} mm sideways")
                arm.move_to(arm.p + move, dt, cfg)
            else:
                mover.hold_spin(dt)

    # ---------------- step 6: good enough to start? ----------------

    def check(self, mover):
        """The error now, or the last one seen if the bit hides the head. TryAgain if it is not under 1 mm."""
        if self.sight.shift > 0:
            raise TryAgain(self.sight.why)
        _, side = self._measure(mover)
        text = "unknown" if self.last_error is None else f"{self.last_error * 1000:.2f} mm"
        if self.last_error is None or self.last_error >= config.START_MAX_ERROR:
            raise TryAgain(f"error {text} at the start height (must be under {config.START_MAX_ERROR * 1000:.0f} mm)")
        self.log.info(f"Centred: error {text}{'' if side is not None else ' (last one seen)'}.")
