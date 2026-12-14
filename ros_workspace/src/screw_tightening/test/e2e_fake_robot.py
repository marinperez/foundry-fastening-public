"""End-to-end with a FAKE Power Focus (localhost), a simulated arm, camera and live tracker. Real cell, real streaming
loop, real early stop. No robot: nothing is published to it. Needs only MoveIt (/compute_ik, /compute_fk).

  SCENARIO=normal SCREWS=4 /usr/bin/python3 test/e2e_fake_robot.py

The fake bit is really 2 mm off to the side of where the arm thinks it is, so the sideways correction has work to do.
SCENARIO (what goes wrong; "once" = only on the first try):
  normal    nothing                                    noalign  same, with --no-align
  high      sight lost 50 mm up, once                  hidden   bit hides the head below 12 mm
  offhidden screw slips 2.8 mm, then hidden, once        jump     screw slips 5 mm below 15 mm, once
  stuck     correcting never helps (all tries)         flicker  hidden 12-9 mm, then back in view, 0.6 mm off
  ringmove  the ring moves 7 mm after each screw       noscrews after the first screw no screws are found at hover
  notool    same as normal, with --no-tool
  silent    the tracker dies 50 mm up                  blink    0.3 s without a sighting (must not matter)
  proud     every head stands 4 mm above face + HEAD_HEIGHT (11 Dec: 2-6.5 mm): the tracker's point is off sideways
            until the cell triangulates the head (head_fit.py). "TRUE miss" lines = where the bit really is.
"""


def main():
    import os, socket, sys, threading, time
    import numpy as np
    import charuco_servo.charuco_screwing as cs
    import screw_tightening.screwdriver as sd
    import screw_tightening.screwing_cell as cell_mod
    import screw_tightening.motion as motion

    # ---------------- fake controller ----------------
    HEADER = 20
    def frame(mid, rev="001", data=""):
        return (f"{HEADER + len(data):04d}{mid}{rev}".ljust(HEADER) + data).encode() + b"\x00"
    state = {"id": 6, "subs": [], "log": []}
    def result_data():
        d = [" "] * 100
        d[2:12] = list("%010d" % state["id"]); d[52] = "1"; d[61:67] = list("000200"); d[69:74] = list("00123")
        d[76:95] = list("2026-12-09:03:00:00")
        return "".join(d)
    def serve(conn):
        buf = b""
        while True:
            try: data = conn.recv(4096)
            except OSError: return
            if not data: return
            buf += data
            while b"\x00" in buf:
                msg, buf = buf.split(b"\x00", 1); mid = msg[4:8].decode(); state["log"].append(mid)
                time.sleep(0.25)                      # a slow controller: ~0.25 s per reply, like the real one (~0.4 s per call)
                if mid == "0001": conn.sendall(frame("0002", "003"))
                elif mid in ("0043", "0042", "0060", "0062", "0003", "9999"):
                    if mid == "0060": state["subs"].append(conn)
                    if mid not in ("0062", "0003", "9999"): conn.sendall(frame("0005", data=mid))
                elif mid == "0224":
                    conn.sendall(frame("0005", data=mid))
                    def finish():
                        time.sleep(3.0); state["id"] += 1
                        for c in state["subs"]: c.sendall(frame("0061", data=result_data()))
                    threading.Thread(target=finish, daemon=True).start()
                elif mid == "0064": conn.sendall(frame("0065", data=result_data()))
    server = socket.socket(); server.bind(("127.0.0.1", 0)); server.listen(5)
    def accept():
        while True:
            c, _ = server.accept(); threading.Thread(target=serve, args=(c,), daemon=True).start()
    threading.Thread(target=accept, daemon=True).start()
    cs.OPEN_PROTOCOL_PORT = sd.OPEN_PROTOCOL_PORT = server.getsockname()[1]
    os.environ["SB_TIGHTENING_HOST"] = "127.0.0.1"; os.environ["SB_ROBOT_TOKEN"] = "FAKE"

    # ---------------- fake camera, simulated arm ----------------
    SCENARIO = os.environ.get("SCENARIO", "normal")
    d = np.load('/home/foundry/robot_starter/rgbd_capture.npz')
    d = {k: d[k] for k in ('depth', 'color', 'K', 'T_world_frame')}      # unpack once, not at every frame
    T = d['T_world_frame']
    SHIFT = np.array([0.478, 0.494, 0.0])
    if os.environ.get("HIDE"):                # HIDE=2,3: paint those screws out of the image (1-4 by angle): fewer screws
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from types import SimpleNamespace
        from test_holes import paint_out
        from screw_perception import pipeline
        from screw_tightening import config as cfg
        from screw_tightening.perception import find_holes_in_frame
        R0, t0 = T[:3, :3], T[:3, 3]
        res = pipeline.run(d['depth'], d['K'], R0, t0, pipeline.Params(min_top_height=cfg.MIN_TOP_HEIGHT,
                                                                       max_top_height=cfg.MAX_TOP_HEIGHT))
        part0 = SimpleNamespace(center=res.top_center, normal=res.top_n, d=res.top_d, radius=res.top_radius)
        img = np.ascontiguousarray(d['color'][:, :, ::-1])
        holes0, _, _ = find_holes_in_frame(img, d['depth'].shape, d['K'], R0, t0, part0)
        rng = np.random.default_rng(0)
        for k in [int(x) for x in os.environ["HIDE"].split(",")]:
            h = sorted(holes0, key=lambda h: h.angle_deg)[k - 1]
            paint_out(img, h, 12.0, rng, 20, d['K'], R0, t0, part0)
        d['color'] = np.ascontiguousarray(img[:, :, ::-1])
    class FakeCamera:
        K = d['K']
        def __init__(self, mover, vision): self.mover, self.vision, self.last_view, self.debug_images = mover, vision, None, []
        def publish_debug(self, jpeg):                    # keep the debug images; DEBUG_DIR=... saves them
            self.debug_images.append(jpeg)
            if os.environ.get("DEBUG_DIR") and jpeg:
                with open(os.path.join(os.environ["DEBUG_DIR"], f"debug_{len(self.debug_images):02d}.jpg"), "wb") as f:
                    f.write(jpeg)
        def wait_ready(self): pass
        def compute(self, fn, *args): return self.mover.compute(lambda: self.vision.run(fn, *args))
        def grab_depth(self):
            # JITTER=1: every frame's camera position is off by a few mm (the real "screw moves between frames" problem)
            self.mover.spin_for(0.05)
            # (only once the screws are being looked at: the colour image is only grabbed for screw detection)
            jitter = (np.random.default_rng().normal(0, 0.003, 3) * [1, 1, 0]
                      if os.environ.get("JITTER") and getattr(self, "looking_at_screws", False) else 0)
            return d['depth'], T[:3, :3], T[:3, 3] + SHIFT + sim_ring_shift() + jitter
        def grab_color(self):
            self.looking_at_screws = True
            self.mover.spin_for(0.05)
            if SCENARIO == "noscrews" and state["id"] > 6:
                return np.zeros_like(d['color'])
            return np.ascontiguousarray(d['color'][:, :, ::-1])
    def sim_ring_shift():
        return np.array([0.005, 0.005, 0]) * (state["id"] - 6) if SCENARIO == "ringmove" else np.zeros(3)

    # forward kinematics from the URDF (the fake tracker cannot ask MoveIt from inside a callback)
    import json, xml.etree.ElementTree as ET
    def axis_rot(a, angle):
        a = a / np.linalg.norm(a); X = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        return np.eye(3) + np.sin(angle) * X + (1 - np.cos(angle)) * X @ X
    def rpy_to_rot(r):
        return axis_rot(np.array([0, 0, 1.]), r[2]) @ axis_rot(np.array([0, 1., 0]), r[1]) @ axis_rot(np.array([1., 0, 0]), r[0])
    urdf = ET.parse('/home/foundry/ros_workspace/src/standard_bots_description/urdf/ro1_core.urdf').getroot()
    by_child = {j.find('child').get('link'): j for j in urdf.findall('joint')}
    chain, link = [], "tool0"
    while link != "base_link":
        chain.insert(0, by_child[link]); link = by_child[link].find('parent').get('link')
    def vec(e, key): return np.array([float(x) for x in (e.get(key) if e is not None and e.get(key) else "0 0 0").split()])
    T_tip = np.eye(4); T_tip[:3, 3] = [-0.0715, -0.0010, 0.1474]
    def fk(q):
        M = np.eye(4)
        for j in chain:
            o = j.find('origin'); A = np.eye(4); A[:3, :3] = rpy_to_rot(vec(o, 'rpy')); A[:3, 3] = vec(o, 'xyz'); M = M @ A
            if j.get('type') != 'fixed':
                A = np.eye(4); A[:3, :3] = axis_rot(vec(j.find('axis'), 'xyz'), q[int(j.get('name')[-1])]); M = M @ A
        return M

    # ---------------- fake tracker ----------------
    import screw_tightening.live_align as live
    import screw_align.servo as servo_mod                 # keep fake rows out of ~/docs/screw_align_log.csv
    servo_mod._Log.__init__.__defaults__ = (os.environ.get("E2E_ALIGN_LOG", "/tmp/e2e_screw_align_log.csv"),)
    from std_msgs.msg import String
    live.TARGET_TOPIC = "/e2e_fake/target"                # never talk to a real tracker
    HIDDEN_ERROR = np.array([0.0016, 0.0012, 0.0])        # where the bit really is vs where the arm thinks
    CAM_OFF = np.array([0.0515, 0.0467, 0.1197])          # camera - tip, base_link (live TF 11 Dec)
    class FakeAlign(live.LiveAlign):
        tries = 0
        def __init__(self, node, max_speed, log):
            super().__init__(node, max_speed, log)
            for sub in list(node.subscriptions):          # and never listen to one
                if sub.topic_name == "/screw_align/state": node.destroy_subscription(sub)
            self.target, self.since, self.misses, self.dead = None, 0.0, 0, False
            self.truth = None                             # the real head top (fake world)
            node.create_timer(1 / 15, self.frame)
        def send_target(self, head, n):
            head = np.array(head)
            if self.truth is None or np.linalg.norm((head - self.truth)[:2]) > 0.005:    # a new screw
                self.truth = head + np.array([0, 0, 0.004 if SCENARIO == "proud" else 0.0])
            self.target, self.since = head, time.monotonic()
            FakeAlign.tries += 1
        def frame(self):
            s = {"kind": "screw", "stamp": self.sight.ros_now()}
            if self.target is None:
                s.update(ok=False, status="waiting for a target")
            else:
                tip = (fk(SimMover.it.target) @ T_tip)[:3, 3]
                h = (tip - self.target)[2]; once = FakeAlign.tries == 1
                cam = tip + CAM_OFF                       # line of sight camera -> real head, cut with the target plane
                ray = self.truth - cam
                screw = cam + ray * (self.target[2] - cam[2]) / ray[2]
                seen = time.monotonic() - self.since > 0.3
                if SCENARIO == "silent" and (h < 0.05 or self.dead): self.dead = True; return
                if SCENARIO == "high" and once and h < 0.05: seen = False
                if SCENARIO == "hidden" and h < 0.012: seen = False
                if SCENARIO == "flicker":
                    if 0.009 < h < 0.012: seen = False
                    if h < 0.009: screw[0] += 0.0006
                if SCENARIO == "offhidden" and once and h < 0.015:
                    screw[0] += 0.0028; seen = h > 0.0147
                if SCENARIO == "jump" and once and h < 0.015: screw[0] += 0.005
                if SCENARIO == "blink" and 0.044 < h < 0.050: seen = False     # 6 mm at 20 mm/s = 0.3 s
                err = screw - (tip + HIDDEN_ERROR); err[2] = 0
                if SCENARIO == "stuck": err = np.array([0.002 * (-1) ** int(time.monotonic() / 2), 0, 0])
                err[:2] += np.random.default_rng().normal(0, 0.00005, 2)
                self.misses = 0 if seen else self.misses + 1
                s.update(ok=self.misses < 5, status="tracking" if seen else "head not found near the prediction",
                         lost_frames=self.misses, goal=(tip + err).tolist(), target=screw.tolist(), vel=[0, 0, 0],
                         normal=[0, 0, 1], err_mm=(err[:2] * 1000).tolist(), target_sent=self.target.round(6).tolist())
                if seen: s.update(conf=0.6, track="ok", cam=cam.tolist(),
                                  meas=(screw + np.r_[np.random.default_rng().normal(0, 0.00005, 2), 0]).tolist())
            self.sight._on(String(data=json.dumps(s)))
        def check(self, mover):
            super().check(mover)
            tip = (fk(SimMover.it.target) @ T_tip)[:3, 3] + HIDDEN_ERROR
            miss = np.linalg.norm((tip - self.truth)[:2]); up = (tip - self.truth)[2]
            self.log.info(f"[e2e] TRUE miss of the bit: {miss * 1000:.2f} mm sideways, tip {up * 1000:.1f} mm above the real head")
    class SimMover(motion.CellMover):
        def load_tool_frames(self): self.T_ctrl_tool0, self.T_ctrl_tip = np.eye(4), T_tip; SimMover.it = self
        def ctrl_now(self): return fk(self.target if self.session else self.current_joints())
        def tip_now(self): return self.ctrl_now() @ T_tip
        def current_joints(self):
            # the arm starts at home
            from screw_tightening import config
            if not self.session and not os.environ.get("NEAR_HOME"):
                return list(config.HOME_JOINTS)
            if not self.session and os.environ.get("NEAR_HOME"):      # 3 deg off on one joint: must still move home
                q = list(config.HOME_JOINTS); q[3] += 0.05; return q
            return super().current_joints()
        gap, last = 0.0, None                 # longest time between two commands to the arm (200 Hz = 5 ms)
        def _publish(self, q):                 # a perfect arm; nothing published
            now = time.monotonic()
            SimMover.gap, SimMover.last = max(SimMover.gap, now - (SimMover.last or now)), now
            self.latest["feedback"] = (list(q), now)
        def open_session(self, q0):
            self.session, self.target = True, list(q0); self.latest["feedback"] = (list(q0), time.monotonic()); print("SIM open_session", flush=True)
        def close_session(self, reason="done"):
            if self.session: print("SIM close_session:", reason, flush=True)
            self.session = False
    cell_mod.CellMover, cell_mod.Camera = SimMover, FakeCamera
    sys.argv = ["screw_cell", "--screws", os.environ.get("SCREWS", "1"), "--speed", "0.1", "--pause", "0.2"]
    sys.argv += os.environ.get("EXTRA", "").split()        # e.g. EXTRA="--proud --no-seat-check"
    if SCENARIO == "notool": sys.argv.append("--no-tool")
    if SCENARIO == "noalign": sys.argv.append("--no-align")
    live.LiveAlign = FakeAlign
    cell_mod.main()
    print(f"longest gap in the arm stream: {SimMover.gap * 1000:.0f} ms")
    print("controller saw:", state["log"])


# The vision process re-imports this file, so nothing may run on import.
if __name__ == "__main__":
    main()
