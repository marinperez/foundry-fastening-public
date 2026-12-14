"""screw_anything end to end with a FAKE Power Focus (localhost), a simulated arm, camera and live tracker. The real
script, real streaming loop, real early stop. Nothing is published to the robot. Needs only MoveIt (/compute_ik, fk)
on an isolated ROS domain:

  ROS_DOMAIN_ID=88 ROS_LOCALHOST_ONLY=1 (CYCLONEDDS_URI unset) ros2 launch ro1_moveit_config move_group.launch.py
  cd ~/ros_workspace/src/tighten_anything && SCENARIO=normal ROS_DOMAIN_ID=88 ROS_LOCALHOST_ONLY=1 \\
      /usr/bin/python3 test/e2e_fake_robot.py

The camera is the saved ring capture (~/robot_starter/rgbd_capture.npz, 4 screws) placed in front of the arm. View B is
that image (and its depth) re-projected per pixel, from the capture's depth, for a camera moved by the arm's real
offset from view A, so the table shifts less than the part's top, as it would. When the part "moves", the camera pose
reported to the script is moved the other way, so the part appears moved by exactly that (turn about a point + shift).
SCENARIO:
  normal    4 screws, all driven            three   a screw painted out: 3 screws     one    1 screw left
  move      after each screw the part pivots 7 deg about the screw just driven and slides 2 mm (follow.py must
            find every screw again: "[e2e] follow error" lines = distance from the true new positions)
  bigmove   after the first screw the part turns 30 deg: the others cannot be told apart -> 3 tries, skipped
  notool    --no-tool                       lookonly --look-only                  dryrun --dry-run
  noalign   --no-align                      seed    --seed 5 twice: same order
"""


def main():
    import math, os, socket, sys, threading, time
    import cv2
    import numpy as np
    import charuco_servo.charuco_screwing as cs
    import screw_tightening.screwdriver as sd
    import screw_tightening.motion as motion
    import tighten_anything.screw_anything as mod
    from screw_perception.screw_heads import HEAD_HEIGHT
    from tighten_anything import heads as hd, top_face

    SCENARIO = os.environ.get("SCENARIO", "normal")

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
                time.sleep(0.25)
                if mid == "0001": conn.sendall(frame("0002", "003"))
                elif mid in ("0043", "0042", "0060", "0062", "0003", "9999"):
                    if mid == "0060": state["subs"].append(conn)
                    if mid not in ("0062", "0003", "9999"): conn.sendall(frame("0005", data=mid))
                elif mid == "0224":
                    conn.sendall(frame("0005", data=mid))
                    def finish():
                        time.sleep(3.0); state["id"] += 1; part_moves()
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

    # ---------------- the scene: the capture in front of the arm ----------------
    d = np.load('/home/foundry/robot_starter/rgbd_capture.npz')
    depth, K = d['depth'], d['K']
    color = np.ascontiguousarray(d['color'][:, :, ::-1])
    SHIFT = np.array([0.478, 0.494, 0.0])
    R_cap, t_cap = d['T_world_frame'][:3, :3], d['T_world_frame'][:3, 3] + SHIFT
    out, why, _ = top_face.frame_job(depth, K, R_cap, t_cap, 0.03, 0.20, np.random.default_rng(0))
    top_cap = top_face.fuse_frames([out])
    heads0, _ = hd.find_heads(color, depth, K, R_cap, t_cap, top_cap)
    assert len(heads0) == 4, f"the capture should show 4 screws, found {len(heads0)}"
    keep = {"three": 3, "one": 1}.get(SCENARIO, len(heads0))
    for h in heads0[keep:]:                                  # paint screws out: fewer screws
        yy, xx = np.mgrid[0:color.shape[0], 0:color.shape[1]]
        dist = np.hypot(xx - h["u"], yy - h["v"])
        color[dist < 2.3 * h["rim_r"]] = np.median(color[(dist > 2.6 * h["rim_r"]) & (dist < 3.6 * h["rim_r"])], axis=0)
    truth0 = [h["point"] for h in heads0[:keep]]             # head-plane points of the real screws (capture pose)
    scene = {"turn": 0.0, "pivot": np.zeros(2), "shift": np.zeros(2)}      # how the part has moved (world xy)
    cell_box = {}

    def scene_apply(p):
        c, s = math.cos(scene["turn"]), math.sin(scene["turn"])
        q = p[:2] - scene["pivot"]
        return np.array([*(np.array([c * q[0] - s * q[1], s * q[0] + c * q[1]]) + scene["pivot"] + scene["shift"]), p[2]])

    def part_moves():
        """After a screw is driven (fake controller result)."""
        cell = cell_box.get("cell")
        driven = None if cell is None else cell.last_driven
        if SCENARIO == "move" and driven is not None:
            pivot = cell.screws[driven][:2]
            # compose: the new motion (7 deg about the driven screw, 2 mm) after the old one
            old = dict(scene)
            a = math.radians(7.0)
            c, s = math.cos(a), math.sin(a)
            def total(p):
                q = scene_apply_with(old, p)[:2] - pivot
                return np.array([c * q[0] - s * q[1], s * q[0] + c * q[1]]) + pivot + np.array([0.0015, -0.0013])
            p0, p1 = np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
            q0, q1 = total(p0), total(p1)
            scene.update(turn=math.atan2(q1[1] - q0[1], q1[0] - q0[0]), pivot=np.zeros(2), shift=q0)
        if SCENARIO == "bigmove" and state["id"] == 7:
            scene.update(turn=math.radians(30.0), pivot=top_cap.center[:2].copy(), shift=np.zeros(2))

    def scene_apply_with(sc, p):
        c, s = math.cos(sc["turn"]), math.sin(sc["turn"])
        q = p[:2] - sc["pivot"]
        return np.array([*(np.array([c * q[0] - s * q[1], s * q[0] + c * q[1]]) + sc["pivot"] + sc["shift"]), p[2]])

    # depth with the holes filled (for warping only), and the image a camera moved by c (capture camera frame) sees:
    # every pixel moves by its own depth's parallax (the table less than the part's top), found by a fixed point
    small = cv2.resize(np.nan_to_num(depth, nan=0.0).astype(np.float32), None, fx=0.25, fy=0.25,
                       interpolation=cv2.INTER_NEAREST)
    holes = (small <= 0.1).astype(np.uint8)
    filled = cv2.resize(cv2.inpaint(small, holes, 5, cv2.INPAINT_TELEA), (depth.shape[1], depth.shape[0]),
                        interpolation=cv2.INTER_LINEAR)
    z_full = np.where(np.isfinite(depth) & (depth > 0.1), depth, filled).astype(np.float32)
    vv, uu = np.mgrid[0:depth.shape[0], 0:depth.shape[1]].astype(np.float32)
    # the ZED's depth is smoothed over a head (reads 1-6 mm); a real head top is a seated 5 mm up: put the warp there
    rays_w = np.stack(((uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)), axis=-1) @ R_cap.T
    z_head = -(top_cap.normal @ t_cap + top_cap.d - HEAD_HEIGHT) / (rays_w @ top_cap.normal)
    for h in heads0:
        disc = np.hypot(uu - h["u"], vv - h["v"]) < 1.15 * h["rim_r"]
        z_full[disc] = z_head[disc]
    views_cache = {}
    def moved_view(c):
        key = tuple(np.round(c, 4))
        if key not in views_cache:
            X, Y = (uu - K[0, 2]) * z_full / K[0, 0] - c[0], (vv - K[1, 2]) * z_full / K[1, 1] - c[1]
            Z = z_full - c[2]
            fu = (K[0, 0] * X / Z + K[0, 2] - uu).astype(np.float32)
            fv = (K[1, 1] * Y / Z + K[1, 2] - vv).astype(np.float32)
            au, av = uu.copy(), vv.copy()
            for _ in range(6):                    # a = b - f(a): where in A the pixel b of B comes from
                au = uu - cv2.remap(fu, au, av, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                av = vv - cv2.remap(fv, au, av, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            views_cache[key] = (cv2.remap(color, au, av, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                                cv2.remap(z_full, au, av, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) - c[2])
        return views_cache[key]

    def rz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

    class FakeCamera:
        K = d['K']
        def __init__(self, mover, vision):
            self.mover, self.vision, self.last_view, self.ref_tip, self.pending = mover, vision, None, None, None
        def publish_debug(self, jpeg):
            if os.environ.get("DEBUG_DIR") and jpeg:
                FakeCamera.n = getattr(FakeCamera, "n", 0) + 1
                with open(os.path.join(os.environ["DEBUG_DIR"], f"debug_{FakeCamera.n:02d}.jpg"), "wb") as f:
                    f.write(jpeg)
        def wait_ready(self): pass
        def compute(self, fn, *args): return self.mover.compute(lambda: self.vision.run(fn, *args))
        def _view(self):
            """(image, R, t) the camera sees now: the arm's offset from view A, the part's motion."""
            tip = (fk(SimMover.it.target) @ T_tip)[:3, 3] if SimMover.it.session else None
            if self.ref_tip is None and tip is not None and getattr(self, "looking", False):
                self.ref_tip = tip
            offset = np.zeros(3) if tip is None or self.ref_tip is None else tip - self.ref_tip
            offset[2] = 0.0
            Rs = rz(scene["turn"])
            # the camera pose relative to the moved part = capture pose + the arm's offset seen from the part
            local = Rs.T @ offset
            image, dep = (color, depth) if np.linalg.norm(local) <= 0.0005 else moved_view(R_cap.T @ local)
            t_local = t_cap + local
            R_rep = Rs @ R_cap
            piv = np.r_[scene["pivot"], 0.0]
            t_rep = Rs @ (t_local - piv) + piv + np.r_[scene["shift"], 0.0]
            return image, dep, R_rep, t_rep
        def grab_color(self):
            self.looking = True
            self.mover.spin_for(0.05)
            self.pending = self.mover.compute(self._view)    # rendering is the fake camera's work, not the script's:
                                                             # keep streaming meanwhile, as the real camera does
            return self.pending[0]
        def grab_depth(self):
            self.mover.spin_for(0.05)
            if self.pending is not None:
                _, dep, R, t = self.pending
                self.pending = None
                return dep, R, t
            return depth, R_cap, t_cap

    # forward kinematics from the URDF (the fake tracker / camera cannot ask MoveIt from inside a callback)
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

    # ---------------- fake tracker (as screw_tightening's harness) ----------------
    import screw_tightening.live_align as live
    import screw_align.servo as servo_mod
    servo_mod._Log.__init__.__defaults__ = (os.environ.get("E2E_ALIGN_LOG", "/tmp/e2e_anything_align_log.csv"),)
    from std_msgs.msg import String
    live.TARGET_TOPIC = "/e2e_fake/target"
    HIDDEN_ERROR = np.array([0.0016, 0.0012, 0.0])
    CAM_OFF = np.array([0.0515, 0.0467, 0.1197])
    class FakeAlign(live.LiveAlign):
        def __init__(self, node, max_speed, log):
            super().__init__(node, max_speed, log)
            for sub in list(node.subscriptions):
                if sub.topic_name == "/screw_align/state": node.destroy_subscription(sub)
            self.target, self.since, self.misses = None, 0.0, 0
            node.create_timer(1 / 15, self.frame)
        def send_target(self, head, n):
            self.target, self.since = np.array(head), time.monotonic()
        def frame(self):
            s = {"kind": "screw", "stamp": self.sight.ros_now()}
            if self.target is None:
                s.update(ok=False, status="waiting for a target")
            else:
                tip = (fk(SimMover.it.target) @ T_tip)[:3, 3]
                cam = tip + CAM_OFF
                screw = self.target.copy()
                seen = time.monotonic() - self.since > 0.3
                err = screw - (tip + HIDDEN_ERROR); err[2] = 0
                err[:2] += np.random.default_rng().normal(0, 0.00005, 2)
                self.misses = 0 if seen else self.misses + 1
                s.update(ok=self.misses < 5, status="tracking" if seen else "not yet", lost_frames=self.misses,
                         goal=(tip + err).tolist(), target=screw.tolist(), vel=[0, 0, 0], normal=[0, 0, 1],
                         err_mm=(err[:2] * 1000).tolist(), target_sent=self.target.round(6).tolist())
                if seen: s.update(conf=0.6, track="ok", cam=cam.tolist(), meas=screw.tolist())
            self.sight._on(String(data=json.dumps(s)))

    class SimMover(motion.CellMover):
        it = None
        def load_tool_frames(self): self.T_ctrl_tool0, self.T_ctrl_tip = np.eye(4), T_tip; SimMover.it = self
        def ctrl_now(self): return fk(self.target if self.session else self.current_joints())
        def tip_now(self): return self.ctrl_now() @ T_tip
        def current_joints(self):
            from screw_tightening import config
            if not self.session:
                return list(config.HOME_JOINTS)
            return super().current_joints()
        gap, last = 0.0, None
        where = ""
        def _publish(self, q):
            now = time.monotonic()
            g = now - (SimMover.last or now)
            if g > SimMover.gap:                      # remember the code that resumed streaming after the longest gap
                import traceback
                SimMover.where = " <- ".join(f"{f.name}:{f.lineno}" for f in traceback.extract_stack()[-7:-1][::-1])
            SimMover.gap, SimMover.last = max(SimMover.gap, g), now
            self.latest["feedback"] = (list(q), now)
        def open_session(self, q0):
            self.session, self.target = True, list(q0); self.latest["feedback"] = (list(q0), time.monotonic())
            print("SIM open_session", flush=True)
        def close_session(self, reason="done"):
            if self.session: print("SIM close_session:", reason, flush=True)
            self.session = False

    # check what follow.py concludes against the truth
    Base = mod.AnythingCell
    class CheckedCell(Base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k); cell_box["cell"] = self
        def find_all_screws(self, *a, **k):
            out = super().find_all_screws(*a, **k)
            self.truth_ids = {}
            for s in out:                                       # which real screw each found one is
                j = int(np.argmin([np.linalg.norm((s["point"] - p)[:2]) for p in truth0]))
                self.truth_ids[s["id"]] = j
            print(f"[e2e] found {len(out)} screws (truth {len(truth0)})", flush=True)
            return out
        def confirm_screws(self, part, screw_id):
            super().confirm_screws(part, screw_id)
            errs = [np.linalg.norm((self.screws[i] - scene_apply(truth0[j]))[:2]) for i, j in self.truth_ids.items()]
            print(f"[e2e] follow error vs the true positions: max {max(errs) * 1000:.2f} mm "
                  f"(part turned {math.degrees(scene['turn']):.1f} deg in total)", flush=True)

    mod.CellMover, mod.AnythingCamera, mod.AnythingCell = SimMover, FakeCamera, CheckedCell
    live.LiveAlign = FakeAlign
    sys.argv = ["screw_anything", "--speed", "0.1", "--pause", "0.2"]
    sys.argv += {"notool": ["--no-tool"], "lookonly": ["--look-only"], "dryrun": ["--dry-run"],
                 "noalign": ["--no-align"], "seed": ["--seed", "5"]}.get(SCENARIO, [])
    if os.environ.get("SCREWS"):
        sys.argv += ["--screws", os.environ["SCREWS"]]
    mod.main()
    print(f"longest gap in the arm stream: {SimMover.gap * 1000:.0f} ms (resumed in {SimMover.where})")
    print("controller saw:", state["log"])


# The vision process re-imports this file ("spawn"), so nothing may run on import.
if __name__ == "__main__":
    main()
