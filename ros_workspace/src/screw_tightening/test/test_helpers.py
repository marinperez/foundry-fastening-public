"""Self-test, no robot: python3 test/test_helpers.py  (ROS sourced; not -I)."""
import json
import socket
import threading
import time

import numpy as np

from screw_perception.screw_heads import Head
from screw_tightening.motion import Axis, clearance_plane
from screw_tightening.perception import Part, fuse_heads, ring_annulus_px
from screw_tightening.screwdriver import ResultWatcher, frame


def heads_at(points, shuffle=False):
    heads = [Head(id=i + 1, point=np.array(p, float)) for i, p in enumerate(points)]
    return heads[::-1] if shuffle else heads


def test_fuse_heads():
    square = [(0.03, 0, 0.1), (0, 0.03, 0.1), (-0.03, 0, 0.1), (0, -0.03, 0.1)]
    rng = np.random.default_rng(1)
    # 5 frames jittering by ~4 mm (what made the old version refuse), heads listed in different orders
    frames = [heads_at(np.array(square) + rng.normal(0, 0.004, (4, 3)), shuffle=bool(k % 2)) for k in range(5)]
    fused, spread = fuse_heads(frames)
    assert [h.id for h in fused] == [h.id for h in frames[0]]
    err = max(np.linalg.norm(h.point - np.array(square[h.id - 1])) for h in fused)
    assert err < 0.006, err
    # two frames see a wrong circle 3 cm off: they are left out, the median of the good ones is used
    bad = heads_at(np.array(square) + [0.03, 0, 0])
    fused, spread = fuse_heads([frames[0], frames[1], frames[2], bad, bad])
    err = max(np.linalg.norm(h.point - np.array(square[h.id - 1])) for h in fused)
    assert err < 0.008 and spread < 0.010, (err, spread)
    # one frame alone is enough
    fused, spread = fuse_heads([frames[0]])
    assert spread == 0.0
    print("fuse_heads ok")


def test_clearance_plane():
    point, up = clearance_plane(np.array([0, 0, 0.1]), np.array([0, 0, 1.0]), 0.017)
    # a tip 17 mm above the face is 31 mm above the plane: passes check_path (needs >= 30 mm)
    assert abs((0.1 + 0.017 - point[2]) - 0.031) < 1e-9
    print("clearance_plane ok")


def test_axis():
    # 11 waypoints, 5 mm apart (a 50 mm line); "joints" are just numbers here
    axis = Axis([[0.01 * i] * 6 for i in range(11)], [0.005 * i for i in range(11)], [0, 4, 10])
    feed = axis.plan("feed", 4, 10, 0.0012)
    assert abs(feed.duration - 0.030 / 0.0012) < 1e-9 and feed.times[0] == 0 and feed.positions[0] == axis.positions[4]
    assert axis.nearest([0.0449] * 6) == 4 and axis.nearest([5.0] * 6) == 10
    assert axis.index_up(10, 0.02) == 6 and axis.index_up(3, 0.05) == 0     # 20 mm = 4 waypoints; clamped at the top
    # retract from a stop that is between waypoints: starts from the real joints, ends 20 mm up
    real = [0.0852] * 6
    up = axis.plan("retract", 8, 4, 0.02, start=real)
    assert up.positions[0] == real and up.positions[-1] == axis.positions[4]
    assert all(b > a for a, b in zip(up.times, up.times[1:])), up.times
    print("axis ok")


def test_ring_annulus():
    # camera 0.25 m straight above the face centre, looking down: the centre projects to the principal point
    K = np.array([[700.0, 0, 960], [0, 700.0, 600], [0, 0, 1]])
    R = np.diag([1.0, -1.0, -1.0])                       # camera z points down
    t = np.array([0.5, 0.1, 0.25])
    part = Part(center=np.array([0.5, 0.1, 0.0]), normal=np.array([0, 0, 1.0]), d=0.0, radius=0.04, height=0.1)
    outer, inner, center = ring_annulus_px(part, K, R, t)
    assert tuple(center) == (960, 600)
    r_out = np.linalg.norm(outer - center, axis=1)
    assert abs(r_out.mean() - 700 * 0.046 * 0.88 / 0.25) < 1.5, r_out.mean()
    print("ring annulus ok")


def fake_controller(port_holder, send_result_after):
    """Accepts one client, speaks just enough Open Protocol: 0001->0002, 0060->0005, then pushes 0061."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port_holder.append(server.getsockname()[1])
    got = []

    def serve():
        conn, _ = server.accept()
        buf = b""
        pushed = False
        conn.settimeout(0.2)
        t0 = None
        while time.monotonic() < deadline:
            try:
                data = conn.recv(4096)
                if not data:
                    break
                buf += data
            except socket.timeout:
                pass
            while b"\x00" in buf:
                msg, buf = buf.split(b"\x00", 1)
                mid = msg[4:8].decode()
                got.append(mid)
                if mid == "0001":
                    conn.sendall(frame("0002", "003"))
                elif mid == "0060":
                    conn.sendall(frame("0005", data="0060"))
                    t0 = time.monotonic()
            if t0 and not pushed and time.monotonic() - t0 > send_result_after:
                conn.sendall(frame("0061", data="0" * 40))
                pushed = True
        conn.close()
        server.close()

    deadline = time.monotonic() + 5
    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return got, thread


def test_result_watcher():
    import screw_tightening.screwdriver as sd
    port = []
    got, thread = fake_controller(port, 0.3)
    sd.OPEN_PROTOCOL_PORT = port[0]
    watcher = ResultWatcher("127.0.0.1")
    watcher.start()
    assert not watcher.should_stop()
    time.sleep(0.8)
    assert watcher.arrived.is_set() and watcher.should_stop()
    watcher.close()
    thread.join(timeout=3)
    assert got[:2] == ["0001", "0060"] and "0062" in got, got      # subscribed, then acknowledged the result
    print("result watcher ok:", got)


def test_same_screws():
    from screw_tightening.errors import TryAgain
    from screw_tightening.screwing_cell import same_screws

    def ring(turn_deg, about=None):              # 4 heads on a 30 mm circle, turned about one of them
        p = {i: 0.03 * np.array([np.cos(a), np.sin(a), 0]) for i, a in ((k + 1, np.pi / 2 * k + 0.2) for k in range(4))}
        a = np.radians(turn_deg); R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        c = np.zeros(3) if about is None else p[about]
        return {i: c + R @ (q - c) for i, q in p.items()}

    def seen(points):                            # as detect_screws returns them: new ids, sorted by angle about the middle
        mid = np.mean(list(points.values()), axis=0)
        heads = [Head(id=0, px=(0, 0), point=q, angle_deg=float(np.degrees(np.arctan2(*(q - mid)[1::-1])) % 360))
                 for q in points.values()]
        return sorted(heads, key=lambda h: h.angle_deg)

    before = ring(0)
    for turn, about in ((0, None), (-20, None), (-13, 2), (15, 4), (23, 1), (-25, 3), (30, 2)):   # 23 about 1: 11 Dec, 24 mm      # about=2: the ring pivots on the driven screw
        now = ring(turn, about)
        got = same_screws(before, seen(now))
        assert all(np.allclose(got[i], now[i]) for i in now), (turn, about)
    for turn, about in ((50, 1), (-60, 3)):     # too far for the least-turn rule: matched by the screw just driven
        now = ring(turn, about)
        got = same_screws(before, seen(now), anchor=about)
        assert all(np.allclose(got[i], now[i]) for i in now), (turn, about)
    for bad, anchor in ((seen(ring(44)), None), (seen(before)[:3], None), (seen(ring(50)), 1)):   # turned about the
        try:                                                                                     # middle: no anchor
            same_screws(before, bad, anchor=anchor)
            raise SystemExit("same_screws should have refused")
        except TryAgain:
            pass
    print("same screws ok")


def test_sight():
    """What counts as a good sighting of the live tracker."""
    from screw_tightening import config
    from screw_tightening.live_align import Sight
    node = type("Node", (), {"create_subscription": lambda *a: None})()
    sight = Sight(node, 0.35)
    head = np.array([0.45, -0.05, 0.05])

    def see(**change):
        sight.watch(head)
        state = {"kind": "screw", "ok": True, "lost_frames": 0, "conf": 0.6, "track": "ok", "stamp": 1.0,
                 "normal": [0, 0, 1], "target": (head + [0.001, 0, 0]).tolist(), "target_sent": head.tolist()}
        state.update(change)
        sight._on(type("Msg", (), {"data": json.dumps(state)})())
        return sight.good is not None

    assert see()
    assert not see(lost_frames=1) and not see(conf=0.2) and not see(conf=None) and not see(ok=False)
    assert not see(track="rejected") and not see(kind="board") and not see(target_sent=[0, 0, 0])
    assert sight.shift == 0
    assert not see(target=(head + [0.0035, 0, 0]).tolist()) and abs(sight.shift - 0.0035) < 1e-9
    assert see(target=(head + [0, 0, 0.02]).tolist())                  # height does not count, only sideways
    assert not sight.lost()
    sight.good_time -= config.LOST_S + 0.1
    assert sight.lost()
    sight.alive_time -= config.TRACKER_SILENT_S + 0.1
    try:
        sight.lost()
        raise SystemExit("a silent tracker should stop the run")
    except RuntimeError:
        pass
    print("sight ok")


if __name__ == "__main__":
    test_same_screws()
    test_sight()
    test_fuse_heads()
    test_clearance_plane()
    test_axis()
    test_ring_annulus()
    test_result_watcher()
