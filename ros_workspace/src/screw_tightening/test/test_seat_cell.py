"""Cell.check_states / plan_views with a fake arm and fake looks (no robot, no MoveIt, no camera):
    cd ~/ros_workspace/src/screw_tightening && PYTHONPATH=$PWD:$HOME/ros_workspace/src/screw_perception:$PYTHONPATH \
        /usr/bin/python3 test/test_seat_cell.py
Two screws stick up, two are seated: only the proud two must be driven, the rest reported as skipped."""
import math
from types import SimpleNamespace

import numpy as np

import screw_tightening.screwing_cell as cell_mod
from screw_tightening import config
from screw_tightening.perception import Hole

CENTRE = np.array([0.455, 0.0, 0.049])
FACE_UP = np.array([0.0, 0.0, 1.0])
TOP = CENTRE + 0.005 * FACE_UP                     # assumed (seated) head-top plane
YAW = math.radians(30)                             # the camera's image axes are turned 30 deg in base_link


def screws(ids_rise):
    out = []
    for k, (sid, rise) in enumerate(ids_rise):
        a = math.radians(40 + 90 * k)
        p = TOP + 0.030 * np.array([math.cos(a), math.sin(a), 0])
        out.append((sid, p, rise, math.degrees(a)))
    return out


TRUTH = screws([(1, 0.0025), (2, 0.0), (3, 0.0021), (4, 0.0)])    # screws 1, 3 proud by ~2 mm


class Log:
    def __init__(self): self.lines = []
    def info(self, t): self.lines.append(t); print("INFO", t)
    def warn(self, t): self.lines.append(t); print("WARN", t)


class Mover:
    T_ctrl_tip = np.eye(4)
    def __init__(self):
        self.T_ctrl_tip = np.eye(4); self.T_ctrl_tip[:3, 3] = [-0.0715, -0.001, 0.1474]
        self.tip = CENTRE + 0.1 * FACE_UP
        self.runs = []
    def ctrl_now(self):
        T = np.eye(4); T[:3, :3] = R_TIP; T[:3, 3] = self.tip - R_TIP @ self.T_ctrl_tip[:3, 3]
        return T
    def tip_now(self):
        T = np.eye(4); T[:3, 3] = self.tip; return T
    def current_joints(self): return self.tip
    def plan_joint_move(self, name, point, R, start, face, speed):
        assert np.allclose(R, R_TIP)
        return SimpleNamespace(name=name, end=np.array(point))
    def run(self, plan): self.runs.append(plan.name); self.tip = plan.end
    def compute(self, fn): return fn()


c, s = math.cos(YAW), math.sin(YAW)
R_TIP = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1.0, -1.0, -1.0])   # bit pointing down
CAM_IN_CTRL = np.array([-0.122, -0.049, 0.028])


class Camera:
    def __init__(self, mover): self.mover = mover
    def grab_depth(self):
        T = self.mover.ctrl_now()
        return None, T[:3, :3], T[:3, :3] @ CAM_IN_CTRL + T[:3, 3]


def fake_look(camera, part, frames=None, log=None, known=None, check_empty=True):
    assert check_empty is False, "side views must not reject frames for bright empty holes"
    """What the cell would see from where the camera is: each head cut with the assumed plane along the line of sight."""
    _, _, cam = camera.grab_depth()
    holes = []
    for sid, p, rise, ang in TRUTH:
        top = p + rise * FACE_UP
        seen = cam + (top - cam) * ((TOP[2] - cam[2]) / (top[2] - cam[2]))
        holes.append(Hole(id=sid, px=(0.0, 0.0), point=seen, angle_deg=ang, radius_m=0.004, kind="screw"))
    camera.views.append(cam)
    return holes, cam


cell_mod.look = fake_look
mover, log = Mover(), Log()
camera = Camera(mover)
camera.views = []
cell = cell_mod.Cell(SimpleNamespace(get_logger=lambda: log), mover, camera, None, None)
cell.pause = lambda: None
part = SimpleNamespace(center=CENTRE, normal=FACE_UP)
order = [SimpleNamespace(id=sid, point=p.copy()) for sid, p, _, _ in TRUTH]      # as find_screws gives them
drive, skipped = cell.check_states(part, R_TIP, order)

# the camera went to the two views, along its own image x axis, at the hover height
ex = R_TIP[:, 0]
for cam, want in zip(camera.views, (config.SEAT_VIEW_A, config.SEAT_VIEW_B)):
    rel = cam - CENTRE
    assert abs(rel @ ex - want[0]) < 1e-6 and abs(rel @ R_TIP[:, 1] - want[1]) < 1e-6, (rel, want)
assert mover.runs == ["seat check: view A", "seat check: view B", "seat check: back to hover"], mover.runs
assert np.allclose(mover.tip, CENTRE + config.HOVER_HEIGHT * FACE_UP)
assert sorted(h.id for h in drive) == [1, 3], [h.id for h in drive]
assert sorted(i for i, _ in skipped) == [2, 4] and all("seated" in w for _, w in skipped), skipped
print("check_states ok: drive", [h.id for h in drive], "skip", skipped)

# all seated -> nothing to drive
TRUTH[:] = screws([(1, 0.0), (2, 0.0003), (3, 0.0), (4, -0.0002)])
drive, skipped = cell.check_states(part, R_TIP, order)
assert drive == [] and len(skipped) == 4
# only one seated -> no trustworthy reference -> all unknown -> nothing driven
TRUTH[:] = screws([(1, 0.003), (2, 0.0), (3, 0.0045), (4, 0.006)])
drive, skipped = cell.check_states(part, R_TIP, order)
assert drive == [] and len(skipped) == 4, (drive, skipped)
print("all-seated and one-seated cases ok")

# straight above saw screws 1-3 and an empty hole 4; one side view misses screw 2 -> only screw 2 unknown
TRUTH[:] = screws([(1, 0.0025), (2, 0.0), (3, 0.0), (4, 0.0)])
cell.kinds = {1: "screw", 2: "screw", 3: "screw", 4: "hole"}
real_look = cell_mod.look
def missing_look(camera, part, **kw):
    holes, cam = fake_look(camera, part, **kw)
    if len(camera.views) == 1:
        holes[1].kind = "hole"
    return holes, cam
cell_mod.look = missing_look
camera.views = []
drive, skipped = cell.check_states(part, R_TIP, order)
d = dict(skipped)
assert [h.id for h in drive] == [] and d[2] == "unknown" and d[4] == "empty", skipped   # 2 screws measured: < 3, all unknown
# 4 holes with screws, one missed in a side view: screws 1 (proud), 3, 4 judged; 2 unknown
cell.kinds = {i: "screw" for i in range(1, 5)}
camera.views = []
drive, skipped = cell.check_states(part, R_TIP, order)
d = dict(skipped)
assert [h.id for h in drive] == [1] and d[2] == "unknown" and d[3] == d[4] == "seated", (drive, skipped)
cell_mod.look = real_look
print("hover kinds + a screw missed in one side view ok")
print("PASS")
