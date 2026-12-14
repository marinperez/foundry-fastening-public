"""perception.screw_states on the saved two-view captures (no robot):
    cd ~/ros_workspace/src/screw_tightening && PYTHONPATH=$PWD:$HOME/ros_workspace/src/screw_perception:$PYTHONPATH \
        /usr/bin/python3 test/test_screw_states.py
Each state is checked against the friend's offline check (screw_perception.seat_check_offline.check_state) and the
known truth in ~/robot_starter/cap2/notes.txt."""
import glob
import os
from types import SimpleNamespace

import numpy as np

from screw_perception import pipeline
from screw_perception.seat_check_offline import check_state
from screw_tightening import config
from screw_tightening.perception import find_holes_in_frame, fuse_holes, keep_ids, screw_states

DIR = os.path.expanduser("~/robot_starter/cap2")
TO_BASE = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])     # captures are in world; base_link = +90 deg about z
TRUTH = {"seated": "", "one": "1", "two": "23", "moved_seated": "", "moved_one": "4"}   # notes.txt screw names


def view(state, v, known=None, frames=4):
    found, origin = [], None
    for path in sorted(glob.glob(os.path.join(DIR, f"{state}_{v}_f*.npz")))[:frames]:
        d = np.load(path)
        T = d["T_world_frame"]
        R, t, K = TO_BASE @ T[:3, :3], TO_BASE @ T[:3, 3], d["K"]
        res = pipeline.run(d["depth"], K, R, t, pipeline.Params(min_top_height=config.MIN_TOP_HEIGHT,
                                                                max_top_height=config.MAX_TOP_HEIGHT))
        if not res.ok:
            continue
        part = SimpleNamespace(center=res.top_center, normal=res.top_n, d=res.top_d, radius=res.top_radius)
        holes, _, _ = find_holes_in_frame(np.ascontiguousarray(d["color"][..., ::-1]), d["depth"].shape, K, R, t, part)
        if holes is not None:
            found.append(keep_ids(holes, known))
            origin = t
    return keep_ids(fuse_holes(found), known), origin


bad = 0
for state in TRUTH:
    a = view(state, "A")
    b = view(state, "B", known={h.id: h.angle_deg for h in a[0]})
    ours, info = screw_states(a, b)
    theirs = check_state(DIR, state, 4)[0]
    rise = ", ".join(f"{i}:{r:+.1f}" for i, r in sorted(info["rise_mm"].items()))
    miss = max(info["miss_mm"].values())
    same = ours == theirs
    bad += not same
    print(f"{state:13s} ours {ours}\n{'':13s} offline {theirs}  {'SAME' if same else 'DIFFERENT'}; "
          f"rise mm {rise}; worst line gap {miss:.1f} mm; truth: raised screw(s) {TRUTH[state] or 'none'} (notes.txt names)")
print("PASS" if not bad else f"FAIL: {bad} state(s) differ from the offline check")
