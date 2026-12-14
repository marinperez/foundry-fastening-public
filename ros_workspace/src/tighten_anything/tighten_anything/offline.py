"""screw_anything's part + screw detection on saved captures (no robot, nothing moves, no ROS needed).

    ros2 run tighten_anything anything_offline ~/anything_captures --expect square=6 hex=5

Captures: ~/robot_starter/capture_rgbd.py files named <setup>_A.npz and <setup>_B.npz (or <setup>_A_f1.npz,
<setup>_A_f2.npz, ... for several frames per view). The setup name before the first "_" or digit is matched against
--expect (square1, square2 -> "square"). For each setup it prints the part (size, height), the heads seen from A
alone and from B alone, the screws both views agree on (with their heights), what was left out and why, and saves
<out>/<setup>.png (view A with the screws drawn: green = screw, red cross = left out).
Exit code 0 only if every setup with an --expect value found exactly that many screws.
"""
import argparse
import glob
import os
import re
import sys

import cv2
import numpy as np

from tighten_anything import heads as hd
from tighten_anything import settings, top_face


def load(paths):
    frames = []
    for p in paths:
        d = np.load(p)
        T = d["T_world_frame"]
        frames.append((np.ascontiguousarray(d["color"][..., ::-1]), d["depth"], d["K"], T[:3, :3], T[:3, 3]))
    return frames


def view_heads(frames, top, name, notes):
    got = []
    for image, depth, K, R, t in frames:
        heads, view = hd.find_heads(image, depth, K, R, t, top)
        if not view["in_view"]:
            notes.append(f"view {name}: the part is NOT fully in the image")
        notes += [f"view {name}: left out a head-like spot: {r['why']}" for r in view["rejected"]]
        got.append((heads, t))
    return hd.fuse_view(got), [len(h) for h, _ in got]


def run_setup(name, a_paths, b_paths, out_dir, min_top, max_top):
    A, B = load(a_paths), load(b_paths)
    rng = np.random.default_rng(0)
    found, why = [], ""
    for image, depth, K, R, t in A:
        frame, why, rng = top_face.frame_job(depth, K, R, t, min_top, max_top, rng)
        if frame is not None:
            found.append(frame)
    if not found:
        print(f"[{name}] PART NOT FOUND: {why}")
        return None
    try:
        top = top_face.fuse_frames(found)
    except RuntimeError as error:
        print(f"[{name}] PART REFUSED: {error}")
        return None
    notes = []
    view_a, per_a = view_heads(A, top, "A", notes)
    view_b, per_b = view_heads(B, top, "B", notes)
    screws, rejected = hd.match_views(view_a, view_b, top)
    hd.number_screws(screws, top)
    print(f"[{name}] part top {top.size[0] * 1000:.0f} x {top.size[1] * 1000:.0f} mm, {top.height * 1000:.0f} mm above "
          f"the table, {len(top.outline)} outline corners" + (f", {top.steps} lower face(s) skipped" if top.steps else ""))
    print(f"[{name}] heads per frame: A {per_a}, B {per_b}; view A alone: {len(view_a)}, view B alone: {len(view_b)}; "
          f"BOTH VIEWS AGREE ON {len(screws)} SCREW(S)")
    for s in screws:
        print(f"    S{s['id']}: head {s['rise'] * 1000:5.1f} mm above the top, lines of sight {s['gap'] * 1000:.2f} mm "
              f"apart, socket seen in {s['a']['socket'] * 100:.0f} % / {s['b']['socket'] * 100:.0f} % of frames, depth image "
              f"says {(s['a'].get('depth_rise') or float('nan')) * 1000:.1f} mm"
              + ("   (too high: would NOT be driven)" if s["rise"] > settings.MAX_DRIVE_RISE else ""))
    for r in rejected:
        print(f"    left out: {r['why']}")
    for note in notes:
        print(f"    {note}")
    image, depth, K, R, t = A[-1]
    order = [s["id"] for s in screws]
    picture = hd.draw_screws(image, K, R, t, top, screws, order, rejected,
                             f"{name}: {len(screws)} screws (A alone {len(view_a)}, B alone {len(view_b)})")
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, f"{name}.png"), picture)
    return len(screws), len(view_a), len(view_b)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", nargs="?", default=os.path.expanduser("~/anything_captures"))
    ap.add_argument("--expect", nargs="*", default=[], help="kind=count, e.g. square=6 hex=5")
    ap.add_argument("--out", default=None, help="where to save the pictures (default <folder>/results)")
    ap.add_argument("--min-height", type=float, default=settings.MIN_TOP_HEIGHT)
    ap.add_argument("--max-height", type=float, default=settings.MAX_TOP_HEIGHT)
    args = ap.parse_args()
    folder = os.path.expanduser(args.folder)
    out_dir = args.out or os.path.join(folder, "results")
    expect = {}
    for item in args.expect:
        kind, _, count = item.partition("=")
        expect[kind] = int(count)
    setups = sorted({re.sub(r"_[AB](_f\d+)?\.npz$", "", os.path.basename(p))
                     for p in glob.glob(os.path.join(folder, "*_[AB]*.npz"))})
    if not setups:
        sys.exit(f"no <setup>_A.npz / <setup>_B.npz files in {folder}")
    bad = 0
    for name in setups:
        a = sorted(glob.glob(os.path.join(folder, f"{name}_A.npz")) + glob.glob(os.path.join(folder, f"{name}_A_f*.npz")))
        b = sorted(glob.glob(os.path.join(folder, f"{name}_B.npz")) + glob.glob(os.path.join(folder, f"{name}_B_f*.npz")))
        if not a or not b:
            print(f"[{name}] needs both an A and a B capture; skipped")
            bad += 1
            continue
        result = run_setup(name, a, b, out_dir, args.min_height, args.max_height)
        kind = re.match(r"[a-zA-Z]+", name).group(0) if re.match(r"[a-zA-Z]+", name) else name
        if kind in expect:
            want = expect[kind]
            got = None if result is None else result[0]
            ok = got == want
            bad += not ok
            print(f"[{name}] expected {want} screws: {'PASS' if ok else 'FAIL'}"
                  + ("" if result is None else f" (one view alone would have given A {result[1]}, B {result[2]})"))
        print()
    print(f"pictures in {out_dir}")
    print("ALL PASS" if not bad else f"{bad} setup(s) failed or were skipped")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
