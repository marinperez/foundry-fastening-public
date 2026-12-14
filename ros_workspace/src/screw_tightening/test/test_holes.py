"""Screws vs empty holes, offline (no robot):  /usr/bin/python3 test/test_holes.py [--step N]   (ROS sourced)

Takes real captures with all 4 screws in (~/robot_starter/cap2), paints out every combination of screws (there are
no captures with real empty holes yet), and checks perception.find_holes_in_frame against the unpainted image.
"""
import argparse
import glob
import itertools
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_screw_centers import load, perturb
from screw_perception.screw_heads import Head   # noqa: F401
from screw_tightening.perception import Hole, _fit_square, find_holes_in_frame, fuse_holes, keep_ids


def paint_out(image, hole, r, rng, hole_gray, K, R, t, part):
    """Cover a screw (and its side / shadow) with face colour, then draw an empty hole where it meets the face."""
    foot = hole.point.copy()
    foot[2] = part.center[2]
    cam = R.T @ (foot - t)
    foot = np.array([K[0, 0] * cam[0] / cam[2] + K[0, 2], K[1, 1] * cam[1] / cam[2] + K[1, 2]])
    head = np.array(hole.px)
    away = (foot - head) / max(np.linalg.norm(foot - head), 1e-6)
    yy, xx = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    d = np.hypot(xx - head[0], yy - head[1])
    face = np.median(image[(d > 2.5 * r) & (d < 3.5 * r)], axis=0)
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.line(mask, tuple(np.rint(head - 0.3 * r * away).astype(int)), tuple(np.rint(foot + 1.8 * r * away).astype(int)),
             255, int(3.0 * r))
    image[mask > 0] = np.clip(face + rng.normal(0, 2, (np.count_nonzero(mask), 3)), 0, 255)
    cv2.circle(image, tuple(np.rint(foot).astype(int)), max(2, round(0.55 * r)), (hole_gray,) * 3, -1)


def test_fit_square():
    square = 0.030 * np.exp(1j * (0.3 + np.pi / 2 * np.arange(4))) + (0.003 + 0.002j)
    for n in (2, 3, 4):
        for keep in itertools.combinations(range(4), n):
            holes, filled = _fit_square(square[list(keep)])
            assert len(filled) == n
            assert all(np.abs(holes - z).min() < 1e-6 for z in square), keep
    holes, filled = _fit_square(square[:1] - (0.003 + 0.002j))
    assert len(filled) == 1 and len(holes) == 4
    holes, filled = _fit_square(np.append(square[:3], 0.02 + 0.0j))      # a false circle inside the ring is ignored
    assert len(filled) == 3 and 3 not in filled.values()
    assert _fit_square(np.array([0.001 + 0j]))[0] is None                # a spot in the middle is not a screw
    print("fit_square ok")


def test_fuse():
    def frame(kinds, shift=0.0):
        return [Hole(id=i + 1, kind=k, point=np.array([x + shift, y, 0.1]), angle_deg=a)
                for i, (k, (x, y), a) in enumerate(zip(kinds, ((.03, 0), (0, .03), (-.03, 0), (0, -.03)),
                                                      (1.0, 90.0, 180.0, 270.0)))]
    a, b = ["screw", "hole", "screw", "screw"], ["screw", "screw", "screw", "screw"]
    out = fuse_holes([frame(a), frame(a, .001), frame(b)])
    assert [h.kind for h in out] == a and [h.id for h in out] == [1, 2, 3, 4]
    wrapped = frame(a)
    wrapped[0].angle_deg = 359.5                                         # 359.5 and 1 deg are the same place
    out = fuse_holes([frame(a), wrapped, wrapped])
    assert abs((out[0].point - [.03, 0, .1])[0]) < 1e-9 or abs((out[-1].point - [.03, 0, .1])[0]) < 1e-9
    try:
        fuse_holes([frame(a), frame(b)])
        raise AssertionError("a tie must raise")
    except RuntimeError:
        pass
    print("fuse_holes ok")


def test_keep_ids():
    def ring(turn, first=0):                         # hole k's true name is in .px; listed starting anywhere
        out = [Hole(id=0, px=(k, k), angle_deg=(5.0 + 90 * k + turn) % 360) for k in range(4)]
        return out[first:] + out[:first]
    holes = keep_ids(ring(0), None)
    names = {h.id: h.px for h in holes}
    for turn in list(range(0, 400, 13)) + list(range(400, -400, -40)):      # full turns both ways, in steps
        holes = keep_ids(ring(turn, first=turn % 4), {h.id: h.angle_deg for h in holes})
        assert {h.id: h.px for h in holes} == names, turn
    for jitter in (-7, 3, -6, 0):                    # hole 1 sits at 5 deg: wobbling across 0 used to renumber all
        holes = keep_ids(ring(jitter), {h.id: h.angle_deg for h in holes})
    assert {h.id: h.px for h in holes} == names
    print("keep_ids ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=5, help="use every Nth capture")
    a = ap.parse_args()
    test_fit_square()
    test_fuse()
    test_keep_ids()
    files = sorted(f for f in glob.glob(os.path.expanduser("~/robot_starter/cap2/*_f*.npz"))
                   if not os.path.basename(f).startswith("verify_"))     # verify_*: later runs, contents not known
    if not files:
        print("SKIP: no captures in ~/robot_starter/cap2")
        return 0
    rng = np.random.default_rng(0)
    for path in files:                                                    # real images, nothing painted
        image, depth, K, R, t, part = load(path)
        holes, text, _ = find_holes_in_frame(image, depth.shape, K, R, t, part)
        assert holes and all(h.kind == "screw" for h in holes), (path, text)
    print(f"{len(files)} real captures: 4 screws, 0 holes in every one")

    wrong = 0
    for n in (4, 3, 2, 1, 0):
        right = rejected = total = 0
        errors = []
        for path in files[::a.step]:
            image, depth, K, R, t, part = load(path)
            truth, _, _ = find_holes_in_frame(image, depth.shape, K, R, t, part)
            for keep in itertools.combinations(range(4), n):
                for hole_gray in (20, 110):                              # dark hole / hole with grey metal below
                    img = image.copy()
                    for k in range(4):
                        if k not in keep:
                            paint_out(img, truth[k], 12.0, rng, hole_gray, K, R, t, part)
                    img, _ = perturb(img, rng)
                    total += 1
                    got, text, _ = find_holes_in_frame(img, depth.shape, K, R, t, part)
                    if got is None:
                        rejected += 1
                        continue
                    ok = True
                    for k, true in enumerate(truth):
                        g = min(got, key=lambda h: np.linalg.norm((h.point - true.point)[:2]))
                        ok &= g.kind == ("screw" if k in keep else "hole")
                        if g.kind == "hole":
                            errors.append(np.linalg.norm((g.point - true.point)[:2]) * 1000)
                    right += ok
                    if not ok:
                        wrong += 1
                        print("  WRONG", os.path.basename(path), "kept", keep, "->", [h.kind for h in got])
        print(f"{n} screws: {right}/{total} right, {rejected} rejected, {total - right - rejected} wrong"
              + (f"; hole position off by median {np.median(errors):.1f}, max {np.max(errors):.1f} mm" if errors else ""))
    print("PASS" if wrong == 0 else "FAIL")
    return int(wrong > 0)


if __name__ == "__main__":
    sys.exit(main())
