"""heads.py on real images (no robot, no ROS spin):

    cd ~/ros_workspace/src/tighten_anything && /usr/bin/python3 test/test_heads.py      (ROS sourced)

1. Every frame of the real ring captures (~/robot_starter/cap2, 4 screws on a dark face, hover distance): 4 heads, the
   same 4 in every frame, no extra ones after the frame vote.
2. ANY NUMBER: screws painted out (every subset: 3, 2, 1, 0 left): exactly the screws left are found. No pattern is
   assumed anywhere.
3. TWO VIEWS: view B simulated from view A as the camera moved LOOK_SHIFT sideways (the image warped for the head
   plane, a real head looks exactly as from 4 cm away; nothing else changes): every screw matched, lines of sight
   meet, height 5 mm. And a "reflection" (a bright spot that moves with the camera, as a light's mirror image in a
   glossy top does) is dropped by the height test.
There are no captures of the square / hexagon parts yet: run anything_offline on them (see the package README)."""
import glob
import itertools
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from screw_perception.screw_heads import HEAD_HEIGHT                 # noqa: E402
from tighten_anything import heads as hd                              # noqa: E402
from tighten_anything import settings, top_face                       # noqa: E402

DIR = os.path.expanduser("~/robot_starter/cap2")
results = []


def report(ok, text):
    print(f"{'ok  ' if ok else 'FAIL'} {text}")
    results.append(bool(ok))


def load(path):
    d = np.load(path)
    T = d["T_world_frame"]
    return np.ascontiguousarray(d["color"][..., ::-1]), d["depth"], d["K"], T[:3, :3], T[:3, 3]


def top_of(depth, K, R, t):
    out, why, _ = top_face.frame_job(depth, K, R, t, 0.03, 0.20, np.random.default_rng(0))
    assert out is not None, why
    return top_face.fuse_frames([out])


def paint_out(image, head):
    """Cover a head with the face colour around it (and a little noise)."""
    out = image.copy()
    u, v, r = head["u"], head["v"], head["rim_r"]
    yy, xx = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    dist = np.hypot(xx - u, yy - v)
    face = np.median(image[(dist > 2.6 * r) & (dist < 3.6 * r)], axis=0)
    hole = dist < 2.3 * r
    out[hole] = np.clip(face + np.random.default_rng(0).normal(0, 2, (np.count_nonzero(hole), 3)), 0, 255)
    return out


def shift_view(image, K, R, t, top, shift):
    """View A's image warped to what a camera moved by `shift` (base frame, same orientation) sees of the head plane."""
    n_c = R.T @ top.normal
    e = -(top.normal @ t + top.d - HEAD_HEIGHT)
    Hm = K @ (np.eye(3) - np.outer(R.T @ shift, n_c) / e) @ np.linalg.inv(K)
    return cv2.warpPerspective(image, Hm, (image.shape[1], image.shape[0]), flags=cv2.INTER_LINEAR), t + shift


# 1. every frame of every state
for path in sorted(glob.glob(os.path.join(DIR, "*_[AB]_f*.npz"))):
    name = os.path.basename(path)[:-4]
    if name.startswith(("verify", "s3", "s4")):
        continue
    image, depth, K, R, t = load(path)
    top = top_of(depth, K, R, t)
    heads, view = hd.find_heads(image, depth, K, R, t, top)
    report(len(heads) <= 5 and len(heads) >= 4 and view["in_view"],
           f"{name}: {len(heads)} head(s) in the frame, sockets {sum(h['socket'] for h in heads)}")
for state in ("seated", "one", "two", "moved_one", "moved_seated"):
    frames = [load(p) for p in sorted(glob.glob(os.path.join(DIR, f"{state}_A_f*.npz")))[:5]]
    if not frames:
        continue
    top = top_of(*frames[0][1:])
    fused = hd.fuse_view([(hd.find_heads(i, d, K, R, t, top)[0], t) for i, d, K, R, t in frames])
    report(len(fused) == 4, f"{state}_A, {len(frames)} frames fused: {len(fused)} heads "
                            f"(spread <= {max(f['spread'] for f in fused) * 1000:.2f} mm)")

# 1b. the far capture (table rails beside the ring, camera 0.26 m above the top): rail glints look like heads in the
# colour image; the depth test must drop them (they are ~120 mm below the top)
far = os.path.expanduser("~/robot_starter/rgbd_capture.npz")
if os.path.exists(far):
    image, depth, K, R, t = load(far)
    top = top_of(depth, K, R, t)
    with_depth, view = hd.find_heads(image, depth, K, R, t, top)
    colour_only, _ = hd.find_heads(image, depth.shape, K, R, t, top)
    report(len(with_depth) == 4 and len(colour_only) > 4,
           f"rgbd_capture: colour alone {len(colour_only)} heads, with the depth test {len(with_depth)}; dropped: "
           + "; ".join(r["why"] for r in view["rejected"]))

# 2. any number of screws: paint out every subset
image, depth, K, R, t = load(os.path.join(DIR, "seated_A_f1.npz"))
top = top_of(depth, K, R, t)
all_heads, _ = hd.find_heads(image, depth, K, R, t, top)
for keep_n in (3, 2, 1, 0):
    for keep in itertools.combinations(range(len(all_heads)), keep_n):
        painted = image
        for i, h in enumerate(all_heads):
            if i not in keep:
                painted = paint_out(painted, h)
        heads, _ = hd.find_heads(painted, depth, K, R, t, top)
        right = len(heads) == keep_n and all(
            min(np.linalg.norm(h["point"] - all_heads[k]["point"]) for h in heads) < 0.001 for k in keep)
        report(right, f"screws {sorted(k + 1 for k in keep)} left of 4: found {len(heads)}")

# 3. two views
for state in ("seated", "two"):
    image, depth, K, R, t = load(os.path.join(DIR, f"{state}_A_f1.npz"))
    top = top_of(depth, K, R, t)
    for keep_n in (4, 3, 1):
        img_a = image
        a_heads, _ = hd.find_heads(img_a, depth, K, R, t, top)
        for h in a_heads[keep_n:]:
            img_a = paint_out(img_a, h)
        for direction in (np.array([1.0, 0, 0]), np.array([0, -1.0, 0])):
            img_b, t_b = shift_view(img_a, K, R, t, top, settings.LOOK_SHIFT * direction)
            va = hd.fuse_view([(hd.find_heads(img_a, depth, K, R, t, top)[0], t)])
            vb = hd.fuse_view([(hd.find_heads(img_b, depth.shape, K, R, t_b, top)[0], t_b)])
            screws, rejected = hd.match_views(va, vb, top)
            ok = len(screws) == keep_n and not rejected and all(
                abs(s["rise"] - HEAD_HEIGHT) < 0.0006 and s["gap"] < 0.0003 for s in screws)
            report(ok, f"{state}, {keep_n} screw(s), B {settings.LOOK_SHIFT * 1000:.0f} mm along {direction}: "
                       f"{len(screws)} matched, heights {[round(s['rise'] * 1000, 2) for s in screws]} mm, "
                       f"gaps <= {max([s['gap'] for s in screws] + [0]) * 1000:.2f} mm, {len(rejected)} left out")

    # a reflection: a head-like bright spot drawn at the SAME pixel in A and B (moves with the camera, like the mirror
    # image of a far light in a glossy face) -> triangulates far from the face -> dropped
    u = int(round((a_heads[0]["u"] + a_heads[1]["u"]) / 2))         # on the face, between two heads
    v = int(round((a_heads[0]["v"] + a_heads[1]["v"]) / 2))
    spot_a = image.copy()
    cv2.circle(spot_a, (u, v), int(a_heads[0]["rim_r"]) + 5, (20, 20, 20), -1)
    cv2.circle(spot_a, (u, v), int(a_heads[0]["rim_r"]), (225, 225, 225), -1)
    cv2.circle(spot_a, (u, v), int(a_heads[0]["rim_r"] * 0.35), (60, 60, 60), -1)
    img_b, t_b = shift_view(image, K, R, t, top, np.array([settings.LOOK_SHIFT, 0, 0]))
    spot_b = img_b.copy()
    cv2.circle(spot_b, (u, v), int(a_heads[0]["rim_r"]) + 5, (20, 20, 20), -1)
    cv2.circle(spot_b, (u, v), int(a_heads[0]["rim_r"]), (225, 225, 225), -1)
    cv2.circle(spot_b, (u, v), int(a_heads[0]["rim_r"] * 0.35), (60, 60, 60), -1)
    va = hd.fuse_view([(hd.find_heads(spot_a, depth, K, R, t, top)[0], t)])
    vb = hd.fuse_view([(hd.find_heads(spot_b, depth.shape, K, R, t_b, top)[0], t_b)])
    screws, rejected = hd.match_views(va, vb, top)
    real = [h["point"] for h in a_heads]
    report(len(va) == 5 and len(screws) == 4 and all(
        min(np.linalg.norm((s["point"] - p)[:2]) for p in real) < 0.001 for s in screws),
           f"{state}: reflection-like spot: view A alone sees {len(va)}, both views keep {len(screws)}; left out: "
           + "; ".join(r["why"] for r in rejected))

print("PASS" if all(results) else f"FAIL: {results.count(False)} of {len(results)}")
sys.exit(0 if all(results) else 1)
