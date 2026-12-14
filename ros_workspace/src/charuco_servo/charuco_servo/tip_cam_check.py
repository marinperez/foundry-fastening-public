#!/usr/bin/env python3
"""
tip_cam_check: use the wrist ZED as a ruler for the bit tip.

Run with the bring-up launch already up (it starts the cameras and charuco_detector).
Three modes:

1. CHECK  (is it possible?)  Tip anywhere over the board, roughly 10-30 mm up.
     ros2 run charuco_servo tip_cam_check --tip-px 1450 1210 --height-mm 20

2. TOUCH  (one-time calibration)  Lower the tip until it just pinches a slip of paper, then
     ros2 run charuco_servo tip_cam_check --tip-px 1450 1210 --touch --bit-radius-mm 2.0
   Averages --frames images and saves the tip as a 3D point in the camera frame (--out,
   default ~/docs/tip_cam_cal.yaml). Redo it only if the bit, camera or mount moves.

3. LIVE   (digital ruler; needs the saved file)  Tip anywhere over the board, any height.
     ros2 run charuco_servo tip_cam_check --cal
   Prints where the tip is in the charuco_board frame and how high above the paper, from
   the image alone (no hand-eye, no kinematics). tcp_tap_test --camera-cal uses the same file.

4. PIXEL-CHECK  (startup check, never moves the arm)  Hover the tip 15-40 mm over white paper.
     ros2 run charuco_servo tip_cam_check --pixel-check
   Finds the bit end in the image by itself, compares it with tip_px in the saved calibration
   (~/docs/tip_cam_cal.yaml) and says PASS (<= 5 px) or WARN (bit may have moved: redo TOUCH).
   Saves an annotated crop to ~/docs/tip_pixel_check.png and publishes it on /tip_cam_check/image
   (stored pixel red, found pixel green).

--tip-px: the END of the bit in the rect image (Foxglove hover X/Y). The bit shows up as a bar
  pointing at the image center; its end is the end nearest the center. Pick the middle of the
  bar's width, right at the end, zoomed in. Each pixel is ~0.15 mm at tap height.
--bit-radius-mm: half the bit's diameter (calipers). The end of the bar in the image is the
  edge of the bit facing the camera's axis, not its center; this shifts the point onto the axis.
--height-mm (CHECK only): how far the tip is above the paper. Each 1 mm wrong moves the answer
  ~0.5 mm sideways, so CHECK numbers are rough; TOUCH and LIVE do not use it.
"""
import argparse
import datetime
import os
import time

import numpy as np
import cv2
import yaml
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from sensor_msgs.msg import Image, CameraInfo
import tf2_ros

SQUARE, MARKER = 0.03556, 0.021336          # Standard Bots 437-00020-A, 5 x 7, DICT_6X6_250
TARGETS = {"C1": (-53.34, 88.90), "C2": (53.34, 88.90), "C3": (-53.34, -88.90),
           "C4": (53.34, -88.90), "C5": (17.78, -17.78)}      # same as tcp_tap_test (mm)
DEFAULT_CAL = os.path.expanduser("~/docs/tip_cam_cal.yaml")
# Your charuco_board frame inside OpenCV's board frame: origin at the grid center, x the same,
# y and z flipped (z out of the board). Checked against charuco_detector's TF on 8 Dec (0.3 mm).
T_CV_BOARD = np.eye(4)
T_CV_BOARD[:3, :3] = np.diag([1.0, -1.0, -1.0])
T_CV_BOARD[:3, 3] = [5 * SQUARE / 2, 7 * SQUARE / 2, 0.0]


# ---------------------------------------------------------------------------------- helpers
# Image <-> numpy without cv_bridge (Humble's cv_bridge is built for NumPy 1.x and crashes
# with NumPy 2).
_CHANNELS = {"bgra8": 4, "rgba8": 4, "bgr8": 3, "rgb8": 3, "mono8": 1}


def msg_to_bgr(msg):
    ch = _CHANNELS.get(msg.encoding)
    if ch is None:
        raise ValueError(f"unsupported image encoding {msg.encoding}")
    a = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    a = a[:, :msg.width * ch].reshape(msg.height, msg.width, ch)
    conv = {"bgra8": cv2.COLOR_BGRA2BGR, "rgba8": cv2.COLOR_RGBA2BGR,
            "rgb8": cv2.COLOR_RGB2BGR, "mono8": cv2.COLOR_GRAY2BGR}.get(msg.encoding)
    return cv2.cvtColor(a, conv) if conv is not None else a.copy()


def bgr_to_msg(img, header):
    out = Image()
    out.header = header
    out.height, out.width = img.shape[:2]
    out.encoding = "bgr8"
    out.is_bigendian = 0
    out.step = out.width * 3
    out.data = np.ascontiguousarray(img).tobytes()
    return out


def make_detector():
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    if hasattr(cv2.aruco, "CharucoDetector"):                    # OpenCV >= 4.7
        board = cv2.aruco.CharucoBoard((5, 7), SQUARE, MARKER, d)
        det = cv2.aruco.CharucoDetector(board)

        def detect(gray):
            cc, ci, _, _ = det.detectBoard(gray)
            return cc, ci
        obj = board.getChessboardCorners()
    else:                                                        # OpenCV 4.5 / 4.6
        board = cv2.aruco.CharucoBoard_create(5, 7, SQUARE, MARKER, d)

        def detect(gray):
            mc, mi, _ = cv2.aruco.detectMarkers(gray, d)
            if mi is None or len(mi) == 0:
                return None, None
            _, cc, ci = cv2.aruco.interpolateCornersCharuco(mc, mi, gray, board)
            return cc, ci
        obj = board.chessboardCorners
    return detect, np.asarray(obj, dtype=np.float64).reshape(-1, 3)


def tf_to_mat(t):
    q, p = t.transform.rotation, t.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = [p.x, p.y, p.z]
    return T


def ray_hit(T_cam_board, K, u, v, h):
    """Point where the ray through pixel (u, v) meets the plane `h` m above the board (on the
    camera's side). Returns it in the camera frame (m), or None."""
    R, t = T_cam_board[:3, :3], T_cam_board[:3, 3]
    d = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    o_b, d_b = -R.T @ t, R.T @ d                  # camera origin and ray in the board frame
    zh = h if o_b[2] > 0 else -h
    if abs(d_b[2]) < 1e-9:
        return None
    s = (zh - o_b[2]) / d_b[2]
    return s * d if s > 0 else None


def rim_to_axis(p_rim, axis, r):
    """The end of the bit's silhouette is the rim point nearest the camera's optical axis.
    Step `r` outward (away from the optical axis, perpendicular to the bit) to reach the bit's
    centerline. p_rim, axis in the camera frame; axis points from the flange toward the tip."""
    if r <= 0:
        return p_rim
    a = axis / np.linalg.norm(axis)
    v = p_rim / np.linalg.norm(p_rim)
    n = v - (v @ a) * a
    nn = np.linalg.norm(n)
    return p_rim if nn < 1e-6 else p_rim + r * n / nn


def in_board(T_cam_board, p_cam):
    """Camera-frame point -> board frame, with z = height on the camera's side of the board."""
    p = (np.linalg.inv(T_cam_board) @ np.r_[p_cam, 1.0])[:3]
    if (-T_cam_board[:3, :3].T @ T_cam_board[:3, 3])[2] < 0:   # board z points away from camera
        p[2] = -p[2]
    return p


def load_cal(path):
    with open(os.path.expanduser(path)) as f:
        d = yaml.safe_load(f)
    return d["frame"], np.array(d["p_tip_mm"], dtype=float) / 1000.0


def nearest_target(xy):
    name, (tx, ty) = min(TARGETS.items(), key=lambda kv: np.hypot(xy[0] - kv[1][0], xy[1] - kv[1][1]))
    return name, xy[0] - tx, xy[1] - ty


# ---------------------------------------------------------------------------------- pixel check
def find_bit_end(gray, stored, pp, half=120):
    """Find the end of the dark bit bar in a (2*half)-px box around `stored` (u, v).
    The bar enters the box from the side away from the principal point `pp` and points at pp.
    Returns a dict: ok (confident), why, px (u, v in the full image or None), box, mask pixels,
    length/width/elongation/angle of the bar. Assumes a light background."""
    H, W = gray.shape
    u, v = float(stored[0]), float(stored[1])
    x0, y0 = int(max(0, round(u) - half)), int(max(0, round(v) - half))
    x1, y1 = int(min(W, round(u) + half)), int(min(H, round(v) + half))
    res = {"ok": False, "why": "", "px": None, "box": (x0, y0, x1, y1), "pts": None,
           "axis": None, "length": 0.0, "width": 0.0, "elong": 0.0, "angle": float("nan")}
    crop = gray[y0:y1, x0:x1]
    h, w = crop.shape
    if h < 60 or w < 60:
        res["why"] = "box is mostly outside the image"
        return res
    crop = cv2.GaussianBlur(crop, (5, 5), 0)
    thr, _ = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (crop < thr).astype(np.uint8)
    if mask.sum() == 0 or mask.sum() == mask.size:
        res["why"] = "no dark/light split in the box"
        return res
    bg, fg = float(np.median(crop[mask == 0])), float(np.median(crop[mask == 1]))
    if bg - fg < 50:
        res["why"] = f"low contrast (background {bg:.0f}, bar {fg:.0f}): need a light background"
        return res
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    d = np.array([pp[0] - u, pp[1] - v])
    d = d / np.linalg.norm(d) if np.linalg.norm(d) > 1 else np.array([-1.0, -1.0]) / np.sqrt(2)
    c0 = np.array([u - x0, v - y0])
    best = None
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 200:
            continue
        ys, xs = np.nonzero(lab == i)
        edge = (xs == 0) | (ys == 0) | (xs == w - 1) | (ys == h - 1)
        far = edge & (((np.stack([xs, ys], 1) - c0) @ d) < -0.3 * half)
        if far.any() and (best is None or len(xs) > len(best[1])):
            best = (i, xs, ys)
    if best is None:
        res["why"] = "no dark bar touching the box edge away from the principal point"
        return res
    _, xs, ys = best
    if len(xs) > 0.5 * mask.size:
        res["why"] = "dark region fills the box (background not light?)"
        return res
    P = np.stack([xs, ys], 1).astype(float)
    m = P.mean(axis=0)
    ev, evec = np.linalg.eigh(np.cov((P - m).T))
    e1, e2 = evec[:, 1], evec[:, 0]
    if e1 @ d < 0:
        e1 = -e1
    t, s = (P - m) @ e1, (P - m) @ e2
    tmax = t.max()
    tail = t >= tmax - 3.0
    end = m + e1 * tmax + e2 * s[tail].mean()          # end of the bar, middle of its width
    mid = np.abs(t - 0.5 * (tmax + t.min())) < 5
    res.update(px=(float(end[0] + x0), float(end[1] + y0)), pts=(xs + x0, ys + y0),
               axis=(float(e1[0]), float(e1[1])), length=float(tmax - t.min()),
               width=float(np.ptp(s[mid]) + 1) if mid.any() else 0.0,
               elong=float(np.sqrt(ev[1] / max(ev[0], 1e-9))),
               angle=float(np.degrees(np.arccos(np.clip(e1 @ d, -1, 1)))))
    probs = []
    if res["length"] < 50:
        probs.append(f"bar only {res['length']:.0f} px long")
    if res["elong"] < 3:
        probs.append(f"not bar-shaped (elongation {res['elong']:.1f})")
    if res["angle"] > 30:
        probs.append(f"bar points {res['angle']:.0f} deg away from the principal point")
    res["why"] = "; ".join(probs)
    res["ok"] = not probs
    return res


class PixelCheck(Node):
    """--pixel-check: a few frames -> find the bit end -> compare with the stored pixel."""
    def __init__(self, a, stored):
        super().__init__("tip_pixel_check")
        self.a, self.stored = a, stored
        self.pp = None
        self.frames = []
        self.last = 0.0
        self.pub = self.create_publisher(Image, "/tip_cam_check/image", 1)
        self.create_subscription(CameraInfo, a.info, self.on_info, 1)
        self.create_subscription(Image, a.image, self.on_image, 1)

    def on_info(self, m):
        self.pp = (m.k[2], m.k[5])

    def on_image(self, msg):
        if self.pp is None or len(self.frames) >= self.a.pixel_frames or time.monotonic() - self.last < 0.3:
            return
        self.last = time.monotonic()
        img = msg_to_bgr(msg)
        r = find_bit_end(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), self.stored, self.pp, self.a.box // 2)
        self.frames.append((img, r, msg.header))
        print(f"frame {len(self.frames)}/{self.a.pixel_frames}: "
              + (f"bit end ({r['px'][0]:.1f}, {r['px'][1]:.1f}) px, len {r['length']:.0f}, width {r['width']:.0f}, "
                 f"elong {r['elong']:.1f}, angle {r['angle']:.0f} deg" if r["px"] else "no bar")
              + ("" if r["ok"] else f"  [{r['why']}]"), flush=True)


def run_pixel_check(a):
    path = os.path.expanduser(a.cal or DEFAULT_CAL)
    with open(path) as f:
        stored = tuple(float(x) for x in yaml.safe_load(f)["tip_px"])
    if a.tip_px:
        stored = tuple(a.tip_px)
    print(f"stored tip pixel (from {path}): ({stored[0]:.0f}, {stored[1]:.0f})")
    rclpy.init()
    node = PixelCheck(a, stored)
    t0 = time.monotonic()
    while rclpy.ok() and len(node.frames) < a.pixel_frames and time.monotonic() - t0 < 20:
        rclpy.spin_once(node, timeout_sec=0.1)
    code = 1
    if not node.frames:
        print("RESULT: no images in 20 s (cameras running? raw image topic may not reach Python).")
    else:
        good = [r for _, r, _ in node.frames if r["ok"]]
        # frame to draw: the last confident one, else the last one
        img, r_last, hdr = next(((i, r, h) for i, r, h in reversed(node.frames) if r["ok"]), node.frames[-1])
        found, spread = None, None
        if len(good) >= max(2, (len(node.frames) + 1) // 2):
            pts = np.array([r["px"] for r in good])
            found = tuple(np.median(pts, axis=0))
            spread = float(np.max(np.linalg.norm(pts - np.median(pts, axis=0), axis=1)))
        offset = None if found is None else (found[0] - stored[0], found[1] - stored[1])
        dist = None if offset is None else float(np.hypot(*offset))
        x0, y0, x1, y1 = r_last["box"]
        sc = 3
        crop = cv2.resize(img[y0:y1, x0:x1], None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
        if r_last["pts"] is not None:
            m = np.zeros(img.shape[:2], np.uint8)
            m[r_last["pts"][1], r_last["pts"][0]] = 255
            cnt, _ = cv2.findContours(cv2.resize(m[y0:y1, x0:x1], None, fx=sc, fy=sc,
                                                 interpolation=cv2.INTER_NEAREST),
                                      cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(crop, cnt, -1, (0, 255, 255), 1)

        def to_crop(p):
            return int(round((p[0] - x0 + 0.5) * sc)), int(round((p[1] - y0 + 0.5) * sc))
        cv2.drawMarker(crop, to_crop(stored), (0, 0, 255), cv2.MARKER_CROSS, 40, 2)
        cv2.circle(crop, to_crop(stored), 14, (0, 0, 255), 2)
        draw_found = found or r_last["px"]
        if draw_found:
            cv2.drawMarker(crop, to_crop(draw_found), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 40, 2)
            cv2.circle(crop, to_crop(draw_found), 9, (0, 255, 0), 2)
        if found is None:
            verdict = "NOT CONFIDENT: " + (r_last["why"] or "bar found in too few frames")
        elif dist <= a.pixel_tol:
            verdict = f"PASS  offset {dist:.1f} px"
        else:
            verdict = f"WARN  offset {dist:.1f} px: bit may have moved, redo the touch calibration"
        cv2.putText(crop, verdict[:60], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3)
        cv2.putText(crop, verdict[:60], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
        cv2.putText(crop, "red = stored, green = found", (8, crop.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        out = os.path.expanduser("~/docs/tip_pixel_check.png")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cv2.imwrite(out, crop)
        msg = bgr_to_msg(crop, hdr)
        for _ in range(5):                       # a few times so a late Foxglove subscriber sees it
            node.pub.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.2)
        print(f"\nconfident frames: {len(good)}/{len(node.frames)}")
        if found is None:
            print(f"RESULT: {verdict}. Crop saved to {out} for a manual look.")
        else:
            print(f"stored ({stored[0]:.0f}, {stored[1]:.0f})  found ({found[0]:.1f}, {found[1]:.1f})  "
                  f"offset ({offset[0]:+.1f}, {offset[1]:+.1f}) px = {dist:.1f} px  (frame spread {spread:.1f} px)")
            print(f"RESULT: {verdict}. Crop saved to {out}")
            code = 0 if dist <= a.pixel_tol else 1
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    return code


# ---------------------------------------------------------------------------------- node
class TipCam(Node):
    def __init__(self, a):
        super().__init__("tip_cam_check")
        self.a = a
        self.detect, self.obj = make_detector()
        self.K = None
        self.axis = None
        self.buf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.buf, self)
        self.pub = self.create_publisher(Image, "/tip_cam_check/image", 1)
        self.create_subscription(CameraInfo, a.info, self.on_info, 1)
        self.create_subscription(Image, a.image, self.on_image, 1)
        self.last = 0.0
        self.hist = []
        self.touch = []
        self.done = False
        self.board_err = ""
        self.err_shown = 0
        self.cal = load_cal(a.cal) if a.cal else None
        if self.cal:
            self.get_logger().info(f"loaded tip {np.round(self.cal[1] * 1000, 2)} mm in {self.cal[0]}")

    def on_info(self, m):
        self.K = np.array(m.k, dtype=float).reshape(3, 3)

    def lookup(self, parent, child, stamp=None, timeout=0.1):
        when = Time.from_msg(stamp) if stamp is not None else Time()
        return tf_to_mat(self.buf.lookup_transform(parent, child, when, Duration(seconds=timeout)))

    def board_pose_any(self, frame, stamp, T_cv):
        """Board pose in the charuco_board frame: the detector's TF if this process receives it,
        otherwise this script's own OpenCV fit converted with T_CV_BOARD."""
        if self.err_shown < 3:              # stop waiting on the detector TF after 3 misses
            T, src = self.board_pose(frame, stamp)
            if T is not None:
                self.err_shown = 0
                return T, src
            self.err_shown += 1
        if T_cv is not None:
            return T_cv @ T_CV_BOARD, "own fit (charuco_board frame)"
        return None, None

    def board_pose(self, frame, stamp):
        """Detector's board pose for this image; if the detector is slower than the camera,
        its latest pose (fine while the arm is still). Returns (T, label) or (None, None)."""
        try:
            return self.lookup(frame, self.a.board_frame, stamp, timeout=0.3), "detector TF"
        except Exception as e:
            err1 = f"{type(e).__name__}: {e}"
        try:
            t = self.buf.lookup_transform(frame, self.a.board_frame, Time(), Duration(seconds=0.1))
        except Exception as e:
            self.board_err = f"exact: {err1[:160]} || latest: {type(e).__name__}: {str(e)[:160]}"
            return None, None
        img_t = stamp.sec + stamp.nanosec * 1e-9
        tf_t = t.header.stamp.sec + t.header.stamp.nanosec * 1e-9
        age = img_t - tf_t
        if abs(age) > 2.0:
            self.board_err = (f"exact: {err1[:160]} || latest board TF is {age:+.2f} s from the image "
                              f"(image {img_t:.2f}, board {tf_t:.2f})")
            return None, None
        return tf_to_mat(t), f"detector TF (latest, {age:+.2f} s)"

    def bit_axis(self, frame):
        """Flange z (bit direction) in the camera frame; camera z if TF is not there."""
        if self.axis is None:
            try:
                self.axis = self.lookup(frame, self.a.flange_frame)[:3, 2]
            except Exception:
                self.get_logger().warn(f"no TF {frame} -> {self.a.flange_frame}; "
                                       "assuming the bit is along the camera z axis")
                self.axis = np.array([0.0, 0.0, 1.0])
        return self.axis

    def on_image(self, msg):
        period = 0.15 if self.a.touch else 0.5
        if self.done or self.K is None or time.monotonic() - self.last < period:
            return
        self.last = time.monotonic()
        frame = msg.header.frame_id
        img = msg_to_bgr(msg)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # OpenCV's own look: corner count, fit quality (diagnostics + fallback pose)
        cc, ci = self.detect(gray)
        n = 0 if ci is None else len(ci)
        T_cv, reproj = None, float("nan")
        MAX_REPROJ = 1.0                    # px; worse fits come from a misread corner, drop them
        if n >= 6:
            ids = ci.ravel()
            pts = cc.reshape(-1, 2).astype(np.float64)
            ok, rvec, tvec = cv2.solvePnP(self.obj[ids], pts, self.K, np.zeros(5))
            if ok:
                proj, _ = cv2.projectPoints(self.obj[ids], rvec, tvec, self.K, np.zeros(5))
                reproj = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts) ** 2, 1))))
                if reproj <= MAX_REPROJ:
                    T_cv = np.eye(4)
                    T_cv[:3, :3] = cv2.Rodrigues(rvec)[0]
                    T_cv[:3, 3] = tvec.ravel()
            # drawn by hand: drawDetectedCornersCharuco asserts on OpenCV 5's array handling
            for (x, y), i in zip(pts, ids):
                cv2.circle(img, (int(round(x)), int(round(y))), 6, (0, 255, 0), 2)
                cv2.putText(img, str(int(i)), (int(x) + 8, int(y) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        head = f"corners {n:2d}/24 reproj {reproj:4.2f} px | "

        if self.cal:
            self.live(msg, head, T_cv)
        else:
            self.from_pixel(msg, frame, gray, img, T_cv, head)
        self.pub.publish(bgr_to_msg(img, msg.header))

    # -- LIVE: saved 3D tip point -> board frame
    def live(self, msg, head, T_cv):
        frame, p = self.cal
        if frame != msg.header.frame_id:
            T_cv = None                     # own fit is in the image frame; cal is elsewhere
        T, src = self.board_pose_any(frame, msg.header.stamp, T_cv)
        if T is None:
            print(head + "no board pose (board out of view?)", flush=True)
            return
        tip = in_board(T, p) * 1000
        self.hist = (self.hist + [tip])[-10:]
        sd = np.std(self.hist, axis=0) if len(self.hist) > 2 else np.full(3, np.nan)
        name, mx, my = nearest_target(tip[:2])
        print(head + f"{src} | tip ({tip[0]:+7.2f}, {tip[1]:+7.2f}) mm, {tip[2]:5.2f} mm up | "
              f"sd ({sd[0]:.2f}, {sd[1]:.2f}, {sd[2]:.2f}) | nearest {name} miss ({mx:+.2f}, {my:+.2f})",
              flush=True)

    # -- CHECK / TOUCH: ray through the tip pixel meets the board
    def from_pixel(self, msg, frame, gray, img, T_cv, head):
        u, v = self.a.tip_px
        H, W = gray.shape
        x0, x1 = int(max(0, u - 80)), int(min(W, u + 80))
        y0, y1 = int(max(0, v - 80)), int(min(H, v + 80))
        sharp = cv2.Laplacian(gray[y0:y1, x0:x1], cv2.CV_64F).var() if x1 > x0 and y1 > y0 else 0.0
        cv2.circle(img, (int(u), int(v)), 12, (0, 0, 255), 2)
        cv2.drawMarker(img, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 40, 1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 1)
        head += f"sharp {sharp:6.0f} | "

        T, src = self.board_pose_any(frame, msg.header.stamp, T_cv)
        if T is None:
            print(head + "no board pose", flush=True)
            return
        h = 0.0 if self.a.touch else self.a.height_mm / 1000.0
        p_rim = ray_hit(T, self.K, u, v, h)
        if p_rim is None:
            print(head + "ray does not hit the board", flush=True)
            return
        p = rim_to_axis(p_rim, self.bit_axis(frame), self.a.bit_radius_mm / 1000.0)
        tip = in_board(T, p) * 1000

        if self.a.touch:
            self.touch.append(p)
            print(head + f"touch sample {len(self.touch)}/{self.a.frames}: "
                  f"tip in camera {np.round(p * 1000, 2)} mm", flush=True)
            if len(self.touch) >= self.a.frames:
                self.save_touch(frame)
            return

        self.hist = (self.hist + [tip[:2]])[-10:]
        sd = np.std(self.hist, axis=0) if len(self.hist) > 2 else np.full(2, np.nan)
        line = head + (f"board: {src} | cam {abs(T[2, 3]) * 1000:.0f} mm away | "
                       f"tip ({tip[0]:+7.2f}, {tip[1]:+7.2f}) mm sd ({sd[0]:.2f}, {sd[1]:.2f})")
        name, mx, my = nearest_target(tip[:2])
        line += f" | nearest {name} miss ({mx:+.2f}, {my:+.2f})"
        line += f"\n    tip in camera {np.round(p * 1000, 1)} mm"
        try:
            line += f" | TF {self.a.tip_frame}: {np.round(self.lookup(frame, self.a.tip_frame)[:3, 3] * 1000, 1)} mm"
        except Exception:
            line += f" | (no TF for {self.a.tip_frame})"
        print(line, flush=True)

    def save_touch(self, frame):
        P = np.array(self.touch)
        mean, sd = P.mean(axis=0), P.std(axis=0)
        data = {
            "frame": frame,
            "p_tip_mm": [round(float(x), 3) for x in mean * 1000],
            "sd_mm": [round(float(x), 3) for x in sd * 1000],
            "tip_px": [float(x) for x in self.a.tip_px],
            "bit_radius_mm": float(self.a.bit_radius_mm),
            "frames": len(P),
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        print(f"\nTip in {frame}: {data['p_tip_mm']} mm (sd {data['sd_mm']} mm over {len(P)} frames)")
        if max(sd) * 1000 > 0.3:
            print("WARNING: frames disagree by > 0.3 mm. Arm or board moving? Not saving.")
            self.done = True
            return
        try:   # the same point seen from the flange, next to what static_tf_transform says now
            T_fc = self.lookup(self.a.flange_frame, frame)
            p_f = (T_fc @ np.r_[mean, 1.0])[:3] * 1000
            data["p_tip_in_flange_mm"] = [round(float(x), 2) for x in p_f]
            msg = f"In {self.a.flange_frame} (through the camera TF): {np.round(p_f, 1)} mm"
            try:
                msg += f"; static TF {self.a.tip_frame} says {np.round(self.lookup(self.a.flange_frame, self.a.tip_frame)[:3, 3] * 1000, 1)} mm"
            except Exception:
                pass
            print(msg)
        except Exception:
            pass
        os.makedirs(os.path.dirname(os.path.abspath(self.a.out)), exist_ok=True)
        with open(self.a.out, "w") as f:
            yaml.safe_dump(data, f, sort_keys=False)
        print(f"Saved {self.a.out}. Check it with:  ros2 run charuco_servo tip_cam_check --cal")
        self.done = True


def main():
    p = argparse.ArgumentParser(description="Wrist-camera ruler for the bit tip (see module docstring).")
    p.add_argument("--tip-px", nargs=2, type=float, metavar=("U", "V"))
    p.add_argument("--height-mm", type=float, default=20.0, help="CHECK: tip height above the paper")
    p.add_argument("--bit-radius-mm", type=float, default=0.0, help="half the bit diameter")
    p.add_argument("--touch", action="store_true", help="tip is touching the paper: calibrate and save")
    p.add_argument("--frames", type=int, default=20, help="TOUCH: images to average")
    p.add_argument("--out", default=DEFAULT_CAL, help="TOUCH: where to save")
    p.add_argument("--cal", nargs="?", const=DEFAULT_CAL, default=None, help="LIVE: saved calibration")
    p.add_argument("--pixel-check", action="store_true",
                   help="find the bit end in the image and compare with tip_px in the saved calibration")
    p.add_argument("--box", type=int, default=240, help="PIXEL-CHECK: search box size in px")
    p.add_argument("--pixel-frames", type=int, default=5, help="PIXEL-CHECK: frames to use")
    p.add_argument("--pixel-tol", type=float, default=5.0, help="PIXEL-CHECK: PASS if offset <= this (px)")
    p.add_argument("--image", default="/camera_1/zed_node/rgb/color/rect/image")
    p.add_argument("--info", default="/camera_1/zed_node/rgb/color/rect/camera_info")
    p.add_argument("--board-frame", default="charuco_board")
    p.add_argument("--tip-frame", default="screwdriver_frame")
    p.add_argument("--flange-frame", default="tool0_ctrl")
    a = p.parse_args(rclpy.utilities.remove_ros_args()[1:])
    if a.pixel_check:
        raise SystemExit(run_pixel_check(a))
    if a.cal is None and a.tip_px is None:
        p.error("give --tip-px (CHECK / TOUCH) or --cal (LIVE)")
    if a.touch and a.bit_radius_mm <= 0:
        print("note: --bit-radius-mm not given; the saved point will be the bit's edge, not its center")
    rclpy.init()
    node = TipCam(a)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
