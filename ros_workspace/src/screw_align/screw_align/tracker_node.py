#!/usr/bin/env python3
"""screw_tracker: live tracking of ONE target (a screw head, or a ChArUco corner for testing) and the bit-tip error.

    ros2 run screw_align screw_tracker --mode board --corner C5      # test target: a board corner
    ros2 run screw_align screw_tracker                               # screw mode: waits for /screw_align/target

Never moves the arm. Runs on every compressed colour frame it can keep up with (the raw image may not reach Python).

Per frame:
  1. camera, flange and tip poses from TF at the image's own time stamp;
  2. target: board mode -> ChArUco fit, the corner point in the image; screw mode -> predict where the screw is
     (tracking filter), project it into the image, find the head in a small window around it (head_detect),
     cut that pixel's ray with the head-top plane;
  3. tracking filter (track.PlaneTrack): follows the target if it moves, re-locks if it jumps, averages it if it is
     still;
  4. bit tip: the touch-calibrated tip point (camera frame, ~/docs/tip_cam_cal.yaml) moved along the bit axis
     onto the target plane. error = target - tip, both measured in the SAME image, so the hand-eye mostly cancels;
  5. goal = where the controller's tip (screwdriver_frame) has to go = its pose at the image time + error.

Screw-mode input  /screw_align/target  geometry_msgs/PoseStamped in base_link: position = head-top point on the
                  screw axis, orientation z axis = face normal (out of the part). Re-send to re-target.
Outputs           /screw_align/state          std_msgs/String JSON (everything below + status), for the servo
                  /screw_align/goal           PointStamped, base_link: where screwdriver_frame should go
                  /screw_align/error_mm       Vector3Stamped: x, y = error along the target plane axes, z = |error|
                                              (plot it in Foxglove)
                  /screw_align/debug/compressed  zoomed, annotated image (Foxglove Image panel)
                  /screw_align/markers        MarkerArray (target, tip, error arrow), TF base_link -> screw_target
"""
import argparse
import json
import math
import os
import threading
import time

import cv2
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Point, PointStamped, PoseStamped, TransformStamped, Vector3Stamped
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage
from std_msgs.msg import String
from tf2_ros import Buffer, TransformBroadcaster, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from charuco_servo.charuco_pose import rot_to_quat
from charuco_servo.tip_cam_check import T_CV_BOARD, TARGETS, make_detector
from screw_align.head_detect import HEAD_RADIUS_M, find_head, predicted_radius_px
from screw_align.track import PlaneTrack, along_axis_to_plane, pixel_to_plane, project

BASE, CTRL, TIP = "base_link", "tool0_ctrl", "screwdriver_frame"
DEFAULT_CAL = os.path.expanduser("~/docs/tip_cam_cal.yaml")
LOST_AFTER = 5                      # frames without a measurement -> status "lost"


def tf_to_mat(t):
    q, p = t.transform.rotation, t.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = [p.x, p.y, p.z]
    return T


def quat_to_mat(q):
    t = TransformStamped()
    t.transform.rotation = q
    return tf_to_mat(t)[:3, :3]


class Tracker(Node):
    def __init__(self, a):
        super().__init__("screw_tracker")
        self.a = a
        with open(os.path.expanduser(a.cal)) as f:
            cal = yaml.safe_load(f)
        self.cal_frame, self.p_tip = cal["frame"], np.array(cal["p_tip_mm"], float) / 1000.0
        self.K = None
        self.target = None              # (p0, n) in base_link (screw mode)
        self.track = None
        self.missed = 0
        self.last_t = 0.0
        self.board_det = make_detector() if a.mode == "board" else None
        # TF gets its OWN node, spun in its own thread (as charuco_servo's Mover does). With
        # TransformListener(..., self, spin_thread=True) the listener thread and rclpy.spin(self) fight over this
        # node and the buffer stops updating (seen live 10 Dec: "latest data" frozen at start-up).
        self.buf = Buffer()
        self.tf_node = rclpy.create_node("screw_tracker_tf")
        self.tfl = TransformListener(self.buf, self.tf_node)
        self.tf_exec = SingleThreadedExecutor()
        self.tf_exec.add_node(self.tf_node)
        threading.Thread(target=self._spin_tf, daemon=True).start()
        self.tfb = TransformBroadcaster(self)
        self.pub_state = self.create_publisher(String, "/screw_align/state", 5)
        self.pub_goal = self.create_publisher(PointStamped, "/screw_align/goal", 5)
        self.pub_err = self.create_publisher(Vector3Stamped, "/screw_align/error_mm", 5)
        self.pub_img = self.create_publisher(CompressedImage, "/screw_align/debug/compressed", 2)
        self.pub_mk = self.create_publisher(MarkerArray, "/screw_align/markers", 2)
        self.create_subscription(CameraInfo, a.info, self.on_info, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, a.target_topic, self.on_target, 5)
        self.create_subscription(CompressedImage, a.image, self.on_image, qos_profile_sensor_data)
        self.get_logger().info(f"screw_tracker: mode {a.mode}" + (f", corner {a.corner}" if a.mode == "board" else
                               f", waiting for {a.target_topic}") + f"; tip {np.round(self.p_tip * 1000, 2)} mm in "
                               f"{self.cal_frame}")

    def _spin_tf(self):
        try:
            self.tf_exec.spin()
        except Exception:
            pass                        # normal at shutdown

    # ---------------- inputs ----------------
    def on_info(self, m):
        self.K = np.array(m.k, float).reshape(3, 3)

    def on_target(self, m):
        if m.header.frame_id not in ("", BASE):
            self.get_logger().warn(f"target must be in {BASE}, got {m.header.frame_id}")
            return
        p = m.pose.position
        n = quat_to_mat(m.pose.orientation)[:, 2]
        self.target = (np.array([p.x, p.y, p.z]), n / np.linalg.norm(n))
        self.track = None
        self.get_logger().info(f"new target ({p.x:.4f}, {p.y:.4f}, {p.z:.4f}) m")

    def lookup(self, parent, child, stamp):
        # 0.3 s: the ZED's own moving frame (30 Hz) can arrive a little after the image (same wait as tcp_tap_test)
        return tf_to_mat(self.buf.lookup_transform(parent, child, Time.from_msg(stamp), Duration(seconds=0.3)))

    # ---------------- per frame ----------------
    def on_image(self, msg):
        if self.K is None or time.monotonic() - self.last_t < 1.0 / self.a.max_rate:
            return
        self.last_t = time.monotonic()
        t0 = time.monotonic()
        stamp, frame = msg.header.stamp, msg.header.frame_id
        t_img = stamp.sec + stamp.nanosec * 1e-9
        try:
            T_cam = self.lookup(BASE, frame, stamp)
            T_ctrl = self.lookup(BASE, CTRL, stamp)
            T_tip = self.lookup(BASE, TIP, stamp)
            T_cal = T_cam if self.cal_frame == frame else self.lookup(BASE, self.cal_frame, stamp)
        except Exception as e:
            self.publish_state(stamp, {"ok": False, "status": f"no TF at the image time: {str(e)[:300]}"})
            return
        image = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return
        K = self.K
        info = {"ok": False}
        obs, pred_px, axes = None, None, None

        if self.a.mode == "board":
            res = self.board_corner(image, T_cam)
            if res is None:
                info["status"] = "board not seen"
                self.missed += 1
            else:
                p_meas, n, axes = res
                if self.track is None or abs(self.track.n @ n) < 0.999:
                    self.track = PlaneTrack(p_meas, n, t_img)
                info["track"] = self.track.update(p_meas, t_img)
                self.missed = 0
            plane = None if self.track is None else (self.track.origin, self.track.n)
        else:
            if self.target is None:
                self.publish_state(stamp, {"ok": False, "status": "waiting for a target on " + self.a.target_topic})
                return
            p0, n = self.target
            if self.track is None:
                self.track = PlaneTrack(p0, n, t_img)
            plane = (p0, n)
            pred, sigma = self.track.predict(t_img)
            u, v, z = project(K, T_cam, pred)
            r_px = predicted_radius_px(K[0, 0], z, self.a.head_diameter / 2000.0)
            search = float(np.clip(4.0 * sigma * K[0, 0] / z + 15.0 + 6.0 * min(self.missed, 10), 25.0, 160.0))
            pred_px = (u, v, r_px, search)
            obs = find_head(image, (u, v), r_px, search)
            if obs is not None and obs.conf >= self.a.min_conf:
                p_meas = pixel_to_plane(K, T_cam, obs.u, obs.v, p0, n)
                info["track"] = self.track.update(p_meas, t_img)
                # this frame's own line of sight (camera centre -> point on the target plane), unfiltered:
                # screw_cell triangulates the real head height from these (screw_tightening/head_fit.py)
                info["meas"] = np.asarray(p_meas).round(6).tolist()
                info["cam"] = T_cam[:3, 3].round(6).tolist()
                info["conf"] = round(obs.conf, 3)
                info["notes"] = obs.notes
                self.missed = 0
            else:
                self.missed += 1
                info["status"] = "head not found near the prediction" if obs is None else \
                    f"low confidence {obs.conf:.2f}"

        if self.track is None or plane is None:
            self.publish_state(stamp, info)
            return
        est, mode, vel = self.track.estimate(t_img)
        p_plane0, n = plane
        e1, e2 = (axes if axes is not None else (self.track.e1, self.track.e2))
        # bit tip: touch-calibrated point, along the bit axis (flange z) onto the target plane
        tip_cam = (T_cal @ np.r_[self.p_tip, 1.0])[:3]
        axis = T_ctrl[:3, 2]
        tip_on_plane = along_axis_to_plane(tip_cam, axis, est, n)
        height = float(n @ (tip_cam - est))
        err = est - tip_on_plane
        err = err - (err @ n) * n
        goal = T_tip[:3, 3] + err
        ok = self.missed < LOST_AFTER and self.track.updates >= 3
        info.update({
            "ok": bool(ok), "status": info.get("status", "tracking") if ok else "lost",
            "mode": mode, "lost_frames": self.missed,
            "goal": goal.round(6).tolist(), "target": est.round(6).tolist(), "vel": np.asarray(vel).round(5).tolist(),
            "normal": n.round(6).tolist(), "err_mm": [round(float(err @ e1) * 1000, 3), round(float(err @ e2) * 1000, 3)],
            "err_norm_mm": round(float(np.linalg.norm(err)) * 1000, 3), "height_mm": round(height * 1000, 2),
            "latency_s": round(self.get_clock().now().nanoseconds * 1e-9 - t_img, 3),
            "proc_ms": round((time.monotonic() - t0) * 1000, 1),
        })
        self.publish_state(stamp, info)
        self.publish_geometry(stamp, goal, est, tip_on_plane, n, err, e1, e2)
        if self.pub_img.get_subscription_count() > 0:
            self.publish_debug(msg.header, image, K, T_cam, est, tip_on_plane, obs, pred_px, info)

    def board_corner(self, image, T_cam):
        """Board mode: the corner in base_link, the board normal (towards the camera) and its x / y axes."""
        detect, obj = self.board_det
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        cc, ci = detect(gray)
        if ci is None or len(ci) < 6:
            return None
        ids = ci.ravel()
        pts = cc.reshape(-1, 2).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj[ids], pts, self.K, np.zeros(5))
        if not ok:
            return None
        proj, _ = cv2.projectPoints(obj[ids], rvec, tvec, self.K, np.zeros(5))
        if float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts) ** 2, 1)))) > 1.0:
            return None
        T_cv = np.eye(4)
        T_cv[:3, :3] = cv2.Rodrigues(rvec)[0]
        T_cv[:3, 3] = tvec.ravel()
        T_cam_board = T_cv @ T_CV_BOARD
        T_base_board = T_cam @ T_cam_board
        x_mm, y_mm = TARGETS[self.a.corner]
        p = (T_base_board @ np.array([x_mm / 1000.0, y_mm / 1000.0, 0.0, 1.0]))[:3]
        n = T_base_board[:3, 2]
        if n @ (T_cam[:3, 3] - p) < 0:
            n = -n
        return p, n, (T_base_board[:3, 0], T_base_board[:3, 1])

    # ---------------- outputs ----------------
    def publish_state(self, stamp, info):
        info["stamp"] = stamp.sec + stamp.nanosec * 1e-9
        info["kind"] = self.a.mode                   # "screw" or "board": users check it (never servo on the wrong one)
        if self.a.mode == "screw" and self.target is not None:
            info["target_sent"] = self.target[0].round(6).tolist()
        self.pub_state.publish(String(data=json.dumps(info)))

    def publish_geometry(self, stamp, goal, est, tip, n, err, e1, e2):
        g = PointStamped()
        g.header.stamp, g.header.frame_id = stamp, BASE
        g.point.x, g.point.y, g.point.z = map(float, goal)
        self.pub_goal.publish(g)
        e = Vector3Stamped()
        e.header = g.header
        e.vector.x, e.vector.y, e.vector.z = float(err @ e1) * 1000, float(err @ e2) * 1000, \
            float(np.linalg.norm(err)) * 1000
        self.pub_err.publish(e)
        R = np.column_stack([e1, np.cross(n, e1), n])
        q = rot_to_quat(R)
        tf = TransformStamped()
        tf.header = g.header
        tf.child_frame_id = "screw_target"
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, est)
        tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = map(float, q)
        self.tfb.sendTransform(tf)
        arr = MarkerArray()
        for i, (p, rgb) in enumerate(((est, (0.1, 0.9, 0.1)), (tip, (0.95, 0.1, 0.1)))):
            m = Marker()
            m.header = g.header
            m.ns, m.id, m.type, m.action = "screw_align", i, Marker.SPHERE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, p)
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.002
            m.color.r, m.color.g, m.color.b, m.color.a = (*rgb, 0.9)
            arr.markers.append(m)
        a = Marker()
        a.header = g.header
        a.ns, a.id, a.type, a.action = "screw_align", 2, Marker.ARROW, Marker.ADD
        a.points = [Point(x=float(tip[0]), y=float(tip[1]), z=float(tip[2])),
                    Point(x=float(est[0]), y=float(est[1]), z=float(est[2]))]
        a.scale.x, a.scale.y, a.scale.z = 0.0004, 0.0008, 0.001
        a.color.r, a.color.g, a.color.b, a.color.a = 1.0, 0.8, 0.0, 1.0
        arr.markers.append(a)
        self.pub_mk.publish(arr)

    def publish_debug(self, header, image, K, T_cam, est, tip, obs, pred_px, info):
        ue, ve, z = project(K, T_cam, est)
        ut, vt, _ = project(K, T_cam, tip)
        cx, cy = 0.5 * (ue + ut), 0.5 * (ve + vt)
        half = int(max(90, 1.2 * math.hypot(ue - ut, ve - vt) + 60))
        x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
        crop = image[y0:y0 + 2 * half, x0:x0 + 2 * half].copy()
        if crop.size == 0:
            return
        s = 720.0 / max(crop.shape[:2])
        img = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)

        def P(u, v):
            return int(round((u - x0) * s)), int(round((v - y0) * s))
        if pred_px is not None:
            u, v, r, search = pred_px
            cv2.circle(img, P(u, v), int(search * s), (0, 200, 255), 1)          # search window
            cv2.circle(img, P(u, v), int(r * s), (0, 200, 255), 1)               # predicted head
        if obs is not None:
            (ex, ey), (w, h), ang = obs.ellipse
            cv2.ellipse(img, (P(ex, ey), (w * s, h * s), ang), (0, 255, 0), 2)
            if obs.socket is not None:
                cv2.drawMarker(img, P(*obs.socket), (255, 0, 255), cv2.MARKER_DIAMOND, 14, 2)
        cv2.drawMarker(img, P(ue, ve), (0, 255, 0), cv2.MARKER_CROSS, 28, 2)       # tracked target
        cv2.drawMarker(img, P(ut, vt), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 28, 2)  # bit tip on the plane
        cv2.arrowedLine(img, P(ut, vt), P(ue, ve), (0, 220, 255), 2, tipLength=0.2)
        lines = [f"{info.get('status', '')}  [{info.get('mode', '')}]",
                 f"error {info.get('err_norm_mm', float('nan')):.2f} mm  ({info.get('err_mm', ['', ''])[0]}, "
                 f"{info.get('err_mm', ['', ''])[1]})",
                 f"tip {info.get('height_mm', float('nan')):.1f} mm above target   conf {info.get('conf', '-')}",
                 f"latency {info.get('latency_s', 0) * 1000:.0f} ms   proc {info.get('proc_ms', 0):.0f} ms"]
        for i, t in enumerate(lines):
            cv2.putText(img, t, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
            cv2.putText(img, t, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            out = CompressedImage()
            out.header, out.format, out.data = header, "jpeg", enc.tobytes()
            self.pub_img.publish(out)


def main():
    p = argparse.ArgumentParser(description="Live tracker for one screw head (or a ChArUco corner).")
    p.add_argument("--mode", choices=["screw", "board"], default="screw")
    p.add_argument("--corner", default="C5", choices=sorted(TARGETS), help="board mode: which corner")
    p.add_argument("--image", default="/camera_1/zed_node/rgb/color/rect/image/compressed")
    p.add_argument("--info", default="/camera_1/zed_node/rgb/color/rect/camera_info")
    p.add_argument("--cal", default=DEFAULT_CAL, help="touch calibration (tip point in the camera frame)")
    p.add_argument("--target-topic", default="/screw_align/target")
    p.add_argument("--max-rate", type=float, default=15.0, help="frames per second processed (at most)")
    p.add_argument("--head-diameter", type=float, default=HEAD_RADIUS_M * 2000.0,
                   help="screw mode: visible head diameter, mm (8.4 measured on the ring's M4x12 screws)")
    p.add_argument("--min-conf", type=float, default=0.35, help="screw mode: ignore head fits below this")
    a = p.parse_args(rclpy.utilities.remove_ros_args()[1:])
    rclpy.init()
    node = Tracker(a)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
