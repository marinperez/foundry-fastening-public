"""Record N consecutive frames from the ZED while nothing moves (arm at hover over the ring). Subscribes only;
publishes nothing, never moves the arm. Then: /usr/bin/python3 test/test_screw_centers.py --recording OUT.npz

    /usr/bin/python3 test/record_still.py ~/docs/still_hover.npz 30

Saves per frame: compressed colour (JPEG bytes, what screw_cell uses), depth (float32 m), camera->base_link pose
at the depth stamp and at the colour stamp, the stamps, K. Also the raw colour image if it arrives.
usage: record_still.py OUT.npz N
"""
import sys
import threading
import time

import numpy as np
import rclpy
import rclpy.executors
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rclpy.duration import Duration
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from tf2_ros import Buffer, TransformListener

from screw_perception.screw_detector import depth_image_to_array
from screw_perception.ring_guided_live import image_to_bgr, quaternion_to_matrix

out, N = sys.argv[1], int(sys.argv[2])
rclpy.init()
node = Node("still_recorder_readonly")
tf_node = Node("still_recorder_tf")           # own node + thread: TF must not queue behind the big images
buf = Buffer()
TransformListener(buf, tf_node, spin_thread=False)
tf_exec = rclpy.executors.SingleThreadedExecutor()    # its own executor (not the global one the main loop uses)
tf_exec.add_node(tf_node)
threading.Thread(target=tf_exec.spin, daemon=True).start()
st = {"K": None, "jpg": None, "depth": None, "raw": None}
node.create_subscription(CameraInfo, "/camera_1/zed_node/depth/camera_info",
                         lambda m: st.__setitem__("K", np.array(m.k).reshape(3, 3)), qos_profile_sensor_data)
node.create_subscription(CompressedImage, "/camera_1/zed_node/rgb/color/rect/image/compressed",
                         lambda m: st.__setitem__("jpg", m), qos_profile_sensor_data)
node.create_subscription(Image, "/camera_1/zed_node/depth/depth_registered",
                         lambda m: st.__setitem__("depth", m), qos_profile_sensor_data)
node.create_subscription(Image, "/camera_1/zed_node/rgb/color/rect/image",
                         lambda m: st.__setitem__("raw", m), qos_profile_sensor_data)


def pose(frame, stamp):
    tf = buf.lookup_transform("base_link", frame, Time.from_msg(stamp), timeout=Duration(seconds=0.3))
    T = np.eye(4)
    T[:3, :3] = quaternion_to_matrix(tf.transform.rotation)
    tr = tf.transform.translation
    T[:3, 3] = [tr.x, tr.y, tr.z]
    return T


def sec(s):
    return s.sec + s.nanosec * 1e-9


main_exec = rclpy.executors.SingleThreadedExecutor()
main_exec.add_node(node)
rec = {k: [] for k in ("jpg", "depth", "T_depth", "T_color", "t_depth", "t_color", "raw")}
last = (None, None)
end = time.monotonic() + 30 + 3 * N
while len(rec["jpg"]) < N and time.monotonic() < end:
    main_exec.spin_once(timeout_sec=0.02)
    j, d = st["jpg"], st["depth"]
    if j is None or d is None or st["K"] is None:
        continue
    key = (sec(j.header.stamp), sec(d.header.stamp))
    if key[0] == last[0] or key[1] == last[1]:
        continue
    try:
        Td, Tc = pose(d.header.frame_id, d.header.stamp), pose(j.header.frame_id, j.header.stamp)
    except Exception as e:
        print("tf:", e)
        continue
    last = key
    rec["jpg"].append(np.frombuffer(bytes(j.data), np.uint8))
    rec["depth"].append(depth_image_to_array(d))
    rec["T_depth"].append(Td)
    rec["T_color"].append(Tc)
    rec["t_depth"].append(key[1])
    rec["t_color"].append(key[0])
    r = st["raw"]
    rec["raw"].append(image_to_bgr(r) if r is not None and abs(sec(r.header.stamp) - key[0]) < 0.05 else None)
    print(f"frame {len(rec['jpg'])}: colour-depth dt {1000 * (key[0] - key[1]):+.0f} ms, cam z {Td[2, 3]:.3f}",
          flush=True)

raws = [r for r in rec["raw"] if r is not None]
np.savez_compressed(out, K=st["K"], depth=np.array(rec["depth"]), T_depth=np.array(rec["T_depth"]),
                    T_color=np.array(rec["T_color"]), t_depth=np.array(rec["t_depth"]),
                    t_color=np.array(rec["t_color"]),
                    jpg=np.array(rec["jpg"], dtype=object),
                    raw=np.array(raws) if raws else np.zeros((0,)))
print(f"saved {len(rec['jpg'])} frames ({len(raws)} raw) to {out}")
tf_exec.shutdown()
main_exec.shutdown()
node.destroy_node()
tf_node.destroy_node()
rclpy.shutdown()
