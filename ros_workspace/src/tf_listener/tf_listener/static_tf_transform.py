#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from tf2_ros import StaticTransformBroadcaster
import numpy as np


def matrix_to_quat(M):
    """3x3 rotation matrix -> quaternion (x, y, z, w)."""
    tr = M[0, 0] + M[1, 1] + M[2, 2]
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w, x, y, z = 0.25 * s, (M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s
    elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
        s = 2.0 * np.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2])
        w, x, y, z = (M[2, 1] - M[1, 2]) / s, 0.25 * s, (M[0, 1] + M[1, 0]) / s, (M[0, 2] + M[2, 0]) / s
    elif M[1, 1] > M[2, 2]:
        s = 2.0 * np.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2])
        w, x, y, z = (M[0, 2] - M[2, 0]) / s, (M[0, 1] + M[1, 0]) / s, 0.25 * s, (M[1, 2] + M[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1])
        w, x, y, z = (M[1, 0] - M[0, 1]) / s, (M[0, 2] + M[2, 0]) / s, (M[1, 2] + M[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


BIT_LENGTH = 0.093 #0.0922  # m, past the end of the driver's output shaft

class ConstantTransformPublisher(Node):
    def __init__(self):
        super().__init__('static_tf_transform')
        self.br = StaticTransformBroadcaster(self)

        # wrist_3_link (flange) -> left lens, from CAD (m)
        LEFT_LENS = np.array([-0.1235, -0.0494, 0.0241])
        CAM_LINK = LEFT_LENS + np.array([0.025, 0.016, 0.010])

        # Homogeneous transform G_wrist_3_link->camera_1_camera_link
        G_cam = np.array([[0, -1,  0, CAM_LINK[0]],
                          [0,  0, -1, CAM_LINK[1]],
                          [1,  0,  0, CAM_LINK[2]],
                          [0,  0,  0, 1.0]
        ])
        # Tip correction from the camera tap test, 8 Dec (tap_fit --label cam_refine)
        # 9 Dec 2026: x, y updated from tap_fit on the final coverage runs (+0.61, +0.89 mm added to the 8 Dec fit
        # (+1.42, -1.91)); z left at +2.11 (the +0.14 mm fitted z is noise). Previous file: static_tf_transform.py.bak_tipfix1.
        # Check: the C5 tap at wrist 0 and 90 deg (same run) should now give first misses within ~0.3 mm of each other.
        TIP_FIX = np.array([0.00203, -0.00102, 0.00211])   # m, in tool0_ctrl / screwdriver_frame axes

        # Homogeneous transform tool0_ctrl -> screwdriver tip
        G_tool = np.array([[1, 0, 0, -0.0735 + TIP_FIX[0]],
                           [0, 1, 0,  0.0    + TIP_FIX[1]],
                           [0, 0, 1,  0.0523 + BIT_LENGTH + TIP_FIX[2]],
                           [0, 0, 0,  1.0]
        ])

        # Camera from hand-eye (PARK, 11 samples, 1.76 mm / 0.18 deg RMS); overrides the CAD G_cam above.
        # G_cam = flange_T_optical @ inv(link_T_optical), link_T_optical from tf2_echo 8 Dec
        G_cam = np.array([[-0.005301, -0.999937, -0.009850, -0.097330],
                          [-0.010185,  0.009903, -0.999899, -0.032849],
                          # z 0.027411 -> 0.033111 (+5.7 mm along tool0_ctrl z), 9 Dec 2026: the hand-eye depth was
                          # ~5.7 mm off; tap-test heights read ~25.7 mm at a commanded 20 mm hover.
                          [ 0.999934, -0.005200, -0.010237,  0.033111],
                          [ 0.0,       0.0,       0.0,       1.0]])

        # Create TransformStamped
        self.cam_transform = self.make_transform('tool0_ctrl', 'camera_1_camera_link', G_cam)
        self.tool_transform = self.make_transform('tool0_ctrl', 'screwdriver_frame', G_tool)

        # Static transforms are latched: sending once is enough
        self.br.sendTransform([self.cam_transform, self.tool_transform])
        self.get_logger().info(f"Broadcasting camera transform:\n{G_cam}")
        self.get_logger().info(f"Broadcasting tool transform:\n{G_tool}")

    def make_transform(self, parent_frame, child_frame, G):

        t = TransformStamped()

        # Convert rotation matrix to quaternion (x, y, z, w)
        q = matrix_to_quat(G[:3, :3])
        # Populate TransformStamped
        t.header.frame_id = parent_frame
        t.header.stamp = self.get_clock().now().to_msg()
        t.child_frame_id = child_frame

        t.transform.rotation.x = float(q[0])
        t.transform.rotation.y = float(q[1])
        t.transform.rotation.z = float(q[2])
        t.transform.rotation.w = float(q[3])

        t.transform.translation.x = float(G[0, 3])
        t.transform.translation.y = float(G[1, 3])
        t.transform.translation.z = float(G[2, 3])

        return t

def main():
    rclpy.init()
    node = ConstantTransformPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()