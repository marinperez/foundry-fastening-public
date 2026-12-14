#!/usr/bin/env python3
"""
Static goal frames attached to the ChArUco board (the Standard Bots version of the
lab's G3 / `center_pose`):

  charuco_board -> center_pose_target   where `target_frame` should be: `height` m above
                                        the board center, its z axis pointing straight
                                        down into the board, x along board x
  charuco_board -> center_pose          where `ee_frame` (tool0_ctrl, what the controller
                                        reports and moves) must be for that. Command this.

Defaults: the screwdriver tip 50 mm above the board center.
  ros2 run charuco_servo charuco_goal_publisher
Camera looking down from 30 cm instead (for viewing):
  ros2 run charuco_servo charuco_goal_publisher --ros-args \
      -p target_frame:=camera_1_left_camera_frame_optical -p height:=0.30

The ee_frame -> target_frame offset is read from TF at startup (static_tf_transform
+ ZED driver), so after calibration you only update static_tf_transform.py.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import TransformStamped
from tf2_ros import StaticTransformBroadcaster, Buffer, TransformListener

from charuco_servo.charuco_pose import goal_camera_pose, rot_to_quat, quat_to_rot

MIN_HEIGHT = 0.02   # m; never put the target closer than this to the board


def tf_to_matrix(tf):
    T = np.eye(4)
    r, t = tf.transform.rotation, tf.transform.translation
    T[:3, :3] = quat_to_rot([r.x, r.y, r.z, r.w])
    T[:3, 3] = [t.x, t.y, t.z]
    return T


class CharucoGoalPublisher(Node):
    def __init__(self):
        super().__init__('charuco_goal_publisher')
        p = self.declare_parameter
        self.height = p('height', 0.05).value              # m, target above board center
        self.board_frame = p('board_frame', 'charuco_board').value
        self.target_frame = p('target_frame', 'screwdriver_frame').value
        self.ee_frame = p('ee_frame', 'tool0_ctrl').value
        if self.height < MIN_HEIGHT:
            raise ValueError(f"height {self.height} m is below the {MIN_HEIGHT} m minimum")

        self.br = StaticTransformBroadcaster(self)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.timer = self.create_timer(0.5, self.try_publish)
        self.tries = 0

    def try_publish(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.ee_frame, self.target_frame, Time())
        except Exception as e:
            self.tries += 1
            if self.tries % 10 == 1:
                self.get_logger().warn(
                    f"Waiting for {self.ee_frame} -> {self.target_frame} "
                    f"(is static_tf_transform running, and the ZED driver?): {e}")
            return
        self.timer.cancel()
        T_ee_target = tf_to_matrix(tf)

        # Same matrix as the lab's G3: z flipped to point down into the board.
        T_board_targetgoal = goal_camera_pose(self.height)
        T_board_eegoal = T_board_targetgoal @ np.linalg.inv(T_ee_target)

        self.br.sendTransform([
            self.make_tf('center_pose_target', T_board_targetgoal),
            self.make_tf('center_pose', T_board_eegoal),
        ])
        np.set_printoptions(precision=4, suppress=True)
        self.get_logger().info(
            f"Published goal frames under {self.board_frame}: {self.target_frame} "
            f"{self.height} m above the board center.\n"
            f"{self.ee_frame}->{self.target_frame} from TF:\n{T_ee_target}\n"
            f"center_pose ({self.ee_frame} goal):\n{T_board_eegoal}")

    def make_tf(self, child, G):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.board_frame
        t.child_frame_id = child
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, G[:3, 3])
        q = rot_to_quat(G[:3, :3])
        (t.transform.rotation.x, t.transform.rotation.y,
         t.transform.rotation.z, t.transform.rotation.w) = map(float, q)
        return t


def main():
    rclpy.init()
    node = CharucoGoalPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()