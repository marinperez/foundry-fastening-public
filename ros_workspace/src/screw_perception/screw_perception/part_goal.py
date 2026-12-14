"""Print the command that moves the bit tip to /screw_perception/hover_pose. Does NOT move the robot.

The arm is commanded by tool0 pose in base_link (straight_line move_to_pose), but hover_pose is where
the bit TIP should be, in `world`. This reads hover_pose once, measures tool0 -> screwdriver_frame now
from TF (the same way move_to_charuco does, so the small URDF vs controller gap is included),
and prints the move_to_pose command for the tool0 pose that puts the tip there.

    ros2 run screw_perception part_goal
Then run the printed command, with --dry-run first.
"""
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener

from charuco_servo.charuco_pose import plan_goal
from screw_perception.geometry import pose_to_matrix, rot_to_quat

BASE_FRAME = 'base_link'
MAX_REACH = 1.2   # m from the base origin, as in move_to_charuco


def tf_matrix(buffer, parent, child):
    tf = buffer.lookup_transform(parent, child, rclpy.time.Time())
    t, q = tf.transform.translation, tf.transform.rotation
    return pose_to_matrix([t.x, t.y, t.z], [q.x, q.y, q.z, q.w])


def main(args=None):
    rclpy.init(args=args)
    node = Node('part_goal')
    buffer = Buffer()
    TransformListener(buffer, node)
    box = {}
    node.create_subscription(PoseStamped, '/screw_perception/hover_pose',
                             lambda msg: box.__setitem__('hover', msg), 1)
    print('Waiting for /screw_perception/hover_pose (is screw_detector running and seeing the part?)')
    end = time.time() + 20
    while time.time() < end and 'hover' not in box:
        rclpy.spin_once(node, timeout_sec=0.2)
    if 'hover' not in box:
        sys.exit('No hover_pose in 20 s. Check that screw_detector is running and finds the part.')
    hover = box['hover']
    p, q = hover.pose.position, hover.pose.orientation
    try:
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.1)
        T_base_hover_frame = tf_matrix(buffer, BASE_FRAME, hover.header.frame_id)
        T_tool0_tip = tf_matrix(buffer, 'tool0', 'screwdriver_frame')
        T_base_tool0 = tf_matrix(buffer, BASE_FRAME, 'tool0')    # where the tool is right now
    except Exception as error:   # TF lookup failures come in several exception types
        sys.exit(f'TF lookup failed: {error}')

    T_base_tip = T_base_hover_frame @ pose_to_matrix([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])

    # The part is round, so the twist about the bit axis is free. charuco_servo's plan_goal picks
    # the twist closest to how the tool is oriented now (so the wrist turns least) and converts the
    # tip goal into a tool0 goal. Without it the planner can be asked for a ~180 deg twist and
    # refuse (joint limit 120 deg). Same function move_to_charuco uses.
    planned = plan_goal(T_base_tip, T_tool0_tip, T_base_tool0)
    T_goal, T_base_tip = planned['goal'], planned['target_goal']
    twist = abs(np.degrees(planned['psi']))
    position, quat = T_goal[:3, 3], rot_to_quat(T_goal[:3, :3])

    np.set_printoptions(precision=4, suppress=True)
    print(f'bit tip goal in {BASE_FRAME}:   {T_base_tip[:3, 3]}   (z axis {T_base_tip[:3, 2]}, should point down)')
    print(f'tool0 offset to the tip:  {T_tool0_tip[:3, 3]}')
    print(f'tool0 now in {BASE_FRAME}:      {T_base_tool0[:3, 3]}   (twisted the goal by {twist:.0f} deg about the bit '
          f'to match the current wrist)')
    print(f'tool0 goal in {BASE_FRAME}:     {position}')
    if np.linalg.norm(position) > MAX_REACH:
        print(f'WARNING: {np.linalg.norm(position):.2f} m from the base, beyond the {MAX_REACH} m limit')
    if T_base_tip[2, 2] > -0.9:
        print('WARNING: the bit is not pointing down; check the detected face normal')
    pose = ' '.join(f'{v:.5f}' for v in (*position, *quat))
    print('\nFirst plan it without moving:')
    print(f'  ros2 run straight_line move_to_pose {pose} --dry-run')
    print('Then, with the arm area clear and your hand on the e-stop, the same without --dry-run.')
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
