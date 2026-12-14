#!/usr/bin/env python3
"""Publish the robot controller's own hand pose into TF as a frame called tool0_ctrl.

Why: the calibration was made with the controller's pose numbers. The URDF (robot_state_publisher) computes
tool0 about 3-5 mm differently. Hanging the camera on tool0_ctrl keeps everything on the controller's numbers.

This only READS the pose topic and PUBLISHES a TF frame. It never sends anything to the arm.
It does not touch robot_state_publisher (which keeps publishing tool0 etc.), because the frame name is different.

    source ~/robot_starter/setup.bash
    python3 pose_to_tf.py            # leave it running

Check:  ros2 run tf2_ros tf2_echo world tool0_ctrl
"""
import os
import argparse

# Robot id. Set it for your own arm:  export SB_BOT_ID=bot_xxxxxxxxxxxxxxxx
# (it is the prefix of the controller topics, /<bot id>/ro1/hardware/...)
BOT_ID = os.environ.get("SB_BOT_ID", "bot_set_SB_BOT_ID")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default=f"/{BOT_ID}/ro1/hardware/pose")
    ap.add_argument("--child", default="tool0_ctrl", help="name of the TF frame to publish")
    import rclpy
    # Launch files append "--ros-args ..."; strip those before argparse sees them.
    args = ap.parse_args(rclpy.utilities.remove_ros_args()[1:])


    from geometry_msgs.msg import PoseStamped, TransformStamped
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from tf2_ros import TransformBroadcaster

    class PoseToTf(Node):
        def __init__(self):
            super().__init__("pose_to_tf")
            self.br = TransformBroadcaster(self)
            self.count = 0
            self.create_subscription(PoseStamped, args.topic, self.on_pose, qos_profile_sensor_data)
            self.get_logger().info(f"Publishing TF <pose frame> -> {args.child} from {args.topic}")
            self.create_timer(5.0, self.report)

        def on_pose(self, msg):
            t = TransformStamped()
            t.header.stamp = msg.header.stamp
            t.header.frame_id = msg.header.frame_id or "world"
            t.child_frame_id = args.child
            t.transform.translation.x = msg.pose.position.x
            t.transform.translation.y = msg.pose.position.y
            t.transform.translation.z = msg.pose.position.z
            t.transform.rotation = msg.pose.orientation
            self.br.sendTransform(t)
            self.count += 1

        def report(self):
            if self.count == 0:
                self.get_logger().warn("no pose messages received yet; is the host terminal running?")
            else:
                self.get_logger().info(f"published {self.count} transforms so far")

    rclpy.init()
    node = PoseToTf()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
