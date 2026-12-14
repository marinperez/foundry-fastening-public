"""Common bring-up for anything that uses the ChArUco board (move_to_charuco, tcp_tap_test).

Starts:
  - cameras            ZED driver(s) from ~/robot_starter/cameras.launch.py   (cameras:=false to skip)
  - MoveIt             move_group + robot_state_publisher (from ro1_moveit_config)
  - pose_to_tf         world -> tool0_ctrl
  - static_tf_transform  tool0_ctrl -> camera_1_camera_link, screwdriver_frame
  - foxglove_bridge
  - charuco_detector   camera -> charuco_board

NOT started (run it yourself when you need it):
  ros2 run charuco_servo charuco_goal_publisher --ros-args -p height:=0.05
  Only move_to_charuco needs it (it publishes center_pose_target / center_pose).
  tcp_tap_test does not, so it stays out of this shared launch file.

Then, once this is up:
  ros2 run charuco_servo move_to_charuco --dry-run
  ros2 run charuco_servo tcp_tap_test --corners C5 --wrist-deg 0 90 180 --spot A --dry-run
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node

# Robot id. Set it for your own arm:  export SB_BOT_ID=bot_xxxxxxxxxxxxxxxx
# (it is the prefix of the controller topics, /<bot id>/ro1/hardware/...)
BOT_ID = os.environ.get('SB_BOT_ID', 'bot_set_SB_BOT_ID')
CAMERAS_LAUNCH = os.path.expanduser('~/robot_starter/cameras.launch.py')


def generate_launch_description():
    moveit_launch = PathJoinSubstitution([
        get_package_share_directory('ro1_moveit_config'),
        'launch',
        'move_group.launch.py',
    ])

    return LaunchDescription([
        # ---- arguments -------------------------------------------------------------------
        DeclareLaunchArgument(
            'cameras',
            default_value='true',
            description='Also start the ZED cameras (false if already running).',
        ),
        DeclareLaunchArgument(
            'joint_states_topic',
            default_value=f'/{BOT_ID}/ro1/hardware/joint_state',
            description='Arm JointState topic relayed onto /joint_states for MoveIt.',
        ),
        DeclareLaunchArgument('square_length', default_value='0.03556'),
        DeclareLaunchArgument('marker_length', default_value='0.021336'),
        DeclareLaunchArgument('foxglove_port', default_value='8765'),

        # ---- cameras ---------------------------------------------------------------------
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(CAMERAS_LAUNCH),
            condition=IfCondition(LaunchConfiguration('cameras')),
        ),

        # ---- MoveIt: move_group + robot_state_publisher + joint_state_relay --------------
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(moveit_launch),
            launch_arguments={
                'joint_states_topic': LaunchConfiguration('joint_states_topic'),
            }.items(),
        ),

        # ---- TF --------------------------------------------------------------------------
        Node(
            package='tf_listener',
            executable='pose_to_tf',
            name='pose_to_tf',
            output='screen',
        ),
        Node(
            package='tf_listener',
            executable='static_tf_transform',
            name='static_tf_transform',
            output='screen',
        ),

        # ---- visualization ---------------------------------------------------------------
        Node(
            package='foxglove_bridge',
            executable='foxglove_bridge',
            output='screen',
            parameters=[{'port': LaunchConfiguration('foxglove_port')}],
        ),

        # ---- board detection -------------------------------------------------------------
        Node(
            package='charuco_servo',
            executable='charuco_detector',
            output='screen',
            parameters=[{
                'square_length': LaunchConfiguration('square_length'),
                'marker_length': LaunchConfiguration('marker_length'),
            }],
        ),
    ])
