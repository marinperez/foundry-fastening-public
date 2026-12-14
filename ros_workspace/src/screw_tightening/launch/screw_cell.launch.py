"""Everything the screwing demo needs, in one launch file (no ChArUco detector).

  ros2 launch screw_tightening screw_cell.launch.py                 # ZED + MoveIt + TF + tracker + Foxglove
  ros2 launch screw_tightening screw_cell.launch.py cameras:=false  # the ZED is already running
  ros2 launch screw_tightening screw_cell.launch.py viz:=true       # also the live Foxglove screw view

Starts
  - cameras              ZED driver from ~/robot_starter/cameras.launch.py      (cameras:=false to skip)
  - MoveIt               move_group + robot_state_publisher + joint_state_relay (ro1_moveit_config)
  - pose_to_tf           world -> tool0_ctrl
  - static_tf_transform  tool0_ctrl -> camera_1_camera_link, screwdriver_frame
  - screw_tracker        watches one screw live while the bit goes down         (tracker:=false to skip)
                         Do not also start it by hand: screw_cell would hear two trackers.
  - foxglove_bridge      ws://<jetson>:8765                                     (foxglove:=false to skip)
  - viz:=true only       screw_detector (ring pose), ring_guided_live (2D screws), screw_order_live (labels,
                         drive order, markers). screw_cell does NOT need them; they only draw.

NOT started: the robot drivers (course setup, start them first). Then, with the arm at home:
  export SB_ROBOT_TOKEN=...
  ros2 run screw_tightening screw_cell --dry-run          # then --no-tool --screws 1, --screws 1, all
Do not run this next to charuco_servo.launch.py: both start move_group, pose_to_tf, ... (duplicates).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, TimerAction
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
        get_package_share_directory('ro1_moveit_config'), 'launch', 'move_group.launch.py'])
    viz = IfCondition(LaunchConfiguration('viz'))

    return LaunchDescription([
        DeclareLaunchArgument('cameras', default_value='true',
                              description='Also start the ZED camera (false if it is already running).'),
        DeclareLaunchArgument('tracker', default_value='true',
                              description='Start screw_tracker (false for align_test, which needs it in board mode).'),
        DeclareLaunchArgument('foxglove', default_value='true', description='Start foxglove_bridge.'),
        DeclareLaunchArgument('foxglove_port', default_value='8765'),
        DeclareLaunchArgument('viz', default_value='false',
                              description='Also start the live screw view nodes (not needed by screw_cell).'),
        DeclareLaunchArgument('joint_states_topic', default_value=f'/{BOT_ID}/ro1/hardware/joint_state',
                              description='Arm JointState topic relayed onto /joint_states for MoveIt.'),

        IncludeLaunchDescription(PythonLaunchDescriptionSource(CAMERAS_LAUNCH),
                                 condition=IfCondition(LaunchConfiguration('cameras'))),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(moveit_launch),
            launch_arguments={'joint_states_topic': LaunchConfiguration('joint_states_topic')}.items()),

        Node(package='tf_listener', executable='pose_to_tf', name='pose_to_tf', output='screen'),
        Node(package='tf_listener', executable='static_tf_transform', name='static_tf_transform',
             output='screen'),
        # No name=... here: this program contains two nodes, and the name would be given to both.
        Node(package='screw_align', executable='screw_tracker', output='screen',
             condition=IfCondition(LaunchConfiguration('tracker'))),
        Node(package='foxglove_bridge', executable='foxglove_bridge', output='screen',
             parameters=[{'port': LaunchConfiguration('foxglove_port')}],
             condition=IfCondition(LaunchConfiguration('foxglove'))),

        # ---- live screw view (optional) ----------------------------------------------------
        Node(package='screw_perception', executable='screw_detector', name='screw_detector', output='screen',
             parameters=[{'min_top_height': 0.07, 'max_top_height': 0.13, 'hover_height': 0.10}],
             condition=viz),
        Node(package='screw_perception', executable='ring_guided_live', output='screen', condition=viz),
        Node(package='screw_perception', executable='screw_order_live', output='screen', condition=viz),
    ])
