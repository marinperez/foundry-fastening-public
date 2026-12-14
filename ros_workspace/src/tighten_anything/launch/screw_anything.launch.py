"""Everything screw_anything needs: the same nodes as screw_cell (it includes screw_cell.launch.py).

  ros2 launch tighten_anything screw_anything.launch.py                 # ZED + MoveIt + TF + tracker + Foxglove
  ros2 launch tighten_anything screw_anything.launch.py cameras:=false  # the ZED is already running

Starts: ZED (cameras:=false to skip), move_group + robot_state_publisher, pose_to_tf, static_tf_transform,
screw_tracker (tracker:=false to skip), foxglove_bridge (foxglove:=false to skip). The ring-only live view nodes
(viz) are never started here. Do NOT run it next to screw_cell.launch.py or charuco_servo.launch.py (duplicates).

Then, with the arm at home:  export SB_ROBOT_TOKEN=...
  ros2 run tighten_anything screw_anything --dry-run      # then --look-only, --no-tool --screws 1, --screws 1, all
Foxglove: image /screw_anything/debug/compressed, 3D /screw_anything/markers (frame base_link).
"""
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution

ARGS = (('cameras', 'true', 'Also start the ZED camera (false if it is already running).'),
        ('tracker', 'true', 'Start screw_tracker (the live alignment needs it).'),
        ('foxglove', 'true', 'Start foxglove_bridge.'),
        ('foxglove_port', '8765', 'Foxglove bridge port.'))


def generate_launch_description():
    cell_launch = PathJoinSubstitution([get_package_share_directory('screw_tightening'), 'launch',
                                        'screw_cell.launch.py'])
    passed = {name: LaunchConfiguration(name) for name, _, _ in ARGS}
    passed['viz'] = 'false'
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=default, description=text) for name, default, text in ARGS]
        + [IncludeLaunchDescription(PythonLaunchDescriptionSource(cell_launch), launch_arguments=passed.items())])
