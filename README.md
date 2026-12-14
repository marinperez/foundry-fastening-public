# Foundry Fastening

Vision-guided screw driving on a Standard Bots RO1 arm, using classical methods
only: depth sensing, plane segmentation, calibrated kinematics, motion planning
and image-based visual servoing. There is no learned policy anywhere in it.

The cell finds a part at an unknown pose on the table, locates its screws,
aligns the bit over each head and drives the screw until the controller reports
its tightening result.

MECHENG 206A, UC Berkeley, Fall 2026. Team 31: Zora Ehizele Anetor-Ebhabha,
Saar DeSchepper, Clara Lee, Michelle Lee, Marin Perez.

Project website: https://marinperez.github.io/foundry-fastening-site/

## What is here

| Package | What it does |
|---|---|
| `tf_listener` | Publishes `world -> tool0_ctrl` from the controller pose, and the static camera and bit transforms measured by calibration. |
| `charuco_servo` | ChArUco detection, hand-eye and tool-tip calibration checks, and the motion layer: IK, straight-line plans, a forward-kinematics path check, and 200 Hz streaming. |
| `screw_perception` | Finds the part in the depth image (RANSAC table and top-face planes), locates screw heads in color, orders them, and checks after a run whether each screw is seated. |
| `screw_align` | Live tracker: sub-pixel ellipse fit on the head, a constant-velocity Kalman filter on its in-plane position, and the sideways servo that closes the loop on the bit tip. |
| `screw_tightening` | `screw_cell`, the whole task as one command, for the four-screw ring. |
| `tighten_anything` | `screw_anything`: the same task for a flat part of any shape with any number of screws. |

## What is not here

This is the team's own code only. It does not include:

- the Standard Bots robot description (`standard_bots_description`) or the
  MoveIt config generated from it, which are the vendor's and proprietary
- the course starter kit (`robot_starter`, `straight_line`)
- course materials

So this repository does not build or run on its own. `charuco_servo` and
`screw_tightening` launch `move_group` from `ro1_moveit_config`, and
`move_to_charuco` imports `straight_line.move_to_pose` for the external-control
streaming loop. Read it as the implementation of the method, not as a drop-in
workspace.

The parts that do run standalone are the libraries and their tests, which need
only NumPy and OpenCV:

```
python3 ros_workspace/src/charuco_servo/test/test_charuco_pose.py
cd ros_workspace/src/screw_perception && PYTHONPATH=$PWD python3 test/test_geometry.py
```

## Configuration

Nothing in this repository contains credentials or addresses. Set these for
your own cell:

| Variable | What it is |
|---|---|
| `SB_BOT_ID` | Robot id, the prefix of the controller topics (`/<bot id>/ro1/hardware/...`). |
| `SB_ROBOT_TOKEN` | Robot API token. Export it per terminal; never put it in a file. |
| `SB_TIGHTENING_HOST` | Address of the Atlas Copco Power Focus controller (Open Protocol, port 4545). |

## Hardware it was written against

Standard Bots RO1 arm, ZED X Mini on the flange, Atlas Copco screwdriver with a
Power Focus controller over Open Protocol, NVIDIA Jetson running ROS 2 and
MoveIt 2. Parts: an aluminum ring with four M4 x 12 screws, and flat 3D-printed
tops of other shapes.

## Results

On the ring, three complete 4 of 4 runs. On other shapes, `screw_anything`
drove 15 of 18 screws across six runs. Open-loop calibration put the bit 3.0 to
3.6 mm from the head; closing the loop on the camera image brought that to 0.08
to 0.14 mm. The write-up, with the failures and what caused them, is on the
project website.
