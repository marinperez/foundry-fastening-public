"""Where to put the camera for the two-view seating check, from the detected screws (no ROS, NumPy only).

Tested geometry (11 Dec, cap2): both views look straight down with the SAME orientation, 363 mm apart along the camera's
image-x direction, ~217 mm above the screw square; the square's centre was 129-233 mm to one side in each view and the
check worked for two part positions 84 mm apart. This module places the views symmetrically about the screw centre,
which lies inside those tested offsets. It only computes positions; moving there is the caller's job.

    positions = view_positions(centre, R_cam)            # [view A, view B]  (camera positions, same frame as `centre`)
    tip_target = camera_to_tip(position, R_tip, offset)  # where the BIT TIP must go for the camera to be there
"""
import numpy as np

BASELINE = 0.363        # m between views A and B (tested)
HEIGHT = 0.217          # m of the camera above the screw tops (tested)
MAX_BASELINE_ERR = 0.08  # m: how far from the tested placement a view may sit and still count as "tested"


def view_positions(centre, R_cam, baseline=BASELINE, height=HEIGHT, up=(0.0, 0.0, 1.0), third=False):
    """Camera positions [A, B] (+ [C] if third) about the screw-square `centre`.

    R_cam: camera -> world rotation (looking straight down). The baseline runs along the camera's image-x axis (its
    horizontal part), so parallax is along the image rows. A is on the +image-x side (the ring appears on the left
    of A's picture), B on the other side, as in the tested set. `third`: a view on the perpendicular axis at the same
    distance: UNTESTED, off by default.
    """
    up = np.asarray(up, float)
    centre = np.asarray(centre, float)
    R_cam = np.asarray(R_cam, float)
    if R_cam[:, 2] @ -up < 0.9:           # optical axis within ~25 deg of straight down
        raise ValueError('the camera is not looking roughly straight down (the tested views all were)')
    right = R_cam[:, 0] - (R_cam[:, 0] @ up) * up
    right /= np.linalg.norm(right)
    lift = centre + height * up
    views = [lift + right * baseline / 2, lift - right * baseline / 2]
    if third:
        views.append(lift + np.cross(up, right) * baseline / 2)
    return views


def camera_to_tip(camera_position, R_tip, tip_to_camera):
    """Tip position that puts the camera at `camera_position`. tip_to_camera: camera position in the tip frame (m)."""
    return np.asarray(camera_position, float) - np.asarray(R_tip, float) @ np.asarray(tip_to_camera, float)
