"""
ChArUco board pose from one image. No ROS here, so it can be tested anywhere.

Board: Standard Bots 437-00020-A, 7 x 5 squares, DICT_6X6, marker IDs 0-16.
OpenCV ordering that matches it: CharucoBoard((5, 7), ...).

Frame returned ("charuco_board"):
  origin = center of the board's printed square grid
  z      = out of the board, toward the camera (like an ar_track_alvar tag)
  x, y   = in the board plane; x along the 5-square side, y along the 7-square side
           (y is flipped vs. OpenCV's own board frame, because z is flipped)

Works with OpenCV >= 4.7 (CharucoDetector API) and older 4.x (legacy aruco API).
"""
import numpy as np
import cv2

SQUARES = (5, 7)
DICT_ID = cv2.aruco.DICT_6X6_250

# OpenCV board frame: origin at a grid corner, z INTO the board.
# Ours: origin at grid center, z OUT of the board -> rotate 180 deg about x.
_R_FLIP = np.diag([1.0, -1.0, -1.0])


class CharucoPoseEstimator:
    def __init__(self, square_length, marker_length, squares=SQUARES,
                 dict_id=DICT_ID, min_corners=6):
        if not (square_length > 0 and 0 < marker_length < square_length):
            raise ValueError("Set square_length and marker_length (m) from a caliper "
                             "measurement; marker must be smaller than square.")
        self.min_corners = min_corners
        self.dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
        self.legacy = not hasattr(cv2.aruco, "CharucoDetector")
        if self.legacy:
            self.board = cv2.aruco.CharucoBoard_create(
                squares[0], squares[1], square_length, marker_length, self.dictionary)
            self.params = cv2.aruco.DetectorParameters_create()
            self.obj_corners = np.asarray(self.board.chessboardCorners, dtype=np.float64)
        else:
            self.board = cv2.aruco.CharucoBoard(squares, square_length, marker_length,
                                                self.dictionary)
            self.detector = cv2.aruco.CharucoDetector(self.board)
            self.obj_corners = np.asarray(self.board.getChessboardCorners(), dtype=np.float64)

        center = np.array([squares[0] * square_length / 2.0,
                           squares[1] * square_length / 2.0, 0.0])
        # T_cvboard_ours: pose of our board frame in OpenCV's board frame
        self.T_cv_ours = np.eye(4)
        self.T_cv_ours[:3, :3] = _R_FLIP
        self.T_cv_ours[:3, 3] = center

    def detect(self, gray):
        """Return (corners Nx2, ids N) of interpolated ChArUco corners, or (None, None)."""
        if self.legacy:
            mc, mid, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.params)
            if mid is None or len(mid) == 0:
                return None, None
            n, cc, ci = cv2.aruco.interpolateCornersCharuco(mc, mid, gray, self.board)
            if not n:
                return None, None
        else:
            cc, ci, _, _ = self.detector.detectBoard(gray)
            if ci is None:
                return None, None
        return cc.reshape(-1, 2).astype(np.float64), ci.ravel()

    def estimate(self, gray, K, D):
        """
        Board pose in the camera (optical) frame.
        Returns dict(T=4x4 T_cam_board, n=corners used, err=RMS reprojection px)
        or None if the board is not seen well enough.
        """
        corners, ids = self.detect(gray)
        if ids is None or len(ids) < self.min_corners:
            return None
        obj = self.obj_corners[ids]
        K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        D = np.asarray(D, dtype=np.float64).ravel()

        # IPPE is made for planar targets; refine with Levenberg-Marquardt.
        ok, rvec, tvec = cv2.solvePnP(obj, corners, K, D, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(obj, corners, K, D, rvec, tvec)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - corners) ** 2, axis=1))))

        T_cam_cv = np.eye(4)
        T_cam_cv[:3, :3] = cv2.Rodrigues(rvec)[0]
        T_cam_cv[:3, 3] = tvec.ravel()
        T = T_cam_cv @ self.T_cv_ours
        if T[2, 3] <= 0 or T[:3, 2] @ (-T[:3, 3]) <= 0:
            return None   # behind the camera or facing away: a bad solve
        return {"T": T, "n": int(len(ids)), "err": err, "corners": corners}


def rot_to_quat(Rm):
    """3x3 rotation -> (x, y, z, w). Same math as matrix_to_quat in your TF file."""
    M = np.asarray(Rm, dtype=np.float64)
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


def quat_to_rot(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def goal_camera_pose(height):
    """
    Where the camera optical frame should be, in the charuco_board frame:
    `height` m above the board center, looking straight down at it
    (optical z = -board z), image x along board x.
    Same matrix as the lab's G3 with 0.5 -> height.
    """
    G = np.eye(4)
    G[:3, :3] = np.diag([1.0, -1.0, -1.0])
    G[:3, 3] = [0.0, 0.0, height]
    return G


def image_to_gray(encoding, height, width, step, data):
    """sensor_msgs/Image fields -> grayscale uint8 array (no cv_bridge needed)."""
    channels = {"mono8": 1, "bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4}.get(encoding)
    if channels is None:
        raise ValueError(f"unsupported image encoding '{encoding}'")
    buf = np.frombuffer(bytes(data), dtype=np.uint8).reshape(height, step)
    img = buf[:, :width * channels].reshape(height, width, channels)
    if channels == 1:
        return img[:, :, 0].copy()
    code = {"bgr8": cv2.COLOR_BGR2GRAY, "rgb8": cv2.COLOR_RGB2GRAY,
            "bgra8": cv2.COLOR_BGRA2GRAY, "rgba8": cv2.COLOR_RGBA2GRAY}[encoding]
    return cv2.cvtColor(img, code)


# ---------- helpers for planning a move to the goal (no ROS) ----------

def make_T(translation, quat):
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(quat)
    T[:3, 3] = translation
    return T


def rotz(psi):
    T = np.eye(4)
    c, s = np.cos(psi), np.sin(psi)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def rot_angle(Ra, Rb):
    """Angle (rad) between two rotation matrices."""
    return float(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1.0, 1.0)))


def average_transforms(Ts):
    """Mean of several 4x4 poses. Returns (T_mean, max position spread m, max angle spread rad)."""
    Ts = np.asarray(Ts)
    p = Ts[:, :3, 3].mean(axis=0)
    qs = np.array([rot_to_quat(T[:3, :3]) for T in Ts])
    qs[qs @ qs[0] < 0] *= -1                       # q and -q are the same rotation
    q = qs.mean(axis=0)
    q /= np.linalg.norm(q)
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(q)
    T[:3, 3] = p
    pos_spread = float(np.max(np.linalg.norm(Ts[:, :3, 3] - p, axis=1)))
    ang_spread = float(max(rot_angle(T[:3, :3], Ti[:3, :3]) for Ti in Ts))
    return T, pos_spread, ang_spread


def closest_yaw(R_now_ee, R_target_goal, R_ee_target):
    """
    Spin angle psi about the target's z axis (the bit axis) that makes the end-effector
    goal orientation  R_target_goal @ Rz(psi) @ R_ee_target.T  closest to its current
    orientation R_now_ee. The bit axis is unchanged, so the task is the same; the wrist
    just does not spin further than it needs to.
    """
    M = R_ee_target.T @ R_now_ee.T @ R_target_goal
    return float(np.arctan2(M[0, 1] - M[1, 0], M[0, 0] + M[1, 1]))


def plan_goal(T_base_targetgoal, T_ee_target, T_base_ee_now, approach=0.0, keep_yaw=False):
    """
    From the averaged target-frame goal (z pointing into the board) to end-effector poses.
    Returns dict with 'goal' and 'pre' (approach pose `approach` m back along the bit
    axis) as 4x4 end-effector poses in the base frame, plus 'psi' (rad).
    """
    psi = 0.0 if keep_yaw else closest_yaw(T_base_ee_now[:3, :3], T_base_targetgoal[:3, :3],
                                           T_ee_target[:3, :3])
    T_tg = T_base_targetgoal @ rotz(psi)
    goal = T_tg @ np.linalg.inv(T_ee_target)
    pre = goal.copy()
    pre[:3, 3] -= approach * T_tg[:3, 2]           # back off along -z (away from the board)
    return {"goal": goal, "pre": pre, "psi": psi, "target_goal": T_tg}