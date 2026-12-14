"""Depth back-projection, rigid transforms and RANSAC plane fitting (NumPy only, no ROS, no SciPy)."""
import numpy as np


def depth_to_points(depth, K, stride=4, min_depth=0.1, max_depth=1.5):
    """Back-project a depth image (meters) into camera-frame points.

    X = (u - cx) z / fx,  Y = (v - cy) z / fy,  Z = z   (optical frame: x right, y down, z forward)
    K is the 3x3 intrinsic matrix (row-major, as in CameraInfo.k).
    Returns (points Nx3 float64, rows N, cols N); rows/cols are the source pixels, so a color
    image of the same size can be sampled at the same places later.
    """
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    h, w = depth.shape
    rows, cols = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride]
    ok = np.isfinite(z) & (z > min_depth) & (z < max_depth)
    z = z[ok].astype(np.float64)
    rows = rows[ok]
    cols = cols[ok]
    x = (cols - cx) * z / fx
    y = (rows - cy) * z / fy
    return np.column_stack((x, y, z)), rows, cols


def quat_to_rot(x, y, z, w):
    """Quaternion (x, y, z, w) to a 3x3 rotation matrix."""
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def transform_points(points, R, t):
    """p' = R p + t for every row of points."""
    return points @ np.asarray(R).T + np.asarray(t)


def fit_plane(points):
    """Least-squares plane through points. Returns (normal, d) with normal . p + d = 0.

    The normal's sign is arbitrary: orient it with orient_normal.
    """
    centroid = points.mean(axis=0)
    # The singular vector with the smallest singular value is the plane normal.
    _, _, vt = np.linalg.svd(points - centroid, full_matrices=False)
    normal = vt[-1]
    return normal, -float(normal @ centroid)


def orient_normal(normal, d, toward):
    """Flip (normal, d) if needed so that normal . toward > 0."""
    if float(np.dot(normal, toward)) < 0:
        return -normal, -d
    return normal, d


def ransac_plane(points, iterations=300, tolerance=0.003, rng=None, max_sample=20000,
                 ref_normal=None, max_angle_deg=None, min_inliers=50):
    """Find the plane with the most points within `tolerance` meters.

    points          Nx3 array.
    ref_normal,
    max_angle_deg   only accept planes whose normal is within this angle of ref_normal
                    (either sign). E.g. the table: ref_normal = world +z.
    max_sample      candidates are scored on a random subset this big (speed); the winner is
                    then refit and re-scored on ALL points.
    Returns (normal, d, inlier_mask) or None if nothing with min_inliers was found.
    If ref_normal is given the normal is oriented toward it.
    """
    rng = np.random.default_rng() if rng is None else rng
    n_total = len(points)
    if n_total < max(3, min_inliers):
        return None
    if n_total > max_sample:
        sample = points[rng.choice(n_total, max_sample, replace=False)]
    else:
        sample = points
    if ref_normal is not None:
        ref_normal = np.asarray(ref_normal, dtype=np.float64)
        ref_normal = ref_normal / np.linalg.norm(ref_normal)
    cos_limit = None if max_angle_deg is None else np.cos(np.radians(max_angle_deg))

    best_count, best = 0, None
    picks = rng.integers(0, len(sample), size=(iterations, 3))
    for a, b, c in picks:
        p0, p1, p2 = sample[a], sample[b], sample[c]
        normal = np.cross(p1 - p0, p2 - p0)
        length = np.linalg.norm(normal)
        if length < 1e-12:  # the three points are (nearly) collinear
            continue
        normal /= length
        if cos_limit is not None and abs(float(normal @ ref_normal)) < cos_limit:
            continue
        d = -float(normal @ p0)
        count = int(np.count_nonzero(np.abs(sample @ normal + d) < tolerance))
        if count > best_count:
            best_count, best = count, (normal, d)
    if best is None:
        return None

    # Refit on the inliers of the winning plane (all points), twice, so the plane settles.
    normal, d = best
    for _ in range(2):
        mask = np.abs(points @ normal + d) < tolerance
        if np.count_nonzero(mask) < 3:
            return None
        normal, d = fit_plane(points[mask])
    mask = np.abs(points @ normal + d) < tolerance
    if np.count_nonzero(mask) < min_inliers:
        return None
    if ref_normal is not None:
        if cos_limit is not None and abs(float(normal @ ref_normal)) < cos_limit:
            return None
        normal, d = orient_normal(normal, d, ref_normal)
    return normal, d, mask


def rot_to_quat(R):
    """3x3 rotation matrix to a unit quaternion (x, y, z, w)."""
    R = np.asarray(R, dtype=np.float64)
    trace = np.trace(R)
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w, x = 0.25 * s, (R[2, 1] - R[1, 2]) / s
        y, z = (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w, x = (R[2, 1] - R[1, 2]) / s, 0.25 * s
        y, z = (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w, x = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s
        y, z = 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w, x = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s
        y, z = (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def frame_from_normal(normal, x_hint=(1.0, 0.0, 0.0)):
    """Rotation matrix whose z axis is `normal` and whose x axis is as close to x_hint as possible."""
    z = np.asarray(normal, dtype=np.float64)
    z = z / np.linalg.norm(z)
    x = np.asarray(x_hint, dtype=np.float64)
    x = x - float(x @ z) * z
    if np.linalg.norm(x) < 1e-6:  # hint parallel to the normal: pick another
        x = np.array([0.0, 1.0, 0.0]) - z[1] * z
    x = x / np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


def pose_to_matrix(position, quat_xyzw):
    """Position (3,) and quaternion (x, y, z, w) to a 4x4 transform."""
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(*quat_xyzw)
    T[:3, 3] = position
    return T


def tool0_goal_for_tip(T_base_tip, T_tool0_tip):
    """The tool0 pose (in the same frame as T_base_tip) that puts the bit tip at T_base_tip.

    T_tool0_tip is the tip frame seen from tool0 (the rigid offset). From
        T_base_tip = T_base_tool0 @ T_tool0_tip
    so  T_base_tool0 = T_base_tip @ inv(T_tool0_tip).
    """
    return np.asarray(T_base_tip) @ np.linalg.inv(np.asarray(T_tool0_tip))
