import numpy as np

MAX_GAP = 5
MIN_CONF = 0.3
WINDOW_SECONDS = 3.0
WINDOW_FRAMES = 30
MARGIN = MAX_GAP + 1


def interpolate_keypoints(keypoints, max_gap=MAX_GAP, min_conf=MIN_CONF):
    keypoints = keypoints.copy()

    for joint in range(keypoints.shape[1]):
        valid = (
            np.isfinite(keypoints[:, joint, 0]) &
            np.isfinite(keypoints[:, joint, 1]) &
            (keypoints[:, joint, 2] > min_conf)
        )
        indices = np.where(valid)[0]

        for left, right in zip(indices[:-1], indices[1:]):
            gap = right - left - 1
            if gap == 0 or (max_gap is not None and gap > max_gap):
                continue

            alpha = (np.arange(left + 1, right) - left) / (right - left)
            for coordinate in (0, 1):
                a = keypoints[left, joint, coordinate]
                b = keypoints[right, joint, coordinate]
                keypoints[left + 1:right, joint, coordinate] = a + alpha * (b - a)

            keypoints[left + 1:right, joint, 2] = 0.0

    return keypoints


def resample_keypoints(keypoints, times, target_frames=WINDOW_FRAMES):
    n_frames, n_joints, n_features = keypoints.shape
    new_times = np.linspace(times[0], times[-1], target_frames)
    eps = 1e-6 * max(times[-1] - times[0], 1e-9)

    result = np.empty((target_frames, n_joints, n_features), dtype=np.float32)

    nearest = np.abs(times[None, :] - new_times[:, None]).argmin(axis=1)

    for joint in range(n_joints):
        for coordinate in range(2):
            values = keypoints[:, joint, coordinate]
            valid = np.isfinite(values)

            if valid.sum() < 2:
                result[:, joint, coordinate] = np.nan
                continue

            t_valid = times[valid]
            interpolated = np.interp(new_times, t_valid, values[valid])
            outside = (new_times < t_valid[0] - eps) | (new_times > t_valid[-1] + eps)
            interpolated[outside] = np.nan
            result[:, joint, coordinate] = interpolated

        result[:, joint, 2] = keypoints[nearest, joint, 2]

    return result


def normalize_keypoints(X, min_conf=MIN_CONF):
    X = X.copy()
    coords = X[:, :, :2]
    confidence = X[:, :, 2]

    valid = np.isfinite(coords).all(axis=2) & (confidence > min_conf)
    candidates = np.where(valid.sum(axis=1) >= 5)[0]

    if len(candidates) == 0:
        X[:, :, :2] = 0.0
        return np.nan_to_num(X, nan=0.0)

    reference = candidates[-1]
    points = coords[reference, valid[reference]]

    center = points.mean(axis=0)
    extent = points.max(axis=0) - points.min(axis=0)
    scale = max(float(extent.max()), 1.0)

    X[:, :, :2] = (coords - center) / scale
    return np.nan_to_num(X, nan=0.0)

def window_from_interpolated(keypoints, times, window_seconds=WINDOW_SECONDS):
    inside = times > times[-1] - window_seconds + 1e-3
    X = resample_keypoints(keypoints[inside], times[inside])
    return normalize_keypoints(X)

def make_window(keypoints, times, window_seconds=WINDOW_SECONDS):
    return window_from_interpolated(interpolate_keypoints(keypoints), times, window_seconds)
