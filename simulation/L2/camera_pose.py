"""Fit grounded object shapes to the depth points inside YOLO detections."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from scene_objects import resting_tilts


def fit_pose(name, observation, template, paper_top):
    """Return body origin, wxyz quaternion and surface fit error, in metres."""
    cloud = observation.points
    # Downsample for a bounded fit cost, while keeping the measured robust Z statistic.
    cloud = cloud[::max(1, len(cloud) // 300)]
    xy = cloud[:, :2] - np.mean(cloud[:, :2], axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(xy.T @ xy)
    direction = eigenvectors[:, -1]
    yaw = np.degrees(np.arctan2(direction[1], direction[0]))
    candidates = list(np.arange(0., 360., 30.))
    if eigenvalues[-1] > 1.08 * eigenvalues[0]:
        candidates.extend(yaw + np.arange(0., 360., 90.))
    if name == "wood_cube":
        candidates = list(np.arange(0., 90., 7.5))
    elif name == "pingpong":
        candidates = [0.]  # A sphere's rotation is unobservable and irrelevant to grasping.

    tree = cKDTree(template)
    best = None
    limit = .018
    for rest in resting_tilts(name):
        for angle in candidates:
            rotation = Rotation.from_euler("z", angle, degrees=True) * rest
            matrix = rotation.as_matrix()
            shape = template @ matrix.T
            low, high = shape.min(axis=0), shape.max(axis=0)
            expected_height = high[2] - low[2]
            over = observation.center[2] - paper_top - expected_height
            if over > .013:
                continue
            center = observation.center[:2] - (low[:2] + high[:2]) * .5
            position = np.r_[center, paper_top - low[2]]
            # Two-sided support constraint is deliberate: the object is resting on the mat.
            # Fit translation in XY using only the camera samples and the known shape.
            for _ in range(5):
                distances, nearest = tree.query((cloud - position) @ matrix)
                residual = (cloud - position - shape[nearest])[:, :2]
                step = np.median(residual[distances <= np.percentile(distances, 80)], axis=0)
                position[:2] = np.clip(position[:2] + step, center - limit, center + limit)
            distances, _ = tree.query((cloud - position) @ matrix)
            error = float(np.percentile(distances, 75))
            # Visible height is a soft prior because the top can be occluded at oblique angles.
            score = error + .16 * abs(over)
            if best is None or score < best[0]:
                best = (score, position, np.roll(rotation.as_quat(), 1), error)
    if best is None or best[3] > .012:
        raise ValueError(f"{name}: 깊이 영상에서 물체 자세를 안정적으로 추정하지 못했습니다.")
    _, position, quaternion, error = best
    if name == "paper_cup":
        rest = Rotation.from_quat(np.roll(quaternion, -1))
        axis = rest.as_matrix()[:, 2]
        facing = axis[:2] @ position[:2] / max(np.linalg.norm(position[:2]), 1e-9)
        if abs(axis[2]) < .5 and -.95 < facing <= -.55:
            center = position[:2].copy()
            # Refine the mouth's heading locally when it is seen from an oblique angle.
            for delta in (0, -5, 5, -10, 10, -15, 15):
                rotation = Rotation.from_euler("z", delta, degrees=True) * rest
                matrix = rotation.as_matrix()
                shape = template @ matrix.T
                corrected = np.r_[center, paper_top - shape[:, 2].min()]
                for _ in range(8):
                    distances, nearest = tree.query((cloud - corrected) @ matrix)
                    mask = distances <= np.percentile(distances, 80)
                    step = np.median((cloud - corrected - shape[nearest])[mask, :2], axis=0)
                    corrected[:2] = np.clip(corrected[:2] + step, center - .012, center + .012)
                distances, _ = tree.query((cloud - corrected) @ matrix)
                corrected_error = float(np.percentile(distances, 75))
                if corrected_error < error:
                    position, quaternion, error = corrected, np.roll(rotation.as_quat(), 1), corrected_error
    if name == "vita500" and abs(quaternion[1]) < .01 and abs(quaternion[2]) < .01:
        # An unobstructed cap top centers the cylinder better than its partly
        # visible side wall. Ignore a small cap fragment or a clipped detection.
        cap_height = paper_top + np.ptp(template[:, 2])
        cap = observation.points[np.abs(observation.points[:, 2] - cap_height) < .0015, :2]
        if len(cap) >= 20:
            low, high = np.percentile(cap, (2, 98), axis=0)
            cap_center = (low + high) / 2
            if np.all((high - low >= .018) & (high - low <= .027)) and (
                    np.linalg.norm(cap_center - position[:2]) <= .009):
                corrected = np.r_[cap_center, position[2]]
                rotation = Rotation.from_quat(np.roll(quaternion, -1)).as_matrix()
                distances, _ = tree.query((cloud - corrected) @ rotation)
                corrected_error = float(np.percentile(distances, 75))
                if corrected_error <= .012:
                    position, error = corrected, corrected_error
    return position, quaternion, error
