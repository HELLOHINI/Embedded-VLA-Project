"""Map wrist-camera pixels to the original A4 calibration sheet."""

import cv2
import numpy as np


# ID order from the practice sheet. X offsets are from its near edge.
MARKER_OFFSETS = np.array([[.027, .0865], [.183, .0865],
                           [.183, -.0865], [.027, -.0865]])


def calibrate_sheet(rgb, paper_position, paper_size):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary)
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    found = {} if ids is None else {int(i): corner[0] for i, corner in zip(ids.flat, corners)}
    if not all(i in found for i in range(len(MARKER_OFFSETS))):
        raise ValueError(f"LOOK calibration requires ArUco IDs 0–3. Found {sorted(found)}.")

    def center(quad):
        homogeneous = np.column_stack((quad, np.ones(4)))
        point = np.cross(np.cross(homogeneous[0], homogeneous[2]),
                         np.cross(homogeneous[1], homogeneous[3]))
        # OpenCV centers use integer pixel coordinates, whereas the depth
        # camera projection measures from the top-left pixel edge.
        return point[:2] / point[2] + .5

    pixels = np.array([center(found[i]) for i in range(len(MARKER_OFFSETS))])
    near_edge = paper_position[0] - paper_size[0]
    world = MARKER_OFFSETS + [near_edge, paper_position[1]]
    homography = cv2.getPerspectiveTransform(pixels.astype(np.float32), world.astype(np.float32))
    for marker_id, (pixel, xy) in enumerate(zip(pixels, world)):
        print(f"[A4] id {marker_id}: pixel {pixel.round(1)} -> base {1000 * xy} mm", flush=True)
    return homography
