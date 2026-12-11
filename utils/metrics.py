"""
metrics.py - the geometry of DrowseGuard.

Pure functions that turn facial landmark coordinates into numbers:
    * eye_aspect_ratio   (EAR)  - how open is the eye?
    * mouth_aspect_ratio (MAR)  - how wide open is the mouth (yawn)?
    * head_pose                 - pitch / yaw / roll of the head in degrees
plus two small image helpers for low-light handling.
"""
import math

import cv2
import numpy as np

# --- MediaPipe Face Mesh landmark indices ----------------------------------
# Order matters: p1..p6 = outer corner, 2 upper-lid points, inner corner,
# 2 lower-lid points (the 6-point eye model from Soukupova & Cech, 2016).
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
# Inner lip: left corner, 3 upper points, right corner, 3 lower points.
MOUTH = [78, 81, 13, 311, 308, 402, 14, 178]
# Head pose uses MediaPipe's own 3D landmarks: outer eye corners (image-left,
# image-right), top of the forehead and the chin.
POSE_POINTS = [33, 263, 10, 152]

# Every index we ever read - extracted once per frame instead of all 468.
NEEDED_LANDMARKS = sorted(set(LEFT_EYE + RIGHT_EYE + MOUTH + POSE_POINTS))


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def eye_aspect_ratio(p):
    """EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|).  p = six (x, y) points."""
    horizontal = _dist(p[0], p[3])
    if horizontal < 1e-6:
        return 0.0
    return (_dist(p[1], p[5]) + _dist(p[2], p[4])) / (2.0 * horizontal)


def mouth_aspect_ratio(m):
    """MAR = sum of 3 vertical lip gaps / (3 * mouth width).  m follows MOUTH."""
    horizontal = _dist(m[0], m[4])
    if horizontal < 1e-6:
        return 0.0
    vertical = _dist(m[1], m[7]) + _dist(m[2], m[6]) + _dist(m[3], m[5])
    return vertical / (3.0 * horizontal)


def head_pose(eye_left, eye_right, forehead, chin):
    """
    Head orientation from four 3D landmarks (x, y, z in the same pixel-like units).

    We build the face's own coordinate frame:
        x-axis = eye corner -> eye corner      (left-right across the face)
        y-axis = forehead -> chin, made perpendicular to x
        z-axis = x cross y                      (points into the head)
    The face "looks" along -z. Angles come from where that direction points.
    This uses the depth MediaPipe already predicts for every landmark, which
    proved far steadier on real faces than solvePnP with a generic 3D model.

    Returns (pitch, yaw, roll) in degrees, or None for degenerate input.
        pitch > 0  head tilted DOWN      yaw > 0  face turned to image-right
        roll  > 0  head tilted to image-right
    Camera-style axes: x right, y down, z away from the camera.
    """
    x = np.subtract(eye_right, eye_left).astype(np.float64)
    y = np.subtract(chin, forehead).astype(np.float64)
    nx = np.linalg.norm(x)
    if nx < 1e-6:
        return None
    x /= nx
    y = y - np.dot(y, x) * x          # remove the part of y that lies along x
    ny = np.linalg.norm(y)
    if ny < 1e-6:
        return None
    y /= ny
    forward = -np.cross(x, y)
    pitch = math.degrees(math.atan2(forward[1], -forward[2]))
    yaw = math.degrees(math.atan2(forward[0], -forward[2]))
    roll = math.degrees(math.atan2(x[1], x[0]))
    return float(pitch), float(yaw), float(roll)


def mean_brightness(frame):
    """Cheap average brightness (0-255): samples every 8th pixel."""
    return float(frame[::8, ::8].mean())


def enhance_low_light(frame, clahe):
    """CLAHE on the lightness channel: boosts contrast without blowing colours."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_chan = clahe.apply(l_chan)
    return cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
