"""Unit tests for the geometry helpers (EAR, MAR, head pose)."""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import metrics as M   # noqa: E402


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class EarTests(unittest.TestCase):
    # outer corner, 2 upper lid, inner corner, 2 lower lid
    def eye(self, gap):
        return [(0, 0), (10, -gap), (20, -gap), (30, 0), (20, gap), (10, gap)]

    def test_open_eye_higher_than_closed(self):
        self.assertGreater(M.eye_aspect_ratio(self.eye(5)), M.eye_aspect_ratio(self.eye(1)))

    def test_known_value(self):
        # vertical gaps = 2*gap each, width = 30  ->  EAR = (10+10)/(2*30)
        self.assertAlmostEqual(M.eye_aspect_ratio(self.eye(5)), 20 / 60, places=6)

    def test_scale_invariant(self):
        big = [(x * 4, y * 4) for x, y in self.eye(5)]
        self.assertAlmostEqual(M.eye_aspect_ratio(big), M.eye_aspect_ratio(self.eye(5)))

    def test_degenerate_eye_returns_zero(self):
        self.assertEqual(M.eye_aspect_ratio([(1, 1)] * 6), 0.0)


class MarTests(unittest.TestCase):
    def mouth(self, gap):
        return [(0, 0), (10, -gap), (20, -gap), (30, -gap), (40, 0),
                (30, gap), (20, gap), (10, gap)]

    def test_yawn_is_larger_than_closed_mouth(self):
        self.assertGreater(M.mouth_aspect_ratio(self.mouth(15)), 0.6)
        self.assertLess(M.mouth_aspect_ratio(self.mouth(1)), 0.1)


class HeadPoseTests(unittest.TestCase):
    # eye(left), eye(right), forehead, chin of a simple symmetric face (pixel units)
    FACE = np.array([(-45, 0, 0), (45, 0, 0), (0, -70, 0), (0, 60, 0)], dtype=float)

    def angles(self, rotation):
        pts = (rotation @ self.FACE.T).T + np.array([320, 240, 0])
        return M.head_pose(*pts)

    def test_frontal(self):
        for value in self.angles(np.eye(3)):
            self.assertAlmostEqual(value, 0.0, delta=0.5)

    def test_pitch_down_is_positive(self):
        # nodding down: the chin swings AWAY from the camera (+z), forehead toward it
        pitch, yaw, _ = self.angles(rot_x(math.radians(20)))
        self.assertAlmostEqual(pitch, 20.0, delta=1.0)
        self.assertAlmostEqual(yaw, 0.0, delta=1.0)

    def test_pitch_up_is_negative(self):
        pitch, _, _ = self.angles(rot_x(math.radians(-15)))
        self.assertAlmostEqual(pitch, -15.0, delta=1.0)

    def test_yaw_sign(self):
        # image-right eye moving away from the camera = face turns to image-right
        # rot_y(-30 deg) pushes the image-right eye to +z (away from the camera)
        _, yaw, _ = self.angles(rot_y(math.radians(-30)))
        self.assertAlmostEqual(yaw, 30.0, delta=1.0)
        _, yaw, _ = self.angles(rot_y(math.radians(25)))
        self.assertAlmostEqual(yaw, -25.0, delta=1.0)

    def test_roll(self):
        _, _, roll = self.angles(rot_z(math.radians(12)))
        self.assertAlmostEqual(roll, 12.0, delta=1.0)

    def test_combined_rotation(self):
        pitch, yaw, _ = self.angles(rot_x(math.radians(15)) @ rot_y(math.radians(-20)))
        self.assertAlmostEqual(pitch, 15.0, delta=3.0)
        self.assertAlmostEqual(yaw, 20.0, delta=3.0)

    def test_degenerate_input(self):
        self.assertIsNone(M.head_pose((1, 1, 1), (1, 1, 1), (0, 0, 0), (0, 5, 0)))


if __name__ == "__main__":
    unittest.main()
