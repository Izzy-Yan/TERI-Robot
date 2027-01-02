import math
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'TERI'))
from face_tracking import GazeTracker, map_position
from robot_face import FaceAnimator


class TrackingTests(unittest.TestCase):
    def test_mapping_orientation_mirroring_and_bounds(self):
        self.assertEqual(map_position(50, 25, 100, 50), (0, 0))
        self.assertEqual(map_position(0, 25, 100, 50, mirror=False), (-1, 0))
        self.assertEqual(map_position(0, 25, 100, 50), (1, 0))
        self.assertEqual(map_position(0, 25, 100, 50, rotation=90, mirror=False), (0, -1))
        self.assertEqual(map_position(50, 0, 100, 50, rotation=180, mirror=False, flip_vertical=True), (0, -1))
        self.assertAlmostEqual(math.hypot(*map_position(0, 0, 100, 50)), 1)
        with self.assertRaises(ValueError):
            map_position(0, 0, 0, 50)

    def test_smoothing_and_loss_release(self):
        animator = Mock()
        tracker = GazeTracker(animator, timeout=1, smoothing=0.5)
        tracker.update((1, 0), 0)
        tracker.update((1, 0), 0.5)
        self.assertAlmostEqual(tracker.gaze[0], 1 - math.exp(-1))
        tracker.update(None, 1.0)
        self.assertTrue(tracker.active)
        tracker.update(None, 1.5)
        animator.set_tracking_gaze.assert_called_with(None)
        self.assertFalse(tracker.active)
        tracker.update((-1, 0), 1.6)
        self.assertLess(tracker.gaze[0], 0)

    def test_tracking_yields_to_thinking_explicit_gaze_and_roll(self):
        face = FaceAnimator(rng=random.Random(2), now=0)
        face.set_tracking_gaze((1, 0))
        self.assertGreater(face.update(0.2)[0][0], 0)
        face.set_activity('thinking')
        self.assertLess(face.update(0.4)[0][1], 0)
        face.set_gaze(-1, 0)
        face.set_activity(None)
        self.assertLess(face.update(0.6)[0][0], 0)
        face.clear_gaze()
        face.trigger_eye_roll(now=1)
        self.assertLess(face.update(1.5)[0][1], 0)
        self.assertGreater(face.update(3)[0][0], 0)
        face.set_tracking_gaze(None)
        self.assertLess(face.update(3.2)[0][0], 1)


if __name__ == '__main__':
    unittest.main()
