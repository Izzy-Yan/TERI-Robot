"""Hardware-independent face motion and drawing tests."""
import math
from pathlib import Path
import random
import sys
import types
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'TERI'))
from robot_face import FaceAnimator, clamp_gaze, draw_face, face_layout, pupil_offset


class FaceTests(unittest.TestCase):
    def test_gaze_clamps_and_rejects_invalid_values(self):
        x, y = clamp_gaze(5, -5)
        self.assertAlmostEqual(math.hypot(x, y), 1)
        with self.assertRaises(ValueError):
            clamp_gaze(float('nan'), 0)
        with self.assertRaises(ValueError):
            FaceAnimator(now=0).set_gaze(0, 0, eye='center')

    def test_independent_gaze_and_idle_reset(self):
        face = FaceAnimator(rng=random.Random(2), now=0)
        face.set_gaze(-1, 0, 'left')
        face.set_gaze(1, 0, 'right')
        left, right, _ = face.update(0.2)
        self.assertLess(left[0], 0)
        self.assertGreater(right[0], 0)
        face.clear_gaze('left')
        left2, right2, _ = face.update(0.4)
        self.assertGreater(left2[0], left[0])
        self.assertGreater(right2[0], right[0])

    def test_blink_closes_and_reopens(self):
        face = FaceAnimator(rng=random.Random(2), now=0)
        face._next_blink = 1
        self.assertEqual(face.update(1)[2], 1)
        self.assertLess(face.update(1.1)[2], 0.1)
        self.assertEqual(face.update(1.21)[2], 1)

    def test_pupils_remain_in_ellipses(self):
        # Triangle inequality bounds the pupil circle within the eye ellipse.
        for angle in range(360):
            gaze = (math.cos(math.radians(angle)), math.sin(math.radians(angle)))
            dx, dy = pupil_offset(gaze, 60, 105, 24)
            for a in range(0, 360, 5):
                x = dx + 24 * math.cos(math.radians(a))
                y = dy + 24 * math.sin(math.radians(a))
                self.assertLessEqual((x / 60) ** 2 + (y / 105) ** 2, 1)

    def test_layout_preserves_proportions(self):
        self.assertEqual(face_layout(1000, 600), (0, 0, 1))
        self.assertEqual(face_layout(2000, 600), (500, 0, 1))
        self.assertEqual(face_layout(1000, 1200), (0, 300, 1))

    def test_render_uses_speech_pose_and_blink(self):
        draw = types.SimpleNamespace(rect=Mock(), ellipse=Mock(), circle=Mock(), line=Mock())
        pygame = types.SimpleNamespace(draw=draw, Rect=lambda *args: args)
        surface = Mock()
        surface.get_size.return_value = (1000, 600)
        animator = Mock()
        animator.update.return_value = ((0, 0), (0, 0), 1)
        with patch.dict(sys.modules, {'pygame': pygame}):
            draw_face(surface, animator, mouth_open=False)
            self.assertEqual(draw.line.call_count, 1)
            draw.line.reset_mock()
            draw_face(surface, animator, mouth_open=True)
            self.assertEqual(draw.line.call_count, 0)
            self.assertGreaterEqual(draw.ellipse.call_count, 10)
            draw.circle.reset_mock()
            animator.update.return_value = ((0, 0), (0, 0), 0.05)
            draw_face(surface, animator, mouth_open=True)
            draw.circle.assert_not_called()


if __name__ == '__main__':
    unittest.main()
