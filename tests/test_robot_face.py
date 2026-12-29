"""Hardware-independent face motion and drawing tests."""
import math
import importlib.util
from pathlib import Path
import random
import sys
import types
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'TERI'))
from robot_face import (FaceAnimator, FaceArtCache, clamp_gaze, draw_face,
                        face_layout, preview_expression)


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

    def test_thinking_is_subtle_varied_and_preserves_explicit_gaze(self):
        face = FaceAnimator(rng=random.Random(2), now=0)
        face.set_gaze(1, 0, 'right')
        face.set_activity('thinking')
        left, right, openness = face.update(0.2)
        self.assertLess(left[1], 0)
        self.assertGreater(right[0], 0)
        self.assertAlmostEqual(openness, 0.88)
        self.assertGreater(face.get_brows()[0], 0)
        face.set_activity(None)
        face.set_activity('thinking')
        self.assertEqual(face._thinking_variant, 2)
        face.set_activity('listening')
        self.assertEqual(face.get_activity(), 'listening')
        self.assertEqual(face.get_expression(), 'neutral')
        with self.assertRaises(ValueError):
            face.set_activity('unsupported')

    def test_brows_are_independently_controlled_and_release_to_expression(self):
        face = FaceAnimator(rng=random.Random(2), now=0)
        face.set_brow(1, 'left')
        face.set_brow(-1, 'right')
        face.update(0.2)
        left, right = face.get_brows()
        self.assertGreater(left, 0)
        self.assertLess(right, 0)
        face.clear_brow('left')
        face.update(0.4)
        left2, right2 = face.get_brows()
        self.assertLess(left2, left)
        self.assertLess(right2, right)
        with self.assertRaises(ValueError):
            face.set_brow(float('nan'))
        with self.assertRaises(ValueError):
            face.clear_brow('middle')

    def test_preview_cycles_without_input(self):
        self.assertEqual([preview_expression(t) for t in (0, 4, 8, 12, 16)],
                         ['neutral', 'curious', 'smirking', 'eye-roll', 'neutral'])

    def test_expression_validation_and_one_shot_eye_roll_restores_gaze(self):
        face = FaceAnimator(rng=random.Random(2), now=0)
        face.set_gaze(-1, 0, 'left')
        face.set_gaze(1, 0, 'right')
        with self.assertRaises(ValueError):
            face.set_expression('unknown', now=0)
        face.set_expression('eye-roll', now=1)
        left, right, _ = face.update(1.45)
        self.assertLess(left[1], 0)
        self.assertLess(right[1], 0)
        # Repeated setting must not restart the gesture.
        face.set_expression('eye-roll', now=2)
        left, right, _ = face.update(3)
        self.assertLess(left[0], 0)
        self.assertGreater(right[0], 0)
        self.assertEqual(face.get_expression(), 'eye-roll')
        face.set_expression('curious', now=3)
        self.assertEqual(face.get_expression(), 'curious')

    def test_mouth_fades_to_neutral_and_new_expression_cancels_fade(self):
        face = FaceAnimator(now=0)
        face.set_expression('happy', now=1)
        face.set_expression('neutral', now=2)
        self.assertEqual(face.get_mouth_fade(2), ('happy', 255))
        self.assertTrue(0 < face.get_mouth_fade(2.2)[1] < 255)
        self.assertIsNone(face.get_mouth_fade(2.4))
        face.set_expression('smirking', now=2.2)
        self.assertIsNone(face.get_mouth_fade(2.2))

    def test_gesture_is_one_shot_and_preserves_expression_and_gaze(self):
        face = FaceAnimator(rng=random.Random(2), now=0)
        face.set_expression('happy', now=0)
        face.set_gaze(1, 0, 'right')
        face.trigger_eye_roll(now=1)
        _, right, _ = face.update(1.5)
        self.assertLess(right[1], 0)
        self.assertEqual(face.get_expression(), 'happy')
        face.clear_eye_roll()
        _, right2, _ = face.update(1.7)
        self.assertGreater(right2[0], right[0])
        self.assertEqual(face.get_expression(), 'happy')

    def test_eye_roll_moves_across_both_sides(self):
        # Reset smoothing for each sample to inspect the intended path.
        samples = []
        for now in (1.45, 2.35):
            face = FaceAnimator(rng=random.Random(2), now=now - 0.2)
            face.set_expression('eye-roll', now=1)
            samples.append(face.update(now)[0])
        self.assertLess(samples[0][0], 0)
        self.assertGreater(samples[1][0], 0)
        self.assertLess(samples[0][1], 0)
        self.assertLess(samples[1][1], 0)

    def test_layout_preserves_proportions(self):
        self.assertEqual(face_layout(1000, 600), (0, 0, 1))
        self.assertEqual(face_layout(2000, 600), (500, 0, 1))
        self.assertEqual(face_layout(1000, 1200), (0, 300, 1))

    def test_render_selects_independent_gaze_blink_and_audio_layers(self):
        import robot_face
        keys = ['plate', 'socket', 'socket_right', 'iris', 'iris_listening', 'brow', 'brow_right',
                'mask_2', 'mask_2_right', 'lid_2', 'lid_2_right',
                'mouth_smirking_open', 'mouth_smirking_closed']
        cache = Mock()
        cache.assets = {key: key for key in keys}
        cache.eye_work = Mock()
        surface = Mock()
        surface.get_size.return_value = (1000, 600)
        animator = Mock()
        animator.update.return_value = ((-1, 0), (1, 0), 0.2)
        animator.get_expression.return_value = 'smirking'
        animator.get_mouth_fade.return_value = None
        animator.get_brows.return_value = (0, 0.5)
        pygame = types.SimpleNamespace(BLEND_RGBA_MULT=1)
        with patch.dict(sys.modules, {'pygame': pygame}), patch.object(robot_face, '_face_art_cache', cache):
            draw_face(surface, animator, mouth_open=True)
        surface.blit.assert_any_call('mouth_smirking_open', (360, 428))
        surface.blit.assert_any_call('brow', (130, 90))
        surface.blit.assert_any_call('brow_right', (570, 78))
        cache.eye_work.blit.assert_any_call('iris', (64, 26))
        cache.eye_work.blit.assert_any_call('iris', (108, 26))
        cache.eye_work.blit.assert_any_call('mask_2', (0, 0), special_flags=1)
        cache.eye_work.blit.assert_any_call('mask_2_right', (0, 0), special_flags=1)
        cache.eye_work.reset_mock()
        animator.get_activity.return_value = 'listening'
        with patch.dict(sys.modules, {'pygame': pygame}), patch.object(robot_face, '_face_art_cache', cache):
            draw_face(surface, animator, mouth_open=False)
        cache.eye_work.blit.assert_any_call('iris_listening', (64, 26))

    def test_cache_reuses_scaled_art_until_scale_or_brightness_changes(self):
        class Layer:
            def copy(self): return Layer()
            def get_width(self): return 100
            def get_height(self): return 50
            def get_size(self): return (100, 50)
            def fill(self, *args, **kwargs): pass
        pygame = types.SimpleNamespace(
            image=types.SimpleNamespace(load=Mock(side_effect=lambda path: Layer())),
            transform=types.SimpleNamespace(smoothscale=Mock(side_effect=lambda source, size: Layer()),
                                            flip=Mock(side_effect=lambda source, x, y: Layer())),
            Surface=Mock(side_effect=lambda *args: Layer()), SRCALPHA=1, BLEND_RGBA_MULT=2, BLEND_RGB_ADD=3)
        cache = FaceArtCache()
        cache.prepare(pygame, 1, 1)
        calls = pygame.image.load.call_count
        self.assertGreater(calls, 20)
        cache.prepare(pygame, 1, 1)
        self.assertEqual(pygame.image.load.call_count, calls)
        cache.prepare(pygame, 1, 0.4)
        self.assertEqual(pygame.image.load.call_count, calls)
        self.assertEqual(pygame.transform.smoothscale.call_count, 2 * calls)

    @unittest.skipUnless(importlib.util.find_spec('PIL'), 'Pillow is not installed')
    def test_layer_masks_keep_iris_inside_eye_and_blink(self):
        from PIL import Image
        art = Path(__file__).resolve().parents[1] / 'TERI' / 'face_art'
        open_mask = Image.open(art / 'mask_10.png').getchannel('A')
        closed_mask = Image.open(art / 'mask_0.png').getchannel('A')
        self.assertGreater(open_mask.getpixel((160, 100)), 200)
        self.assertEqual(open_mask.getpixel((0, 0)), 0)
        self.assertLess(sum(closed_mask.histogram()[1:]), sum(open_mask.histogram()[1:]) // 10)
        visible = []
        for frame in range(11):
            with Image.open(art / f'mask_{frame}.png') as image:
                visible.append(sum(image.getchannel('A').histogram()[1:]))
        self.assertEqual(visible, sorted(visible))
        for name in ('iris.png', 'brow.png', 'mouth_smirking_open.png'):
            self.assertTrue((art / name).is_file())

    @unittest.skipUnless(importlib.util.find_spec('pygame'), 'Pygame is not installed')
    def test_real_pygame_surface_renders_blink_and_speech(self):
        import pygame
        surface = pygame.Surface((1000, 600))
        animator = Mock()
        animator.get_expression.return_value = 'smirking'
        animator.get_mouth_fade.return_value = None
        animator.get_brows.return_value = (0, 0.5)
        animator.update.return_value = ((1, 0), (-1, 0), 1)
        draw_face(surface, animator, mouth_open=False)
        opened = pygame.image.tostring(surface, 'RGBA')
        animator.update.return_value = ((1, 0), (-1, 0), 0)
        draw_face(surface, animator, mouth_open=True)
        self.assertNotEqual(opened, pygame.image.tostring(surface, 'RGBA'))


if __name__ == '__main__':
    unittest.main()
