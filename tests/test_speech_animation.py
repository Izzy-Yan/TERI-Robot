"""Checks for audio-driven speech poses without Pi hardware or network."""
import importlib.util
from pathlib import Path
import struct
import threading
import sys
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "TERI"))
from speech_animation import mouth_open, mouth_timeline


class TimelineTests(unittest.TestCase):
    def test_speech_pause_and_timing(self):
        # 1000 Hz gives 40 samples per window: voice, silence, quieter voice.
        pcm = struct.pack('<120h', *([10000] * 40 + [0] * 40 + [3000] * 40))
        timeline = mouth_timeline(pcm, 1000, -16, 1)
        self.assertEqual(timeline, [True, False, True])
        self.assertFalse(mouth_open(timeline, -0.01))
        self.assertTrue(mouth_open(timeline, 0.02))
        self.assertFalse(mouth_open(timeline, 0.06))
        self.assertTrue(mouth_open(timeline, 0.10))
        self.assertFalse(mouth_open(timeline, 0.13))

    def test_silence_unsigned_and_stereo(self):
        self.assertEqual(mouth_timeline(bytes([128] * 80), 1000, 8, 2), [False])
        stereo = struct.pack('<80h', *([4000, -4000] * 40))
        self.assertEqual(mouth_timeline(stereo, 1000, -16, 2), [True])
        self.assertEqual(mouth_timeline(b'', 1000, -16, 1), [])

    def test_unsupported_format(self):
        with self.assertRaises(ValueError):
            mouth_timeline(b'', 1000, -24, 1)


class PlaybackTests(unittest.TestCase):
    def setUp(self):
        mixer = Mock()
        mixer.get_init.return_value = (1000, -16, 1)
        self.channel = Mock()
        self.channel.get_busy.side_effect = [True, False]
        sound = mixer.Sound.return_value
        sound.get_length.return_value = 0.04
        sound.get_raw.return_value = struct.pack('<40h', *([10000] * 40))
        sound.play.return_value = self.channel
        self.pygame = types.SimpleNamespace(mixer=mixer)
        self.gtts = types.ModuleType('gtts')
        self.gtts.gTTS = Mock()
        spec = importlib.util.spec_from_file_location('test_tts', ROOT / 'TERI/tts_module.py')
        self.tts = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'pygame': self.pygame, 'gtts': self.gtts}):
            spec.loader.exec_module(self.tts)
        self.tts.face_animator = Mock()

    def test_playback_drives_pose_and_cleans_up(self):
        observed = []
        self.tts.set_speech_callbacks(on_start=lambda duration: observed.append(self.tts.is_mouth_open()),
                                      on_end=lambda: observed.append(self.tts.is_mouth_open()))
        with patch.object(self.tts.time, 'sleep'):
            self.tts.speak('hello')
        self.assertEqual(observed, [True, False])
        self.assertFalse(self.tts.is_mouth_open())

    def test_synthesis_does_not_start_expression_and_playback_error_resets_it(self):
        synthesis_started = threading.Event()
        allow_play = threading.Event()
        def save(_):
            synthesis_started.set()
            allow_play.wait(2)
        self.gtts.gTTS.return_value.save.side_effect = save
        self.channel.get_busy.side_effect = RuntimeError('device failure')
        thread = threading.Thread(target=self.tts.speak, args=('hello',), kwargs={'expression': 'happy'})
        with self.assertLogs('Teri.TTS', level='ERROR'):
            thread.start()
            try:
                self.assertTrue(synthesis_started.wait(2))
                self.tts.face_animator.set_expression.assert_not_called()
            finally:
                allow_play.set()
                thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(self.tts.face_animator.set_expression.call_args_list,
                         [unittest.mock.call('happy'), unittest.mock.call('neutral')])

    def test_overlapping_speech_keeps_expression_until_its_own_playback_ends(self):
        first_playing = threading.Event()
        release_first = threading.Event()
        second_entered = threading.Event()
        first_channel, second_channel = Mock(), Mock()
        def first_busy():
            first_playing.set()
            return not release_first.is_set()
        first_channel.get_busy.side_effect = first_busy
        second_channel.get_busy.return_value = False
        first_sound, second_sound = Mock(), Mock()
        for sound in (first_sound, second_sound):
            sound.get_length.return_value = 0.04
            sound.get_raw.return_value = struct.pack('<40h', *([10000] * 40))
        first_sound.play.return_value = first_channel
        second_sound.play.return_value = second_channel
        self.pygame.mixer.Sound.side_effect = [first_sound, second_sound]
        first = threading.Thread(target=self.tts.speak, args=('first',), kwargs={'expression': 'curious'})
        def second_speech():
            second_entered.set()
            self.tts.speak('second', expression='happy')
        second = threading.Thread(target=second_speech)
        first.start()
        try:
            self.assertTrue(first_playing.wait(2))
            second.start()
            self.assertTrue(second_entered.wait(2))
            self.tts.face_animator.set_expression.assert_called_once_with('curious')
            second_sound.play.assert_not_called()
        finally:
            release_first.set()
            first.join(2)
            if second.ident is not None:
                second.join(2)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(self.tts.face_animator.set_expression.call_args_list,
                         [unittest.mock.call('curious'), unittest.mock.call('neutral'),
                          unittest.mock.call('happy'), unittest.mock.call('neutral')])

    def test_eye_roll_is_temporary_and_rate_limited(self):
        self.channel.get_busy.side_effect = None
        self.channel.get_busy.return_value = False
        self.tts.speak('one', expression='smirking', gesture='eye-roll')
        self.tts.speak('two', expression='happy', gesture='eye-roll')
        self.tts.face_animator.trigger_eye_roll.assert_called_once()
        self.assertEqual(self.tts.face_animator.clear_eye_roll.call_count, 2)
        self.assertEqual(self.tts.face_animator.set_expression.call_args_list,
                         [unittest.mock.call('smirking'), unittest.mock.call('neutral'),
                          unittest.mock.call('happy'), unittest.mock.call('neutral')])

    def test_analysis_failure_still_plays_and_closes(self):
        self.pygame.mixer.Sound.return_value.get_raw.side_effect = RuntimeError('decode')
        with patch.object(self.tts.time, 'sleep'), self.assertLogs('Teri.TTS', level='ERROR'):
            self.tts.speak('hello')
        self.pygame.mixer.Sound.return_value.play.assert_called_once()
        self.assertFalse(self.tts.is_mouth_open())

    def test_no_channel_and_synthesis_failure_close(self):
        end = Mock()
        self.tts.set_speech_callbacks(on_end=end)
        self.pygame.mixer.Sound.return_value.play.return_value = None
        self.tts.speak('hello')
        self.gtts.gTTS.side_effect = RuntimeError('offline')
        with self.assertLogs('Teri.TTS', level='ERROR'):
            self.tts.speak('hello')
        self.assertEqual(end.call_count, 2)
        self.tts.face_animator.set_expression.assert_not_called()
        self.assertFalse(self.tts.is_mouth_open())


if __name__ == '__main__':
    unittest.main()
