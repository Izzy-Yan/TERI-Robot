"""Checks for audio-driven speech poses without Pi hardware or network."""
import importlib.util
from pathlib import Path
import struct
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

    def test_playback_drives_pose_and_cleans_up(self):
        observed = []
        self.tts.set_speech_callbacks(on_start=lambda duration: observed.append(self.tts.is_mouth_open()),
                                      on_end=lambda: observed.append(self.tts.is_mouth_open()))
        with patch.object(self.tts.time, 'sleep'):
            self.tts.speak('hello')
        self.assertEqual(observed, [True, False])
        self.assertFalse(self.tts.is_mouth_open())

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
        self.assertFalse(self.tts.is_mouth_open())


if __name__ == '__main__':
    unittest.main()
