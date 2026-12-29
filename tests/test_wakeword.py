"""Hardware-free tests for wake-word stream ownership and handoff."""
import ast
import importlib.util
import os
import struct
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "TERI"))
from conversation_session import run_session


def load_audio():
    numpy = types.ModuleType("numpy")
    class Array:
        def __init__(self, values):
            self.values = list(values)
        def astype(self, _dtype):
            return self
        def __truediv__(self, value):
            return Array(v / value for v in self.values)
        def __len__(self):
            return len(self.values)
        def __setitem__(self, key, value):
            self.values[key] = value.values
    numpy.int16 = object()
    numpy.float32 = object()
    numpy.frombuffer = lambda data, dtype: Array(struct.unpack(f"{len(data) // 2}h", data))
    numpy.zeros = lambda length, dtype: Array([0.0] * length)
    numpy.roll = lambda array, shift: Array(array.values[(-shift) % len(array):] + array.values[:(-shift) % len(array)])
    modules = {name: types.ModuleType(name) for name in
               ("audioop", "pyaudio", "pygame", "speech_recognition")}
    modules["numpy"] = numpy
    modules["pyaudio"].paInt16 = 8
    spec = importlib.util.spec_from_file_location("teri_audio_test", ROOT / "TERI/audio_module.py")
    audio = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(audio)
    return audio


class WakeWordTests(unittest.TestCase):
    def test_local_wake_configuration_sliding_window_and_reset(self):
        audio = load_audio()
        support_module = types.ModuleType("lwake.listen")
        support_module.load_support_set = Mock(return_value=[("one.wav", "reference")])
        features_module = types.ModuleType("lwake.features")
        features_module.extract_embedding_features = Mock(return_value="features")
        features_module.dtw_cosine_normalized_distance = Mock(side_effect=[0.10, 0.099])
        modules = {"lwake": types.ModuleType("lwake"), "lwake.listen": support_module,
                   "lwake.features": features_module}
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {"TERI_WAKEWORD_REFERENCE_DIR": directory,
                                        "TERI_WAKEWORD_THRESHOLD": "0.1",
                                        "TERI_WAKEWORD_BUFFER_SECONDS": "1.0"}), \
                patch.dict(sys.modules, modules):
            detector = audio.init_wakeword()
            support_module.load_support_set.assert_called_once_with(directory, method="embedding")
            stream = Mock()
            stream.read.return_value = struct.pack("4000h", *([16384] * 4000))
            self.assertFalse(audio.wakeword_detected(stream))  # threshold is strict, as in local-wake
            buffer = features_module.extract_embedding_features.call_args.kwargs["y"]
            self.assertEqual(buffer.values[:12000], [0.0] * 12000)
            self.assertEqual(buffer.values[12000:], [0.5] * 4000)
            self.assertTrue(audio.wakeword_detected(stream))
            stream.read.assert_called_with(4000, exception_on_overflow=False)
            audio.reset_wakeword()
            self.assertEqual(detector.buffer.values, [0.0] * 16000)

    def test_wakeword_configuration_rejects_missing_and_invalid_inputs(self):
        audio = load_audio()
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"TERI_WAKEWORD_REFERENCE_DIR": directory + "/missing"}):
                with self.assertRaises(FileNotFoundError):
                    audio.init_wakeword()
            for key, value in (("TERI_WAKEWORD_THRESHOLD", "nan"),
                               ("TERI_WAKEWORD_THRESHOLD", "0"),
                               ("TERI_WAKEWORD_BUFFER_SECONDS", "0.5")):
                with self.subTest(key=key, value=value), \
                        patch.dict(os.environ, {"TERI_WAKEWORD_REFERENCE_DIR": directory, key: value}, clear=True):
                    with self.assertRaises(ValueError):
                        audio.init_wakeword()
            support = types.ModuleType("lwake.listen")
            support.load_support_set = Mock(return_value=[])
            features = types.ModuleType("lwake.features")
            features.extract_embedding_features = Mock()
            features.dtw_cosine_normalized_distance = Mock()
            with patch.dict(os.environ, {"TERI_WAKEWORD_REFERENCE_DIR": directory}, clear=True), \
                    patch.dict(sys.modules, {"lwake": types.ModuleType("lwake"),
                                             "lwake.listen": support, "lwake.features": features}):
                with self.assertRaisesRegex(ValueError, "No valid"):
                    audio.init_wakeword()

    def test_command_listener_reads_speech_recognition_stream_and_recognizes(self):
        audio = load_audio()
        calls = []

        class WrappedStream:
            # Match SpeechRecognition's read(size), with no PyAudio keywords.
            def read(self, size):
                calls.append(("read", size))
                return b"quiet audio"

        class Microphone:
            def __enter__(self):
                calls.append("microphone open")
                return types.SimpleNamespace(stream=WrappedStream())

            def __exit__(self, *args):
                calls.append("microphone closed")

        recognizer = Mock()
        recognizer.listen.side_effect = lambda source, **kwargs: calls.append("listen") or b"recorded"
        recognizer.recognize_google.side_effect = lambda recording: calls.append("recognize") or "Hello TERI"
        audio.sr.Recognizer = Mock(return_value=recognizer)
        audio.sr.Microphone = Mock(return_value=Microphone())
        audio.audioop.rms = Mock(return_value=0)
        with patch.object(audio.time, "time", side_effect=[0, 0, 0, 0.5, 1.1]), \
                patch.object(audio.time, "sleep"):
            self.assertEqual(audio.recognize_command(), "hello teri")
        audio.sr.Microphone.assert_called_once_with()
        self.assertEqual(calls, ["microphone open", ("read", 1024), ("read", 1024),
                                 "listen", "microphone closed", "recognize"])
        recognizer.listen.assert_called_once_with(unittest.mock.ANY, timeout=5, phrase_time_limit=10)

    def test_turn_readiness_only_during_capture_and_clears_on_failures(self):
        for outcome in ('ok', 'timeout', 'unknown', 'capture_error', 'calibration_error'):
            with self.subTest(outcome=outcome):
                audio = load_audio()
                for name in ('WaitTimeoutError', 'UnknownValueError', 'RequestError'):
                    setattr(audio.sr, name, type(name, (Exception,), {}))
                events = []
                recognizer = Mock()
                recognizer.adjust_for_ambient_noise.side_effect = lambda *a, **k: events.append('calibrate')
                recognizer.listen.side_effect = lambda *a, **k: events.append('capture') or b'audio'
                recognizer.recognize_google.side_effect = lambda _: events.append('recognize') or 'Hello'
                if outcome == 'timeout':
                    recognizer.listen.side_effect = audio.sr.WaitTimeoutError()
                elif outcome == 'unknown':
                    recognizer.recognize_google.side_effect = audio.sr.UnknownValueError()
                elif outcome == 'capture_error':
                    recognizer.listen.side_effect = OSError('capture failed')
                elif outcome == 'calibration_error':
                    recognizer.adjust_for_ambient_noise.side_effect = OSError('calibration failed')
                mic = Mock()
                mic.__enter__ = Mock(return_value=object())
                mic.__exit__ = Mock(return_value=False, side_effect=lambda *a: events.append('closed'))
                audio.sr.Recognizer = Mock(return_value=recognizer)
                audio.sr.Microphone = Mock(return_value=mic)
                reply = audio.listen_for_turn(timeout=4, on_listening=lambda active: events.append(active))
                expected = {'ok': 'ok', 'timeout': 'timeout', 'unknown': 'unknown',
                            'capture_error': 'error', 'calibration_error': 'error'}[outcome]
                self.assertEqual(reply.status, expected)
                if outcome == 'ok':
                    self.assertEqual(events, ['calibrate', True, 'capture', False, 'closed', 'recognize'])
                    self.assertEqual(reply.text, 'hello')
                    recognizer.listen.assert_called_once_with(unittest.mock.ANY, timeout=4, phrase_time_limit=10)
                elif outcome != 'calibration_error':
                    self.assertIn(True, events)
                    self.assertIn(False, events)
                    self.assertLess(events.index(True), events.index(False))
                    self.assertLess(events.index(False), events.index('closed'))
                else:
                    self.assertNotIn(True, events)

    def test_delayed_followup_capture_starts_after_calibration_and_keeps_context(self):
        audio = load_audio()
        for name in ('WaitTimeoutError', 'UnknownValueError', 'RequestError'):
            setattr(audio.sr, name, type(name, (Exception,), {}))
        clock = [0.0]
        events = []
        waits = []
        delays = iter((0.2, 7.0))  # Second response starts seven seconds after readiness.
        class Microphone:
            def __enter__(self):
                events.append(('open', clock[0]))
                return object()
            def __exit__(self, *args):
                events.append(('close', clock[0]))
        class Recognizer:
            def adjust_for_ambient_noise(self, source, duration):
                events.append(('calibrate', clock[0]))
                clock[0] += duration
            def listen(self, source, timeout, phrase_time_limit):
                waits.append((timeout, phrase_time_limit))
                events.append(('capture', clock[0]))
                delay = next(delays)
                if delay > timeout:
                    raise audio.sr.WaitTimeoutError()
                clock[0] += delay
                return 'first' if len(waits) == 1 else 'second'
            def recognize_google(self, recording):
                events.append(('recognize', clock[0]))
                return {'first': 'hello', 'second': 'my answer'}[recording]
        audio.sr.Recognizer = Recognizer
        audio.sr.Microphone = Microphone
        histories = []
        def handle(command, history, thinking):
            histories.append((command, history))
            events.append(('answer_finished' if len(histories) == 1 else 'handled', clock[0]))
            return 'What do you think?' if len(histories) == 1 else 'Thanks for answering.'
        def listening(active):
            events.append(('ready' if active else 'not_ready', clock[0]))
        with patch.object(audio.time, 'monotonic', side_effect=lambda: clock[0]):
            run_session(audio.listen_for_turn, handle, Mock(), listening, Mock(), threading.Event())
        self.assertEqual(waits, [(4, 10), (10, 10)])
        self.assertEqual(histories[1], ('my answer', [('hello', 'What do you think?')]))
        self.assertEqual([name for name, _ in events],
                         ['open', 'calibrate', 'ready', 'capture', 'not_ready', 'close', 'recognize',
                          'answer_finished', 'open', 'calibrate', 'ready', 'capture', 'not_ready',
                          'close', 'recognize', 'handled', 'not_ready'])
        second_ready = [time for name, time in events if name == 'ready'][1]
        second_capture = [time for name, time in events if name == 'capture'][1]
        self.assertEqual(second_ready, second_capture)
        self.assertEqual([time for name, time in events if name == 'not_ready'][1] - second_ready, 7.0)

    def test_silence_expires_after_full_followup_window_and_clears_readiness(self):
        audio = load_audio()
        for name in ('WaitTimeoutError', 'UnknownValueError', 'RequestError'):
            setattr(audio.sr, name, type(name, (Exception,), {}))
        clock = [0.0]
        events = []
        class Microphone:
            def __enter__(self): return object()
            def __exit__(self, *args): events.append(('closed', clock[0]))
        class Recognizer:
            calls = 0
            def adjust_for_ambient_noise(self, source, duration): clock[0] += duration
            def listen(self, source, timeout, phrase_time_limit):
                Recognizer.calls += 1
                if Recognizer.calls == 1:
                    return b'first'
                clock[0] += timeout
                raise audio.sr.WaitTimeoutError()
            def recognize_google(self, recording): return 'hello'
        audio.sr.Recognizer = Recognizer
        audio.sr.Microphone = Microphone
        handle = Mock(return_value='Would you like more?')
        def ready(active): events.append(('ready' if active else 'not_ready', clock[0]))
        with patch.object(audio.time, 'monotonic', side_effect=lambda: clock[0]):
            run_session(audio.listen_for_turn, handle, Mock(), ready, Mock(), threading.Event())
        self.assertEqual(handle.call_count, 1)
        second_ready = [time for event, time in events if event == 'ready'][1]
        second_not_ready = [time for event, time in events if event == 'not_ready'][1]
        self.assertAlmostEqual(second_not_ready - second_ready, 10.0)
        self.assertEqual(events[-1][0], 'not_ready')

    def test_unrecognized_early_audio_retries_with_remaining_time_and_no_recalibration(self):
        audio = load_audio()
        for name in ('WaitTimeoutError', 'UnknownValueError', 'RequestError'):
            setattr(audio.sr, name, type(name, (Exception,), {}))
        clock = [0.0]
        events = []
        recognizer = Mock()
        def calibrate(source, duration):
            events.append('calibrate')
            clock[0] += duration
        recognizer.adjust_for_ambient_noise.side_effect = calibrate
        timeouts = []
        def capture(source, timeout, phrase_time_limit):
            timeouts.append(timeout)
            clock[0] += 0.8 if len(timeouts) == 1 else 6.0
            return b'noise' if len(timeouts) == 1 else b'reply'
        recognizer.listen.side_effect = capture
        def transcribe(data):
            clock[0] += 0.2
            if data == b'noise':
                raise audio.sr.UnknownValueError()
            return 'A real answer'
        recognizer.recognize_google.side_effect = transcribe
        class Microphone:
            def __enter__(self):
                events.append('open')
                return object()
            def __exit__(self, *args): events.append('close')
        audio.sr.Recognizer = Mock(return_value=recognizer)
        audio.sr.Microphone = Microphone
        with patch.object(audio.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(audio.time, 'sleep', side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds)):
            result = audio.listen_for_turn(timeout=10, retry_unknown=True,
                                           on_listening=lambda active: events.append(active))
        self.assertEqual(result, audio.ListenResult('ok', 'a real answer'))
        self.assertEqual(len(timeouts), 2)
        self.assertAlmostEqual(timeouts[0], 10.0)
        self.assertAlmostEqual(timeouts[1], 8.95)
        self.assertEqual(events, ['open', 'calibrate', True, False, 'close',
                                  'open', True, False, 'close'])
        recognizer.adjust_for_ambient_noise.assert_called_once()

    def test_false_trigger_then_followup_reply_reaches_handler_with_history(self):
        audio = load_audio()
        for name in ('WaitTimeoutError', 'UnknownValueError', 'RequestError'):
            setattr(audio.sr, name, type(name, (Exception,), {}))
        clock = [0.0]
        captures = iter(((0.2, b'first'), (1.0, b'noise'), (5.0, b'answer')))
        class Microphone:
            def __enter__(self): return object()
            def __exit__(self, *args): pass
        class Recognizer:
            def adjust_for_ambient_noise(self, source, duration): clock[0] += duration
            def listen(self, source, timeout, phrase_time_limit):
                delay, recording = next(captures)
                if delay > timeout:
                    raise audio.sr.WaitTimeoutError()
                clock[0] += delay
                return recording
            def recognize_google(self, recording):
                if recording == b'noise':
                    raise audio.sr.UnknownValueError()
                return {b'first': 'hello', b'answer': 'my follow up'}[recording]
        audio.sr.Recognizer = Recognizer
        audio.sr.Microphone = Microphone
        handle = Mock(side_effect=['What next?', 'Got it.'])
        speaking = Mock()
        with patch.object(audio.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(audio.time, 'sleep', side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds)):
            run_session(audio.listen_for_turn, handle, speaking, Mock(), Mock(), threading.Event())
        self.assertEqual(handle.call_count, 2)
        self.assertEqual(handle.call_args_list[1].args[:2], ('my follow up', [('hello', 'What next?')]))
        speaking.assert_called_once_with('Yes?')

    def test_empty_capture_retries_without_requesting_transcription(self):
        audio = load_audio()
        for name in ('WaitTimeoutError', 'UnknownValueError', 'RequestError'):
            setattr(audio.sr, name, type(name, (Exception,), {}))
        clock = [0.0]
        recognizer = Mock()
        recognizer.adjust_for_ambient_noise.side_effect = lambda source, duration: None
        captures = [types.SimpleNamespace(frame_data=b''), types.SimpleNamespace(frame_data=b'voice')]
        def capture(source, timeout, phrase_time_limit):
            clock[0] += 1
            return captures.pop(0)
        recognizer.listen.side_effect = capture
        recognizer.recognize_google.return_value = 'hello'
        class Microphone:
            def __enter__(self): return object()
            def __exit__(self, *args): pass
        audio.sr.Recognizer = Mock(return_value=recognizer)
        audio.sr.Microphone = Microphone
        with patch.object(audio.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(audio.time, 'sleep', side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds)):
            reply = audio.listen_for_turn(timeout=10, retry_unknown=True)
        self.assertEqual(reply, audio.ListenResult('ok', 'hello'))
        recognizer.recognize_google.assert_called_once()
        self.assertEqual(recognizer.recognize_google.call_args.args[0].frame_data, b'voice')

    def test_timing_logs_exclude_transcript_and_request_error_details(self):
        audio = load_audio()
        for name in ('WaitTimeoutError', 'UnknownValueError', 'RequestError'):
            setattr(audio.sr, name, type(name, (Exception,), {}))
        recognizer = Mock()
        recognizer.listen.return_value = b'audio'
        audio.sr.Recognizer = Mock(return_value=recognizer)
        mic = Mock()
        mic.__enter__ = Mock(return_value=object())
        mic.__exit__ = Mock(return_value=False)
        audio.sr.Microphone = Mock(return_value=mic)
        sensitive = 'synthetic-private-value'
        recognizer.recognize_google.return_value = sensitive
        with self.assertLogs('Teri.Audio', level='INFO') as logs:
            result = audio.listen_for_turn(timeout=10, retry_unknown=True)
        self.assertEqual(result.text, sensitive)
        self.assertNotIn(sensitive, '\n'.join(logs.output))
        self.assertIn('start timeout', '\n'.join(logs.output))
        recognizer.recognize_google.side_effect = audio.sr.RequestError(sensitive)
        with self.assertLogs('Teri.Audio', level='INFO') as logs:
            result = audio.listen_for_turn(timeout=10, retry_unknown=True)
        self.assertEqual(result.status, 'error')
        self.assertNotIn(sensitive, '\n'.join(logs.output))

    def test_early_library_timeout_does_not_end_followup_before_wall_deadline(self):
        audio = load_audio()
        for name in ('WaitTimeoutError', 'UnknownValueError', 'RequestError'):
            setattr(audio.sr, name, type(name, (Exception,), {}))
        clock = [0.0]
        recognizer = Mock()
        recognizer.adjust_for_ambient_noise.side_effect = lambda source, duration: None
        timeouts = []
        def capture(source, timeout, phrase_time_limit):
            timeouts.append(timeout)
            clock[0] += 1 if len(timeouts) == 1 else timeout
            raise audio.sr.WaitTimeoutError()
        recognizer.listen.side_effect = capture
        class Microphone:
            def __enter__(self): return object()
            def __exit__(self, *args): pass
        audio.sr.Recognizer = Mock(return_value=recognizer)
        audio.sr.Microphone = Microphone
        ready = Mock()
        def pause(seconds): clock[0] += seconds
        with patch.object(audio.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(audio.time, 'sleep', side_effect=pause):
            result = audio.listen_for_turn(timeout=10, retry_unknown=True, on_listening=ready)
        self.assertEqual(result.status, 'timeout')
        self.assertEqual(len(timeouts), 2)
        self.assertAlmostEqual(timeouts[0], 10)
        self.assertAlmostEqual(timeouts[1], 8.95)
        self.assertGreaterEqual(clock[0], 10)
        self.assertEqual(ready.call_args_list, [unittest.mock.call(True), unittest.mock.call(False)])

    @unittest.skipUnless(importlib.util.find_spec('speech_recognition'),
                         'SpeechRecognition is not installed')
    def test_installed_speechrecognition_listen_receives_real_ten_second_timeout(self):
        # Exercise the installed library's real listen/VAD loop using synthetic
        # microphone buffers; no real microphone or online service is needed.
        import speech_recognition as sr
        for speech in (True, False):
            with self.subTest(speech=speech):
                audio = load_audio()
                audio.sr = sr
                clock = [0.0]
                called = []
                class Source(sr.AudioSource):
                    SAMPLE_RATE = 16000
                    SAMPLE_WIDTH = 2
                    CHUNK = 1600
                    def __init__(self): self.read_count = 0
                    def __enter__(self):
                        self.stream = self
                        return self
                    def __exit__(self, *args): self.stream = None
                    def read(self, size):
                        self.read_count += 1
                        clock[0] += 0.1
                        amplitude = 4000 if speech and 75 <= self.read_count < 85 else 0
                        return struct.pack('<1600h', *([amplitude] * 1600))
                source = Source()
                original_listen = sr.Recognizer.listen
                def listen_spy(recognizer, source, timeout=None, phrase_time_limit=None, **kwargs):
                    called.append((timeout, phrase_time_limit))
                    return original_listen(recognizer, source, timeout=timeout,
                                           phrase_time_limit=phrase_time_limit, **kwargs)
                ready = []
                with patch.object(sr, 'Microphone', return_value=source), \
                        patch.object(sr.Recognizer, 'listen', new=listen_spy), \
                        patch.object(sr.Recognizer, 'recognize_google', return_value='late reply'), \
                        patch.object(audio.time, 'monotonic', side_effect=lambda: clock[0]), \
                        patch.object(audio.time, 'sleep', side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds)):
                    result = audio.listen_for_turn(timeout=10, retry_unknown=True,
                                                   on_listening=lambda active: ready.append((active, clock[0])))
                self.assertEqual(called[0], (10, 10))
                self.assertEqual(result.status, 'ok' if speech else 'timeout')
                self.assertTrue(ready[0][0])
                self.assertFalse(ready[-1][0])
                if speech:
                    self.assertEqual(result.text, 'late reply')
                    self.assertGreater(ready[-1][1] - ready[0][1], 7)
                else:
                    self.assertGreaterEqual(ready[-1][1] - ready[0][1], 10)

    @unittest.skipUnless(importlib.util.find_spec('speech_recognition'),
                         'SpeechRecognition is not installed')
    def test_installed_speechrecognition_retries_noise_then_hears_reply(self):
        import speech_recognition as sr
        audio = load_audio()
        audio.sr = sr
        clock = [0.0]
        sources = []
        class Source(sr.AudioSource):
            SAMPLE_RATE = 16000
            SAMPLE_WIDTH = 2
            CHUNK = 1600
            def __init__(self, index):
                self.index, self.read_count = index, 0
            def __enter__(self):
                self.stream = self
                return self
            def __exit__(self, *args): self.stream = None
            def read(self, size):
                self.read_count += 1
                clock[0] += 0.1
                first_voice = 13 <= self.read_count < 23
                second_voice = 25 <= self.read_count < 35
                amplitude = 5000 if (first_voice if self.index == 0 else second_voice) else 0
                return struct.pack('<1600h', *([amplitude] * 1600))
        def microphone():
            source = Source(len(sources))
            sources.append(source)
            return source
        calls = []
        original_listen = sr.Recognizer.listen
        def listen_spy(recognizer, source, timeout=None, phrase_time_limit=None, **kwargs):
            calls.append((timeout, phrase_time_limit))
            return original_listen(recognizer, source, timeout=timeout,
                                   phrase_time_limit=phrase_time_limit, **kwargs)
        ready = []
        with patch.object(sr, 'Microphone', side_effect=microphone), \
                patch.object(sr.Recognizer, 'listen', new=listen_spy), \
                patch.object(sr.Recognizer, 'recognize_google', side_effect=[sr.UnknownValueError(), 'heard you']), \
                patch.object(audio.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(audio.time, 'sleep', side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds)):
            result = audio.listen_for_turn(timeout=10, retry_unknown=True,
                                           on_listening=lambda active: ready.append(active))
        self.assertEqual(result, audio.ListenResult('ok', 'heard you'))
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], (10, 10))
        self.assertGreater(calls[1][0], 0)
        self.assertLess(calls[1][0], 10)
        self.assertEqual(calls[1][1], 10)
        self.assertEqual(ready, [True, False, True, False])
        self.assertEqual(len(sources), 2)

    def test_silent_followup_returns_to_wake_listener_in_both_entry_points(self):
        for entry in ('teri_brain.py', 'main.py'):
            with self.subTest(entry=entry):
                tree = ast.parse((ROOT / 'TERI' / entry).read_text())
                func = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                            and n.name == 'audio_processing_thread')
                events = []
                stop = threading.Event()
                stream = Mock()
                stream.resume.side_effect = lambda: events.append('wake resume')
                stream.pause.side_effect = lambda: events.append('wake pause')
                wake_count = [0]
                def wake(_stream):
                    wake_count[0] += 1
                    events.append('wake detect')
                    if wake_count[0] == 2:
                        stop.set()
                        return False
                    return True
                outcomes = iter((types.SimpleNamespace(status='ok', text='hello'),
                                 types.SimpleNamespace(status='timeout', text=None)))
                def listen(timeout, on_listening, retry_unknown=False):
                    events.append(('listen', timeout))
                    on_listening(True)
                    on_listening(False)
                    return next(outcomes)
                def session(stop_event):
                    run_session(listen, lambda *args: 'Another question?',
                                lambda *args, **kwargs: events.append('prompt'),
                                lambda active: events.append(('ready', active)),
                                lambda active: None, stop_event)
                env = {'logger': Mock(), 'wakeword_detected': wake,
                       'process_command_sequence': session,
                       'reset_wakeword': lambda: events.append('wake reset'),
                       'shutdown_audio_stream': lambda _: events.append('wake close')}
                exec(compile(ast.Module(body=[func], type_ignores=[]), entry, 'exec'), env)
                env['audio_processing_thread'](stream, stop)
                self.assertEqual(events, ['wake resume', 'wake detect', 'wake pause', 'prompt',
                                          ('listen', 4), ('ready', True), ('ready', False),
                                          ('listen', 10), ('ready', True), ('ready', False),
                                          ('ready', False), 'wake reset', 'wake resume',
                                          'wake detect', 'wake close'])

    def test_silence_read_failure_is_not_silently_retried(self):
        audio = load_audio()
        stream = Mock()
        stream.read.side_effect = OSError("microphone failed")
        with self.assertRaisesRegex(OSError, "microphone failed"):
            audio.wait_for_silence(types.SimpleNamespace(stream=stream))
        stream.read.assert_called_once_with(1024)

    def test_face_sampling_clears_thinking_on_failure(self):
        tree = ast.parse((ROOT / 'TERI/face_module.py').read_text())
        func = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'handle_face_recognition')
        thinking = Mock()
        env = {'logger': Mock(), 'load_known_faces': Mock(side_effect=OSError('read failed'))}
        exec(compile(ast.Module(body=[func], type_ignores=[]), 'face_module.py', 'exec'), env)
        with self.assertRaises(OSError):
            env['handle_face_recognition'](Mock(), Mock(), set_thinking=thinking)
        self.assertEqual(thinking.call_args_list, [unittest.mock.call(True), unittest.mock.call(False)])

    def test_stream_close_and_reopen(self):
        audio = load_audio()
        pa = Mock()
        first, second = Mock(), Mock()
        first.is_active.return_value = True
        second.is_active.return_value = True
        pa.open.side_effect = [first, second]
        audio.pyaudio.PyAudio = Mock(return_value=pa)
        stream = audio.WakeWordStream()
        pa.open.assert_called_with(rate=16000, channels=1, format=8, input=True, frames_per_buffer=4000)
        stream.pause()
        first.stop_stream.assert_called_once()
        first.close.assert_called_once()
        stream.resume()
        stream.close()
        second.close.assert_called_once()
        pa.terminate.assert_called_once()

    def test_audio_worker_handoff_and_shutdown_in_both_entry_points(self):
        for entry in ("teri_brain.py", "main.py"):
            with self.subTest(entry=entry):
                source = (ROOT / "TERI" / entry).read_text()
                tree = ast.parse(source)
                func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "audio_processing_thread")
                stop = threading.Event()
                calls = []
                stream = Mock()
                stream.resume.side_effect = lambda: calls.append("resume")
                stream.pause.side_effect = lambda: calls.append("pause")
                env = {"logger": Mock(), "wakeword_detected": lambda s: True,
                       "process_command_sequence": lambda stop_event: (calls.append("command"), stop.set()),
                       "reset_wakeword": lambda: calls.append("reset"),
                       "shutdown_audio_stream": lambda s: calls.append("close")}
                exec(compile(ast.Module(body=[func], type_ignores=[]), entry, "exec"), env)
                env["audio_processing_thread"](stream, stop)
                self.assertEqual(calls, ["resume", "pause", "command", "reset", "close"])

    def test_real_stream_handoff_reopens_after_command_in_both_entry_points(self):
        for entry in ("teri_brain.py", "main.py"):
            with self.subTest(entry=entry):
                audio = load_audio()
                calls = []
                stop = threading.Event()
                pa = Mock()
                first, second = Mock(), Mock()
                for label, stream in (("first", first), ("second", second)):
                    stream.is_active.return_value = True
                    stream.stop_stream.side_effect = lambda label=label: calls.append(label + " stop")
                    stream.close.side_effect = lambda label=label: calls.append(label + " close")
                first.read.side_effect = lambda *args, **kwargs: calls.append("wake read") or b"wake"
                def second_read(*args, **kwargs):
                    calls.append("resumed read")
                    stop.set()
                    return b"next"
                second.read.side_effect = second_read
                def open_stream(**kwargs):
                    calls.append("open")
                    return first if calls.count("open") == 1 else second
                pa.open.side_effect = open_stream
                pa.terminate.side_effect = lambda: calls.append("terminate")
                audio.pyaudio.PyAudio = Mock(return_value=pa)
                audio.wakeword_detector = Mock()
                audio.wakeword_detector.process.side_effect = [True, False]
                stream = audio.WakeWordStream()
                tree = ast.parse((ROOT / "TERI" / entry).read_text())
                func = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                            and n.name == "audio_processing_thread")
                env = {"logger": Mock(), "wakeword_detected": audio.wakeword_detected,
                       "process_command_sequence": lambda stop_event: calls.append("command"),
                       "reset_wakeword": audio.reset_wakeword,
                       "shutdown_audio_stream": audio.shutdown_audio_stream}
                exec(compile(ast.Module(body=[func], type_ignores=[]), entry, "exec"), env)
                env["audio_processing_thread"](stream, stop)
                self.assertEqual(calls, ["open", "wake read", "first stop", "first close",
                                         "command", "open", "resumed read", "second stop",
                                         "second close", "terminate"])

    def test_shutdown_waits_for_active_interaction_in_both_entry_points(self):
        for entry in ("teri_brain.py", "main.py"):
            with self.subTest(entry=entry):
                audio = load_audio()
                tree = ast.parse((ROOT / "TERI" / entry).read_text())
                func = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                            and n.name == "audio_processing_thread")
                stop = threading.Event()
                entered = threading.Event()
                release = threading.Event()
                closed = threading.Event()
                stream = Mock()
                stream.close.side_effect = closed.set
                def interaction(stop_event):
                    entered.set()
                    if not release.wait(3):
                        raise AssertionError("interaction was not released")
                env = {"logger": Mock(), "wakeword_detected": lambda s: True,
                       "process_command_sequence": interaction,
                       "reset_wakeword": Mock(),
                       "shutdown_audio_stream": audio.shutdown_audio_stream}
                exec(compile(ast.Module(body=[func], type_ignores=[]), entry, "exec"), env)
                worker = threading.Thread(target=env["audio_processing_thread"], args=(stream, stop))
                worker.start()
                self.assertTrue(entered.wait(1))
                done = threading.Event()
                def shutdown():
                    audio.stop_audio_worker(worker, stream, stop)
                    done.set()
                waiter = threading.Thread(target=shutdown)
                waiter.start()
                try:
                    self.assertTrue(stop.wait(1))
                    self.assertFalse(done.wait(0.05))
                    self.assertFalse(closed.is_set())
                finally:
                    release.set()
                    waiter.join(2)
                    worker.join(2)
                self.assertTrue(done.is_set())
                self.assertTrue(closed.is_set())
                stream.resume.assert_called_once()
                stream.close.assert_called_once()

    def test_shutdown_cleans_up_when_worker_never_started(self):
        audio = load_audio()
        stream = Mock()
        stop = threading.Event()
        worker = threading.Thread(target=lambda: None)
        audio.stop_audio_worker(worker, stream, stop)
        self.assertTrue(stop.is_set())
        stream.close.assert_called_once()

    def test_alternate_entry_waits_for_async_speech(self):
        tree = ast.parse((ROOT / "TERI/main.py").read_text())
        func = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "wait_for_speech_threads")
        release = threading.Event()
        speaking = threading.Thread(target=lambda: release.wait(2))
        speaking.start()
        speech_threads = {speaking}
        lock = threading.Lock()
        env = {"speech_threads": speech_threads, "speech_threads_lock": lock, "logger": Mock()}
        exec(compile(ast.Module(body=[func], type_ignores=[]), "main.py", "exec"), env)
        done = threading.Event()
        waiter = threading.Thread(target=lambda: (env["wait_for_speech_threads"](), done.set()))
        waiter.start()
        try:
            self.assertFalse(done.wait(0.05))
        finally:
            with lock:
                speech_threads.clear()
            release.set()
            speaking.join(2)
            waiter.join(2)
        self.assertTrue(done.is_set())


if __name__ == "__main__":
    unittest.main()
