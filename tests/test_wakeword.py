"""Hardware-free tests for wake-word stream ownership and handoff."""
import ast
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


def load_audio():
    numpy = types.ModuleType("numpy")
    numpy.int16 = object()
    numpy.frombuffer = Mock(return_value="pcm samples")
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
    def test_model_configuration_and_scores(self):
        audio = load_audio()
        model = Mock()
        model.predict.return_value = {"hey_teri": 0.6}
        model_module = types.ModuleType("openwakeword.model")
        model_module.Model = Mock(return_value=model)
        with tempfile.NamedTemporaryFile(suffix=".onnx") as file, \
                patch.dict(os.environ, TERI_WAKEWORD_MODEL=file.name, TERI_WAKEWORD_THRESHOLD="0.7"), \
                patch.dict(sys.modules, {"openwakeword": types.ModuleType("openwakeword"),
                                         "openwakeword.model": model_module}):
            audio.init_wakeword()
            model_module.Model.assert_called_once_with(wakeword_models=[file.name], inference_framework="onnx")
            stream = Mock()
            stream.read.return_value = b"audio"
            self.assertFalse(audio.wakeword_detected(stream))
            model.predict.return_value = {"hey_teri": 0.8}
            self.assertTrue(audio.wakeword_detected(stream))
            stream.read.assert_called_with(1280, exception_on_overflow=False)
            audio.reset_wakeword()
            model.reset.assert_called_once()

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

    def test_silence_read_failure_is_not_silently_retried(self):
        audio = load_audio()
        stream = Mock()
        stream.read.side_effect = OSError("microphone failed")
        with self.assertRaisesRegex(OSError, "microphone failed"):
            audio.wait_for_silence(types.SimpleNamespace(stream=stream))
        stream.read.assert_called_once_with(1024)

    def test_stream_close_and_reopen(self):
        audio = load_audio()
        pa = Mock()
        first, second = Mock(), Mock()
        first.is_active.return_value = True
        second.is_active.return_value = True
        pa.open.side_effect = [first, second]
        audio.pyaudio.PyAudio = Mock(return_value=pa)
        stream = audio.WakeWordStream()
        pa.open.assert_called_with(rate=16000, channels=1, format=8, input=True, frames_per_buffer=1280)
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
                       "process_command_sequence": lambda: (calls.append("command"), stop.set()),
                       "reset_wakeword": lambda: calls.append("reset"),
                       "shutdown_audio_stream": lambda s: calls.append("close")}
                exec(compile(ast.Module(body=[func], type_ignores=[]), entry, "exec"), env)
                env["audio_processing_thread"](stream, stop)
                self.assertEqual(calls, ["resume", "pause", "command", "reset", "close"])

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
                def interaction():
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
