# audio_module.py
import time
import audioop
import os
from pathlib import Path
import logging
import math
from typing import NamedTuple

import numpy as np
import pyaudio
import speech_recognition as sr

logger = logging.getLogger('Teri.Audio')

# Match local-wake's default 250 ms sliding window and 16 kHz mono audio.
SAMPLE_RATE = 16000
FRAME_LENGTH = 4000
DEFAULT_REFERENCE_DIR = Path.home() / "teri-wake-reference"
MIN_BUFFER_SECONDS = 12400 / SAMPLE_RATE

wakeword_detector = None


class LocalWakeDetector:
    """Compare a sliding microphone window to recorded local-wake references."""
    def __init__(self, reference_dir, threshold, buffer_seconds):
        from lwake.listen import load_support_set
        from lwake.features import extract_embedding_features, dtw_cosine_normalized_distance

        self.references = load_support_set(str(reference_dir), method="embedding")
        if not self.references:
            raise ValueError(f"No valid .wav wake-word references found in {reference_dir}")
        self.extract_features = extract_embedding_features
        self.distance = dtw_cosine_normalized_distance
        self.threshold = threshold
        self.buffer_length = int(buffer_seconds * SAMPLE_RATE)
        self.reset()

    def reset(self):
        self.buffer = np.zeros(self.buffer_length, dtype=np.float32)

    def process(self, pcm):
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if len(samples) != FRAME_LENGTH:
            raise ValueError(f"Expected {FRAME_LENGTH} audio samples, got {len(samples)}")
        self.buffer = np.roll(self.buffer, -len(samples))
        self.buffer[-len(samples):] = samples
        features = self.extract_features(y=self.buffer, sample_rate=SAMPLE_RATE)
        if features is None:
            return False
        for filename, reference in self.references:
            score = self.distance(features, reference)
            if score < self.threshold:
                logger.info("Wake reference %s matched (distance %.4f)", filename, score)
                return True
        return False


def init_wakeword():
    """Load the reference set once and validate the detector configuration."""
    global wakeword_detector
    if wakeword_detector is not None:
        return wakeword_detector
    reference_dir = Path(os.environ.get("TERI_WAKEWORD_REFERENCE_DIR", str(DEFAULT_REFERENCE_DIR))).expanduser()
    if not reference_dir.is_dir():
        raise FileNotFoundError(f"Wake-word reference directory not found: {reference_dir}")
    threshold = float(os.environ.get("TERI_WAKEWORD_THRESHOLD", "0.1"))
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("TERI_WAKEWORD_THRESHOLD must be a positive finite distance")
    buffer_seconds = float(os.environ.get("TERI_WAKEWORD_BUFFER_SECONDS", "1.0"))
    if not math.isfinite(buffer_seconds) or buffer_seconds < MIN_BUFFER_SECONDS:
        raise ValueError(f"TERI_WAKEWORD_BUFFER_SECONDS must be at least {MIN_BUFFER_SECONDS:.3f}")
    wakeword_detector = LocalWakeDetector(reference_dir, threshold, buffer_seconds)
    logger.info("Loaded %d wake references from %s (threshold %s, buffer %ss)",
                len(wakeword_detector.references), reference_dir, threshold, buffer_seconds)
    return wakeword_detector


class WakeWordStream:
    """Own a PortAudio input that can be closed while speech recognition uses it."""
    def __init__(self):
        self.pa = pyaudio.PyAudio()
        self.stream = None
        try:
            self.resume()
        except Exception:
            self.pa.terminate()
            raise

    def resume(self):
        if self.stream is None:
            self.stream = self.pa.open(rate=SAMPLE_RATE, channels=1,
                                       format=pyaudio.paInt16, input=True,
                                       frames_per_buffer=FRAME_LENGTH)

    def pause(self):
        if self.stream is not None:
            stream, self.stream = self.stream, None
            try:
                if stream.is_active():
                    stream.stop_stream()
            finally:
                stream.close()

    def read(self, *args, **kwargs):
        return self.stream.read(*args, **kwargs)

    def close(self):
        try:
            self.pause()
        finally:
            self.pa.terminate()


def get_audio_stream():
    """Create the wake-word detector and microphone stream."""
    init_wakeword()
    return WakeWordStream()


def wakeword_detected(audio_stream):
    """Read and compare one 250 ms microphone frame."""
    pcm = audio_stream.read(FRAME_LENGTH, exception_on_overflow=False)
    return wakeword_detector.process(pcm)


def reset_wakeword():
    """Discard pre-command audio after an interaction."""
    if wakeword_detector is not None:
        wakeword_detector.reset()

SILENCE_THRESHOLD = 500  # Increased threshold for better detection
SILENCE_DURATION = 1.0   # Seconds required for silence
MAX_SILENCE_WAIT = 3.0   # Maximum time to wait for silence before proceeding

def wait_for_silence(source, silence_duration=SILENCE_DURATION, threshold=SILENCE_THRESHOLD):
    """Wait for period of quiet before listening for command"""
    logger.info("Waiting for a period of quiet...")
    silence_start = None
    buffer_size = 1024
    start_time = time.time()
    
    while True:
        # Check if we've waited too long
        if time.time() - start_time > MAX_SILENCE_WAIT:
            logger.info("Max silence wait time exceeded, proceeding anyway")
            return
            
        # SpeechRecognition wraps PyAudio and exposes read(size) only; its
        # wrapper handles PyAudio's overflow option internally.
        data = source.stream.read(buffer_size)
        
        rms = audioop.rms(data, 2)
        
        if rms < threshold:
            if silence_start is None:
                silence_start = time.time()
            elif time.time() - silence_start >= silence_duration:
                logger.info("Silence detected.")
                return
        else:
            silence_start = None
        
        time.sleep(0.05)

def recognize_command(timeout=5):
    """Recognize speech command with improved error handling"""
    recognizer = sr.Recognizer()
    
    # Adjust recognizer settings for better recognition
    recognizer.energy_threshold = 300  # Lower threshold for quieter speech
    recognizer.dynamic_energy_threshold = True
    recognizer.pause_threshold = 0.8  # Shorter pause before considering phrase complete
    
    mic = sr.Microphone()
    
    try:
        with mic as source:
            logger.info("Adjusting for ambient noise...")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            
            logger.info("Preparing command capture; wait for the listening message.")
            wait_for_silence(source)
            
            logger.info("Now listening for your command...")
            try:
                # Listen with timeout
                audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=10)
            except sr.WaitTimeoutError:
                logger.warning("Listening timeout - no speech detected")
                return None
            
        # Try Google Speech Recognition
        try:
            logger.info("Processing speech...")
            command = recognizer.recognize_google(audio).lower()
            logger.info(f"Recognized command: {command}")
            return command
        except sr.UnknownValueError:
            logger.warning("Could not understand audio")
            return None
        except sr.RequestError as e:
            logger.error(f"Could not request results from Google Speech Recognition: {e}")
            return None
            
    except Exception as e:
        logger.error(f"Error in recognize_command: {e}")
        return None

class ListenResult(NamedTuple):
    status: str  # ok, timeout, unknown, error
    text: str = None


def listen_for_turn(timeout=4, on_listening=None, retry_unknown=False):
    """Capture a phrase with a monotonic deadline starting after readiness.

    Follow-ups may retry false triggers without resetting that deadline. The
    microphone is closed and the indicator off during cloud transcription.
    """
    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 300
    recognizer.dynamic_energy_threshold = True
    recognizer.pause_threshold = 0.8
    ready_at = deadline = None
    calibrated = False
    try:
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                logger.info("Follow-up deadline reached after %.2fs", time.monotonic() - ready_at)
                return ListenResult('timeout')
            with sr.Microphone() as source:
                logger.info("Command microphone opened (retry=%s)", calibrated)
                if not calibrated:
                    calibration_started = time.monotonic()
                    recognizer.adjust_for_ambient_noise(source, duration=0.3)
                    calibrated = True
                    logger.info("Calibration finished in %.2fs; energy threshold %.1f",
                                time.monotonic() - calibration_started, recognizer.energy_threshold)
                if on_listening:
                    on_listening(True)
                try:
                    first_attempt = deadline is None
                    if first_attempt:
                        ready_at = time.monotonic()
                        deadline = ready_at + timeout
                    while True:
                        remaining = timeout if first_attempt else deadline - time.monotonic()
                        first_attempt = False
                        if remaining <= 0:
                            logger.info("Speech-start deadline reached after %.2fs", time.monotonic() - ready_at)
                            return ListenResult('timeout')
                        capture_started = time.monotonic()
                        logger.info("Ready for speech: elapsed %.2fs, start timeout %.2fs, phrase limit 10s",
                                    capture_started - ready_at, remaining)
                        try:
                            audio = recognizer.listen(source, timeout=remaining, phrase_time_limit=10)
                            logger.info("Capture finished after %.2fs (%.2fs since readiness)",
                                        time.monotonic() - capture_started, time.monotonic() - ready_at)
                            break
                        except sr.WaitTimeoutError:
                            remaining = deadline - time.monotonic()
                            logger.info("SpeechRecognition timed out after %.2fs; %.2fs remain",
                                        time.monotonic() - capture_started, max(0.0, remaining))
                            if not retry_unknown or remaining <= 0:
                                return ListenResult('timeout')
                            # A device may return buffers faster than real time;
                            # don't let an early library timeout shorten the window.
                            time.sleep(min(0.05, remaining))
                finally:
                    if on_listening:
                        on_listening(False)
            recognition_started = time.monotonic()
            if getattr(audio, 'frame_data', None) == b'':
                logger.info("Capture was empty; skipping transcription")
                text = ''
            else:
                try:
                    text = recognizer.recognize_google(audio).strip().lower()
                except sr.UnknownValueError:
                    text = ''
                except sr.RequestError as exc:
                    logger.warning("Speech recognition request failed (%s) after %.2fs",
                                   type(exc).__name__, time.monotonic() - recognition_started)
                    return ListenResult('error')
            logger.info("Speech recognition %s after %.2fs (%.2fs since readiness)",
                        "returned text" if text else "did not understand audio",
                        time.monotonic() - recognition_started, time.monotonic() - ready_at)
            if text:
                return ListenResult('ok', text)
            if not retry_unknown:
                return ListenResult('unknown')
            # Reopen the microphone only after recognition; retain both the
            # original deadline and the calibrated dynamic energy threshold.
            remaining = deadline - time.monotonic()
            logger.info("Retrying unrecognized follow-up audio within the original deadline")
            if remaining > 0:
                time.sleep(min(0.05, remaining))
    except Exception as exc:
        logger.error("Command capture failed (%s)", type(exc).__name__)
        return ListenResult('error')


def listen_for_command():
    """Alias for recognize_command() to match the function call in main.py"""
    return recognize_command()

def shutdown_audio_stream(audio_stream):
    """Release resources after the audio worker has stopped using them."""
    global wakeword_detector
    try:
        if audio_stream is not None:
            audio_stream.close()
    finally:
        wakeword_detector = None
        logger.info("Audio stream shutdown complete")


def stop_audio_worker(audio_thread, audio_stream, stop_event):
    """Wait for the worker to finish using audio and release its resources.

    External calls may block; do not tear down resources while the worker uses them.
    """
    stop_event.set()
    if audio_thread is None or audio_thread.ident is None:
        if audio_stream is not None:
            shutdown_audio_stream(audio_stream)
        return
    while audio_thread.is_alive():
        audio_thread.join(timeout=5.0)
        if audio_thread.is_alive():
            logger.warning("Waiting for the active voice interaction to finish")
    # Join even an already-finished worker before continuing with teardown.
    audio_thread.join()


def listen_for_command_fast():
    """Faster command recognition for wake word responses"""
    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 300
    recognizer.dynamic_energy_threshold = True
    recognizer.pause_threshold = 1.0
    
    mic = sr.Microphone()
    with mic as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.3)
        print("Quick listening...")
        audio = recognizer.listen(source, timeout=4, phrase_time_limit=8)
    try:
        command = recognizer.recognize_google(audio).lower()
        print("Recognized:", command)
        return command
    except sr.UnknownValueError:
        print("Could not understand audio")
        return None
    except sr.RequestError as e:
        print(f"Could not request results: {e}")
        return None

