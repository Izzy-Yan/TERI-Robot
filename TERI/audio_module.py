# audio_module.py
import time
import audioop
import os
from pathlib import Path
import logging

import numpy as np
import pyaudio
import speech_recognition as sr

logger = logging.getLogger('Teri.Audio')

# openWakeWord expects mono, 16-bit PCM at 16 kHz, in 80 ms frames.
SAMPLE_RATE = 16000
FRAME_LENGTH = 1280
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "hey_teri.onnx"

wakeword_model = None
wakeword_threshold = 0.5


def init_wakeword():
    """Load the configured model once; fail clearly if it is unavailable."""
    global wakeword_model, wakeword_threshold
    if wakeword_model is not None:
        return wakeword_model
    model_path = Path(os.environ.get("TERI_WAKEWORD_MODEL", str(DEFAULT_MODEL_PATH))).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Wake-word model not found: {model_path}. Set TERI_WAKEWORD_MODEL "
            "to an openWakeWord .onnx model; see README.md."
        )
    if model_path.suffix.lower() != ".onnx":
        raise ValueError("TERI_WAKEWORD_MODEL must point to an ONNX model (.onnx)")
    wakeword_threshold = float(os.environ.get("TERI_WAKEWORD_THRESHOLD", "0.5"))
    if not 0.0 < wakeword_threshold <= 1.0:
        raise ValueError("TERI_WAKEWORD_THRESHOLD must be greater than 0 and at most 1")
    from openwakeword.model import Model
    wakeword_model = Model(wakeword_models=[str(model_path)], inference_framework="onnx")
    logger.info("Loaded openWakeWord model: %s", model_path)
    return wakeword_model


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
    """Create the wake-word model and microphone stream."""
    init_wakeword()
    return WakeWordStream()


def wakeword_detected(audio_stream):
    """Read one microphone frame and return whether its score crosses threshold."""
    pcm = audio_stream.read(FRAME_LENGTH, exception_on_overflow=False)
    predictions = wakeword_model.predict(np.frombuffer(pcm, dtype=np.int16))
    return any(float(score) >= wakeword_threshold for score in predictions.values())


def reset_wakeword():
    """Discard pre-command audio and prediction history after an interaction."""
    if wakeword_model is not None:
        wakeword_model.reset()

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
            
        try:
            data = source.stream.read(buffer_size, exception_on_overflow=False)
        except Exception as e:
            logger.error(f"Error reading audio stream: {e}")
            continue
        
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
            
            logger.info("Listening for command... Please speak after a brief pause.")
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

def listen_for_command():
    """Alias for recognize_command() to match the function call in main.py"""
    return recognize_command()

def shutdown_audio_stream(audio_stream):
    """Release resources after the audio worker has stopped using them."""
    global wakeword_model
    try:
        if audio_stream is not None:
            audio_stream.close()
    finally:
        wakeword_model = None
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

