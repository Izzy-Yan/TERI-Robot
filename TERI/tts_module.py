# tts_module.py
import logging
import threading
import time

from gtts import gTTS
import pygame

from speech_animation import mouth_open, mouth_timeline

logger = logging.getLogger('Teri.TTS')
pygame.mixer.init()
speaking_channel = None
speech_callbacks = {'on_start': None, 'on_end': None}
# Serialize synthesis and playback, including the shared temporary file. This
# also prevents one caller's cleanup from closing another caller's mouth.
_speech_lock = threading.Lock()
_animation_lock = threading.Lock()
_animation = None


def set_speech_callbacks(on_start=None, on_end=None):
    """Set callbacks for speech start and end events."""
    if on_start:
        speech_callbacks['on_start'] = on_start
    if on_end:
        speech_callbacks['on_end'] = on_end


def is_mouth_open():
    """Return the pose at the current playback position; safe for the UI thread."""
    with _animation_lock:
        animation = _animation
        if animation is None:
            return False
        channel, started, timeline = animation
        return channel.get_busy() and mouth_open(timeline, time.monotonic() - started)


def speak(text):
    """Generate and play speech, with animation based on its decoded samples."""
    global speaking_channel, _animation
    with _speech_lock:
        try:
            temp_mp3 = "/tmp/tts.mp3"
            gTTS(text=text, lang='en', slow=False).save(temp_mp3)
            sound = pygame.mixer.Sound(temp_mp3)
            duration = sound.get_length()
            logger.info("Speaking: '%s' (duration: %.2fs)", text, duration)
            try:
                timeline = mouth_timeline(sound.get_raw(), *pygame.mixer.get_init())
            except Exception:
                # Playback remains available if sample analysis is unsupported.
                logger.exception("Could not analyze speech for mouth animation")
                timeline = []
            speaking_channel = sound.play()
            started = time.monotonic()
            if speaking_channel is None:
                logger.warning("No mixer channel available for speech")
                return
            with _animation_lock:
                _animation = (speaking_channel, started, timeline)
            if speech_callbacks['on_start']:
                try:
                    speech_callbacks['on_start'](duration)
                except Exception:
                    logger.exception("Error in speech start callback")
            while speaking_channel.get_busy():
                time.sleep(0.02)
        except Exception:
            logger.exception("Error generating or playing TTS")
        finally:
            with _animation_lock:
                _animation = None
            speaking_channel = None
            if speech_callbacks['on_end']:
                try:
                    speech_callbacks['on_end']()
                except Exception:
                    logger.exception("Error in speech end callback")


def speak_async(text):
    """Speak text asynchronously (non-blocking)."""
    thread = threading.Thread(target=speak, args=(text,), daemon=True)
    thread.start()
    return thread
