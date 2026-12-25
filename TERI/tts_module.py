# tts_module.py
import time
from gtts import gTTS
import pygame
import os
import logging

logger = logging.getLogger('Teri.TTS')

pygame.mixer.init()
speaking_channel = None

# Callback system for mouth animation
speech_callbacks = {
    'on_start': None,
    'on_end': None
}

def set_speech_callbacks(on_start=None, on_end=None):
    """Set callbacks for speech start and end events"""
    global speech_callbacks
    if on_start:
        speech_callbacks['on_start'] = on_start
    if on_end:
        speech_callbacks['on_end'] = on_end

def speak(text):
    """Speak text with mouth animation callbacks"""
    global speaking_channel
    
    # Stop any currently playing speech
    if speaking_channel is not None and speaking_channel.get_busy():
        speaking_channel.stop()
    
    time.sleep(0.1)
    
    temp_mp3 = "/tmp/tts.mp3"
    try:
        # Generate TTS
        tts = gTTS(text=text, lang='en', slow=False)
        tts.save(temp_mp3)
        
        # Load sound
        sound = pygame.mixer.Sound(temp_mp3)
        
        # Get actual duration from the sound file
        duration = sound.get_length()
        logger.info(f"Speaking: '{text}' (duration: {duration:.2f}s)")
        
        # Trigger start callback
        if speech_callbacks['on_start']:
            speech_callbacks['on_start'](duration)
        
        # Play sound
        speaking_channel = sound.play()
        
        # Wait for speech to complete
        while speaking_channel.get_busy():
            time.sleep(0.05)
        
        # Trigger end callback
        if speech_callbacks['on_end']:
            speech_callbacks['on_end']()
            
    except Exception as e:
        logger.error(f"Error generating TTS: {e}")
        # Ensure callbacks are called even on error
        if speech_callbacks['on_end']:
            speech_callbacks['on_end']()
    
    time.sleep(0.1)

def speak_async(text):
    """Speak text asynchronously (non-blocking)"""
    import threading
    thread = threading.Thread(target=speak, args=(text,))
    thread.daemon = True
    thread.start()
    return thread
