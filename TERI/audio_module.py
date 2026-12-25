# audio_module.py
import time
import struct
import audioop
import pyaudio
import pygame
import speech_recognition as sr
import subprocess
import logging

logger = logging.getLogger('Teri.Audio')

try:
    import pvporcupine
    WAKE_WORD_PATH = "/home/Izzy/Hey-Teri/Hey-Teri_en_raspberry-pi_v3_0_0.ppn"
    porcupine = pvporcupine.create(
        access_key="Mh37pu2XZYtcIbw+Dk6mRdHJV7KFqeNgodm2IkxE2e8cKwZQu+R5Uw==",
        keyword_paths=[WAKE_WORD_PATH]
    )
except IOError as e:
    logger.error(f"Error initializing Porcupine: {e}")
    raise SystemExit(e)

pa = pyaudio.PyAudio()

# Flag for graceful shutdown
shutdown_flag = False

def get_audio_stream():
    """Create and return audio stream for wake word detection"""
    return pa.open(
        rate=porcupine.sample_rate,
        channels=1,
        format=pyaudio.paInt16,
        input=True,
        frames_per_buffer=porcupine.frame_length
    )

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
            
        # Handle pygame events to prevent UI freezing
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit
        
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
    """Gracefully shutdown audio stream"""
    global shutdown_flag
    shutdown_flag = True
    
    try:
        if audio_stream is not None:
            if audio_stream.is_active():
                audio_stream.stop_stream()
            audio_stream.close()
        
        # Small delay to ensure stream is closed
        time.sleep(0.2)
        
        pa.terminate()
        porcupine.delete()
        logger.info("Audio stream shutdown complete")
    except Exception as e:
        logger.error(f"Error during audio shutdown: {e}")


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

