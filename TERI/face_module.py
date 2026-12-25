# face_module.py
import os
import time
import pickle
import numpy as np
import cv2
import face_recognition
from datetime import datetime
from shared_camera import capture_shared_frame  # FIXED: Import from shared_camera instead of common
import threading
import logging

logger = logging.getLogger('Teri.Face')

FILENAME = "/home/Izzy/face_encodings.pkl"

# Recognition state tracking
current_recognition = {
    "name": None,
    "location": None,
    "timestamp": datetime.now().timestamp()
}
recognition_lock = threading.Lock()

def update_recognition_state(name=None, location=None):
    """Update the current recognition state"""
    global current_recognition
    with recognition_lock:
        current_recognition["name"] = name
        current_recognition["location"] = location
        current_recognition["timestamp"] = datetime.now().timestamp()

def get_current_recognition():
    """Get copy of current recognition state"""
    with recognition_lock:
        return current_recognition.copy()

def collect_consistent_face_encoding(sample_count=3, delay=0.3):
    """Collect multiple face encodings and average them for consistency"""
    encodings = []
    attempts = 0
    max_attempts = 10
    
    logger.info(f"Collecting {sample_count} face samples...")
    
    while len(encodings) < sample_count and attempts < max_attempts:
        try:
            frame = capture_shared_frame()
            if frame is None:
                logger.warning("No frame available from camera")
                time.sleep(delay)
                attempts += 1
                continue
            
            # Convert to RGB for face_recognition
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Find face locations
            face_locations = face_recognition.face_locations(rgb_frame)
            
            if face_locations:
                # Get face encodings
                face_encs = face_recognition.face_encodings(rgb_frame, face_locations)
                if face_encs:
                    encodings.append(face_encs[0])
                    logger.info(f"Captured encoding {len(encodings)}/{sample_count}")
            else:
                logger.warning("No face detected in frame")
                
        except Exception as e:
            logger.error(f"Error capturing frame: {e}")
            
        attempts += 1
        time.sleep(delay)
    
    if len(encodings) == 0:
        logger.error("Failed to capture any face encodings")
        return None
    
    # Average the encodings
    avg_encoding = np.mean(encodings, axis=0)
    logger.info(f"Averaged {len(encodings)} encodings")
    return avg_encoding

def load_known_faces():
    """Load known face encodings from file"""
    try:
        with open(FILENAME, "rb") as f:
            known_faces = pickle.load(f)
        logger.info(f"Loaded {len(known_faces['names'])} known faces")
        return known_faces
    except FileNotFoundError:
        logger.info("No face encoding file found. Starting fresh.")
        return {"encodings": [], "names": []}
    except Exception as e:
        logger.error(f"Error loading known faces: {e}")
        return {"encodings": [], "names": []}

def save_known_faces(known_faces):
    """Save known face encodings to file"""
    try:
        with open(FILENAME, "wb") as f:
            pickle.dump(known_faces, f)
        logger.info(f"Saved {len(known_faces['names'])} known faces")
    except Exception as e:
        logger.error(f"Error saving known faces: {e}")

def update_known_face(known_faces, index, new_encoding):
    """Update existing face encoding by averaging with new sample"""
    try:
        known_faces["encodings"][index] = np.mean(
            [known_faces["encodings"][index], new_encoding], 
            axis=0
        )
        save_known_faces(known_faces)
        logger.info(f"Updated encoding for {known_faces['names'][index]}")
    except Exception as e:
        logger.error(f"Error updating known face: {e}")

def handle_face_recognition(speak, recognize_command):
    """Main face recognition handler - speak parameter is passed from commands.py"""
    logger.info("Starting face recognition...")
    
    # Import state from main if needed for thinking indicator
    try:
        from main import state
        state.is_thinking = True
    except:
        pass
    
    # Load known faces
    known_faces = load_known_faces()
    
    # Collect new face encoding
    new_encoding = collect_consistent_face_encoding()
    
    try:
        from main import state
        state.is_thinking = False
    except:
        pass
    
    if new_encoding is None:
        update_recognition_state()
        speak("I don't see any face right now. Please make sure you're in front of the camera.")
        return
    
    # Get current frame for face location
    frame = capture_shared_frame()
    face_locations = []
    if frame is not None:
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_frame)
        except Exception as e:
            logger.error(f"Error getting face locations: {e}")
    
    # Check against known faces
    if known_faces["encodings"]:
        try:
            distances = face_recognition.face_distance(known_faces["encodings"], new_encoding)
            min_distance = np.min(distances)
            logger.info(f"Minimum face distance: {min_distance:.3f}")
            
            # Recognition threshold
            if min_distance < 0.5:
                index = np.argmin(distances)
                recognized_name = known_faces["names"][index]
                location = face_locations[0] if face_locations else None
                
                update_recognition_state(recognized_name, location)
                speak(f"I recognize you as {recognized_name}. Nice to see you!")
                
                # Update the encoding with new sample
                update_known_face(known_faces, index, new_encoding)
                return
        except Exception as e:
            logger.error(f"Error comparing faces: {e}")
    
    # New face enrollment
    logger.info("Unknown face detected, starting enrollment")
    update_recognition_state()
    
    speak("I don't recognize this face. What is your name?")
    
    # Show listening indicator
    try:
        from main import state
        state.is_listening = True
    except:
        pass
    
    time.sleep(0.5)  # Small delay after speaking before listening
    new_name = recognize_command(timeout=8)
    
    # Clear listening indicator
    try:
        from main import state
        state.is_listening = False
    except:
        pass
    
    if new_name and new_name.strip():
        new_name = new_name.strip()
        speak(f"Should I remember you as {new_name}? Please say yes or no.")
        
        # Show listening indicator
        try:
            from main import state
            state.is_listening = True
        except:
            pass
        
        time.sleep(0.5)  # Small delay after speaking before listening
        confirmation = recognize_command(timeout=5)
        
        # Clear listening indicator
        try:
            from main import state
            state.is_listening = False
        except:
            pass
        
        if confirmation and any(word in confirmation.lower() for word in ["yes", "yeah", "yep", "correct", "sure"]):
            known_faces["encodings"].append(new_encoding)
            known_faces["names"].append(new_name)
            save_known_faces(known_faces)
            
            location = face_locations[0] if face_locations else None
            update_recognition_state(new_name, location)
            
            speak(f"Got it. I will remember you as {new_name}.")
            logger.info(f"Enrolled new face: {new_name}")
        else:
            speak("Okay, I won't save this face now.")
            logger.info("Face enrollment cancelled by user")
    else:
        speak("I didn't catch your name. Let's try again later.")
        logger.warning("Failed to get name during face enrollment")
