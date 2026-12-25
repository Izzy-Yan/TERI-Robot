# place_recognition.py
import cv2
import numpy as np
import pickle
import os
from datetime import datetime
from shared_camera import capture_shared_frame  # FIXED: Import from shared_camera instead of common
import logging

logger = logging.getLogger('Teri.Place')

PLACES_FILE = "/home/Izzy/place_encodings.pkl"

class PlaceRecognizer:
    def __init__(self):
        self.known_places = self.load_places()
        self.current_place = None
        
    def load_places(self):
        """Load known place encodings from file"""
        try:
            with open(PLACES_FILE, "rb") as f:
                places = pickle.load(f)
                logger.info(f"Loaded {len(places.get('names', []))} known places")
                return places
        except FileNotFoundError:
            logger.info("No places file found, starting fresh")
            return {"names": [], "encodings": []}
        except Exception as e:
            logger.error(f"Error loading places: {e}")
            return {"names": [], "encodings": []}
            
    def save_places(self):
        """Save known place encodings to file"""
        try:
            with open(PLACES_FILE, "wb") as f:
                pickle.dump(self.known_places, f)
            logger.info(f"Saved {len(self.known_places['names'])} places")
        except Exception as e:
            logger.error(f"Error saving places: {e}")
            
    def extract_features(self, frame):
        """Lightweight scene features using color + edge histograms"""
        try:
            # Resize for faster processing
            small = cv2.resize(frame, (160, 120))
            
            # Color histogram (HSV space)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist_color = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256])
            hist_color = cv2.normalize(hist_color, hist_color).flatten()
            
            # Edge density
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            hist_edges = cv2.calcHist([edges], [0], None, [4], [0, 256]).flatten()
            
            # Combine features
            features = np.hstack([hist_color, hist_edges])
            return features
        except Exception as e:
            logger.error(f"Error extracting features: {e}")
            return None
        
    def recognize_place(self):
        """Recognize current place from camera feed"""
        frame = capture_shared_frame()
        if frame is None:
            logger.warning("No camera frame available for place recognition")
            return None
            
        current_encoding = self.extract_features(frame)
        if current_encoding is None:
            return None
        
        # Compare to known places
        if self.known_places["encodings"]:
            try:
                distances = [np.linalg.norm(enc - current_encoding) 
                            for enc in self.known_places["encodings"]]
                min_idx = np.argmin(distances)
                min_distance = distances[min_idx]
                
                logger.info(f"Place recognition distance: {min_distance:.3f}")
                
                # Threshold adjustable per environment
                if min_distance < 0.4:
                    self.current_place = self.known_places["names"][min_idx]
                    logger.info(f"Recognized place: {self.current_place}")
                    return self.current_place
            except Exception as e:
                logger.error(f"Error comparing places: {e}")
                
        return None
        
    def learn_place(self, name):
        """Learn a new place from current camera feed"""
        frame = capture_shared_frame()
        if frame is None:
            logger.warning("No camera frame available to learn place")
            return False
            
        encoding = self.extract_features(frame)
        if encoding is None:
            return False
        
        try:
            self.known_places["names"].append(name)
            self.known_places["encodings"].append(encoding)
            self.save_places()
            self.current_place = name
            logger.info(f"Learned new place: {name}")
            return True
        except Exception as e:
            logger.error(f"Error learning place: {e}")
            return False

# Global instance
place_recognizer = PlaceRecognizer()
