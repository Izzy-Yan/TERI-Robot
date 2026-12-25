"""
Vision Subscriber - Brain side
Receives vision events from vision_coral.py via ZeroMQ
Non-blocking, thread-safe
"""

import zmq
import threading
import time
import logging
from datetime import datetime
from collections import deque

logger = logging.getLogger('Teri.Vision')

class VisionSubscriber:
    """Subscribes to vision events from separate process"""
    
    def __init__(self, port=5555):
        self.port = port
        self.context = None
        self.socket = None
        self.running = False
        self.thread = None
        
        # Latest vision data (thread-safe access)
        self.latest_faces = []
        self.latest_objects = []
        self.last_heartbeat = 0
        self.fps = 0
        self.lock = threading.Lock()
        
        # Event history (last N events)
        self.face_history = deque(maxlen=10)
        self.object_history = deque(maxlen=20)
        
        # Callbacks
        self.callbacks = {
            'on_face_detected': [],
            'on_object_detected': [],
            'on_vision_lost': []
        }
    
    def start(self):
        """Start subscriber thread"""
        if self.running:
            logger.warning("Vision subscriber already running")
            return
        
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        logger.info(f"Vision subscriber started on port {self.port}")
    
    def stop(self):
        """Stop subscriber thread"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)
        if self.socket:
            self.socket.close()
        if self.context:
            self.context.term()
        logger.info("Vision subscriber stopped")
    
    def _run(self):
        """Background thread to receive vision messages"""
        try:
            # Connect to vision process
            self.context = zmq.Context()
            self.socket = self.context.socket(zmq.SUB)
            self.socket.connect(f"tcp://127.0.0.1:{self.port}")
            self.socket.setsockopt_string(zmq.SUBSCRIBE, "")
            
            # Non-blocking mode
            self.socket.setsockopt(zmq.RCVTIMEO, 100)
            
            logger.info("Connected to vision process")
            
            while self.running:
                try:
                    message = self.socket.recv_json()
                    self._process_message(message)
                    
                except zmq.Again:
                    if time.time() - self.last_heartbeat > 5.0 and self.last_heartbeat > 0:
                        logger.warning("Vision heartbeat lost")
                        self._trigger_callbacks('on_vision_lost')
                    
                except Exception as e:
                    logger.error(f"Error receiving vision message: {e}")
                    time.sleep(0.1)
        
        except Exception as e:
            logger.error(f"Vision subscriber thread error: {e}")
    
    def _process_message(self, message):
        """Process incoming vision message"""
        msg_type = message.get("type")
        
        if msg_type == "heartbeat":
            with self.lock:
                self.last_heartbeat = message.get("timestamp", 0)
                self.fps = message.get("fps", 0)
        
        elif msg_type == "faces":
            faces = message.get("faces", [])
            with self.lock:
                self.latest_faces = faces
                self.face_history.append({
                    "timestamp": message.get("ti
