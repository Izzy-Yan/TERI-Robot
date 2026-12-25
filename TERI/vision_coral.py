#!/usr/bin/env python3.9
"""
Vision Process with Google Coral USB Accelerator
Python 3.9 ONLY - runs independently from main TERI brain
Publishes vision events via ZeroMQ
"""

import zmq
import json
import time
import cv2
import numpy as np
import subprocess
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - Vision - %(levelname)s - %(message)s'
)
logger = logging.getLogger('Vision')

class CameraStream:
    """Manages libcamera-vid stream"""
    def __init__(self):
        self.proc = None
        self.buffer = bytearray()
        self.current_frame = None
        
    def start(self):
        """Start camera process"""
        cmd = [
            "libcamera-vid", "-t", "0", "--nopreview",
            "-o", "-", "--codec", "mjpeg",
            "--width", "640", "--height", "480",
            "--framerate", "30"
        ]
        
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=10**8
        )
        logger.info("Camera stream started")
    
    def read_frame(self):
        """Read one frame from camera"""
        while True:
            chunk = self.proc.stdout.read(1024)
            if not chunk:
                return None
            
            self.buffer.extend(chunk)
            pos = self.buffer.find(b'\xff\xd9')
            
            if pos != -1:
                frame_data = self.buffer[:pos+2]
                self.buffer = self.buffer[pos+2:]
                
                frame = cv2.imdecode(
                    np.frombuffer(frame_data, dtype=np.uint8),
                    cv2.IMREAD_COLOR
                )
                
                if frame is not None:
                    self.current_frame = frame
                    return frame
    
    def stop(self):
        """Stop camera process"""
        if self.proc:
            self.proc.terminate()
        logger.info("Camera stream stopped")

class VisionPublisher:
    """Publishes vision events via ZeroMQ"""
    def __init__(self, port=5555):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.bind(f"tcp://127.0.0.1:{port}")
        logger.info(f"Vision publisher bound to port {port}")
        
        # Give subscribers time to connect
        time.sleep(1)
    
    def publish(self, message):
        """Send message to brain"""
        try:
            self.socket.send_json(message)
        except Exception as e:
            logger.error(f"Error publishing message: {e}")
    
    def close(self):
        """Clean up"""
        self.socket.close()
        self.context.term()

def main():
    """Main vision loop"""
    logger.info("Starting vision process (Python 3.9)")
    
    # Initialize components
    camera = CameraStream()
    publisher = VisionPublisher()
    
    # Start camera
    camera.start()
    
    # Performance tracking
    frame_count = 0
    last_fps_time = time.time()
    fps = 0
    
    try:
        logger.info("Vision loop started")
        
        while True:
            # Read frame
            frame = camera.read_frame()
            if frame is None:
                time.sleep(0.01)
                continue
            
            current_time = time.time()
            
            # Publish heartbeat
            message = {
                "type": "heartbeat",
                "timestamp": current_time,
                "fps": fps,
                "frame_shape": list(frame.shape)
            }
            publisher.publish(message)
            
            # FPS calculation
            frame_count += 1
            if current_time - last_fps_time >= 1.0:
                fps = frame_count / (current_time - last_fps_time)
                frame_count = 0
                last_fps_time = current_time
                logger.info(f"Vision FPS: {fps:.1f}")
            
            # Small sleep to prevent CPU spinning
            time.sleep(0.03)
    
    except KeyboardInterrupt:
        logger.info("Vision process interrupted")
    except Exception as e:
        logger.error(f"Vision process error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        camera.stop()
        publisher.close()
        logger.info("Vision process terminated")

if __name__ == "__main__":
    main()
