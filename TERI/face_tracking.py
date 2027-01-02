"""Low-rate face detection on the existing shared camera, without recognition."""
import logging
import math
import os
import threading
import time

from robot_face import clamp_gaze

logger = logging.getLogger('Teri.Tracking')


def map_position(x, y, width, height, rotation=0, mirror=True, flip_vertical=False):
    """Map raw frame coordinates to screen gaze; rotate clockwise, then flip."""
    if width <= 0 or height <= 0 or rotation not in (0, 90, 180, 270):
        raise ValueError('Invalid frame size or rotation')
    x, y = 2 * x / width - 1, 2 * y / height - 1
    if rotation == 90:
        x, y = -y, x
    elif rotation == 180:
        x, y = -x, -y
    elif rotation == 270:
        x, y = y, -x
    if mirror:
        x = -x
    if flip_vertical:
        y = -y
    return clamp_gaze(x, y)


class GazeTracker:
    """Time-based smoothing and release after a short detection gap."""
    def __init__(self, animator, timeout=1.0, smoothing=0.35):
        self.animator = animator
        self.timeout = timeout
        self.smoothing = smoothing
        self.last_seen = None
        self.last_update = None
        self.gaze = (0.0, 0.0)
        self.active = False

    def update(self, target, now):
        if target is not None:
            dt = 0 if self.last_update is None else max(0, now - self.last_update)
            blend = 1 - math.exp(-dt / self.smoothing)
            self.gaze = clamp_gaze(*(a + (b - a) * blend for a, b in zip(self.gaze, target)))
            self.last_seen = now
            self.active = True
            self.animator.set_tracking_gaze(self.gaze)
        elif self.active and now - self.last_seen >= self.timeout:
            self.animator.set_tracking_gaze(None)
            self.gaze = (0.0, 0.0)
            self.active = False
        self.last_update = now


def _flag(name, default):
    value = os.getenv(name, default).lower()
    if value not in ('0', '1', 'true', 'false'):
        raise ValueError(f'{name} must be 0 or 1')
    return value in ('1', 'true')


def _run(animator, stop):
    tracker = GazeTracker(animator)
    try:
        import cv2
        from shared_camera import capture_shared_frame_with_timestamp
        rotation = int(os.getenv('TERI_CAMERA_ROTATION', '0'))
        mirror = _flag('TERI_CAMERA_MIRROR', '1')
        flip_vertical = _flag('TERI_CAMERA_FLIP_VERTICAL', '0')
        map_position(0, 0, 1, 1, rotation, mirror, flip_vertical)
        cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml'))
        if cascade.empty():
            raise RuntimeError('OpenCV face cascade could not be loaded')
        last_frame_time = None
        while not stop.is_set():
            now = time.monotonic()
            frame, frame_time = capture_shared_frame_with_timestamp()
            target = None
            if frame is not None and frame_time is not None and now - frame_time < 1.0 and frame_time != last_frame_time:
                last_frame_time = frame_time
                height, width = frame.shape[:2]
                small = cv2.resize(frame, (320, max(1, round(height * 320 / width))))
                if rotation:
                    small = cv2.rotate(small, {90: cv2.ROTATE_90_CLOCKWISE,
                                               180: cv2.ROTATE_180,
                                               270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rotation])
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30))
                if len(faces):
                    x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
                    target = map_position(x + w / 2, y + h / 2, small.shape[1], small.shape[0], 0, mirror, flip_vertical)
            tracker.update(target, now)
            stop.wait(0.2)
    except Exception:
        logger.exception('Face tracking stopped; idle gaze remains available')
    finally:
        animator.set_tracking_gaze(None)


_thread = None
_stop = None


def start_face_tracking(animator):
    global _thread, _stop
    if not _flag('TERI_FACE_TRACKING', '1'):
        return
    if _thread is not None and _thread.is_alive():
        return
    _stop = threading.Event()
    _thread = threading.Thread(target=_run, args=(animator, _stop), daemon=True, name='face-tracking')
    _thread.start()


def stop_face_tracking():
    global _thread, _stop
    if _stop is not None:
        _stop.set()
    if _thread is not None:
        _thread.join()
    _thread = _stop = None
