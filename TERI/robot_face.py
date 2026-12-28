"""Lightweight procedural face and independent, normalized gaze controls."""
import math
import random
import threading
import time

EXPRESSIONS = ("neutral", "curious", "smirking", "eye-roll")
EYE_ROLL_SECONDS = 1.8


def preview_expression(elapsed, duration=4.0):
    """Choose a looping expression for the standalone preview."""
    return EXPRESSIONS[int(max(0, elapsed) // duration) % len(EXPRESSIONS)]


def clamp_gaze(x, y):
    """Constrain a gaze vector to the unit disk; reject non-finite inputs."""
    x, y = float(x), float(y)
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Gaze coordinates must be finite")
    length = math.hypot(x, y)
    if length > 1:
        x, y = x / length, y / length
    return x, y


class FaceAnimator:
    """Animation state. set_gaze is safe to call from a tracking worker later.

    Coordinates are normalized: (-1, -1) is up/left, (1, 1) down/right.
    Each eye may be set independently; clear_gaze restores idle motion.
    """
    def __init__(self, rng=None, now=None):
        self._rng = rng or random.Random()
        self._lock = threading.Lock()
        self._override = [None, None]
        self._expression = "neutral"
        self._expression_started = now if now is not None else time.monotonic()
        self._idle = (0.0, 0.0)
        self._current = [(0.0, 0.0), (0.0, 0.0)]
        now = time.monotonic() if now is None else now
        self._last = now
        self._next_idle = now + self._rng.uniform(1.0, 3.0)
        self._next_blink = now + self._rng.uniform(2.5, 5.0)
        self._blink_start = None

    def set_gaze(self, x, y, eye="both"):
        value = clamp_gaze(x, y)
        if eye not in ("left", "right", "both"):
            raise ValueError("eye must be 'left', 'right', or 'both'")
        with self._lock:
            for i in ((0, 1) if eye == "both" else (0,) if eye == "left" else (1,)):
                self._override[i] = value

    def clear_gaze(self, eye="both"):
        if eye not in ("left", "right", "both"):
            raise ValueError("eye must be 'left', 'right', or 'both'")
        with self._lock:
            for i in ((0, 1) if eye == "both" else (0,) if eye == "left" else (1,)):
                self._override[i] = None

    def set_expression(self, expression, now=None):
        """Set a named expression; eye-roll runs once then yields to gaze control.

        Calls from conversation or tracking workers do not access Pygame.
        Setting the current expression again does not restart its animation.
        """
        if expression not in EXPRESSIONS:
            raise ValueError("Unknown expression: " + str(expression))
        with self._lock:
            if expression != self._expression:
                self._expression = expression
                self._expression_started = time.monotonic() if now is None else now

    def get_expression(self):
        with self._lock:
            return self._expression

    def update(self, now=None):
        """Return left gaze, right gaze, and eyelid openness (0 to 1)."""
        now = time.monotonic() if now is None else now
        dt = max(0.0, min(now - self._last, 0.2))
        self._last = now
        if now >= self._next_idle:
            self._idle = (self._rng.uniform(-0.25, 0.25), self._rng.uniform(-0.18, 0.18))
            self._next_idle = now + self._rng.uniform(1.5, 4.0)
        with self._lock:
            targets = [value if value is not None else self._idle for value in self._override]
            expression, started = self._expression, self._expression_started
        # A brief, smooth arc takes precedence over gaze during the gesture only;
        # stored independent targets are restored afterwards.
        phase = (now - started) / EYE_ROLL_SECONDS
        if expression == "eye-roll" and 0 <= phase < 1:
            arc = math.sin(math.pi * phase)
            roll = (-0.55 * math.sin(2 * math.pi * phase) * arc, -0.88 * arc)
            targets = [roll, roll]
        blend = 1.0 - math.exp(-7.0 * dt)
        self._current = [clamp_gaze(x + (tx - x) * blend, y + (ty - y) * blend)
                         for (x, y), (tx, ty) in zip(self._current, targets)]
        if self._blink_start is None and now >= self._next_blink:
            self._blink_start = now
        openness = 1.0
        if self._blink_start is not None:
            phase = (now - self._blink_start) / 0.20
            if phase >= 1:
                self._blink_start = None
                self._next_blink = now + self._rng.uniform(3.0, 7.0)
            else:
                openness = max(0.04, abs(2 * phase - 1))
        return self._current[0], self._current[1], openness


def face_layout(width, height):
    """Return an aspect-preserving logical face viewport."""
    scale = min(width / 1000.0, height / 600.0)
    return (width - 1000 * scale) / 2, (height - 600 * scale) / 2, scale


def pupil_offset(gaze, rx, ry, radius):
    """Keep the entire circular pupil safely inside its elliptical eye."""
    x, y = clamp_gaze(*gaze)
    return x * max(0, rx - radius) * 0.70, y * max(0, ry - radius) * 0.70


def draw_face(surface, animator, mouth_open=False, brightness=1.0, now=None):
    """Draw directly to a Pygame surface; no image or per-frame full-screen buffer."""
    import pygame
    width, height = surface.get_size()
    ox, oy, scale = face_layout(width, height)
    if scale <= 0:
        return
    brightness = max(0.0, min(1.0, brightness))
    def color(rgb):
        return tuple(int(v * brightness) for v in rgb)
    def rect(x, y, w, h):
        return pygame.Rect(round(ox + x * scale), round(oy + y * scale),
                           max(1, round(w * scale)), max(1, round(h * scale)))
    def point(x, y):
        return (round(ox + x * scale), round(oy + y * scale))
    def line_width(value):
        return max(1, round(value * scale))

    surface.fill(color((3, 11, 18)))
    left, right, openness = animator.update(now)
    expression = animator.get_expression()
    # Flat, nested strokes suggest a glow without blur, layers, or large buffers.
    pygame.draw.rect(surface, color((8, 29, 38)), rect(166, 80, 668, 426),
                     line_width(8), border_radius=line_width(100))
    pygame.draw.rect(surface, color((23, 63, 73)), rect(172, 86, 656, 414),
                     line_width(2), border_radius=line_width(95))

    # Raised/angled brows provide expression even when the mouth is speaking.
    brows = {
        "neutral": (((300, 139), (350, 130), (400, 139)),
                    ((600, 139), (650, 130), (700, 139))),
        "curious": (((300, 139), (350, 130), (400, 137)),
                    ((600, 127), (650, 110), (700, 117))),
        "smirking": (((300, 140), (350, 134), (400, 140)),
                     ((600, 133), (650, 119), (700, 125))),
        "eye-roll": (((300, 137), (350, 128), (400, 132)),
                     ((600, 132), (650, 121), (700, 128))),
    }
    for brow in brows[expression]:
        points = [point(*p) for p in brow]
        pygame.draw.lines(surface, color((13, 67, 80)), False, points, line_width(13))
        pygame.draw.lines(surface, color((94, 196, 211)), False, points, line_width(5))

    for cx, gaze in ((350, left), (650, right)):
        eye_h = max(8, 210 * openness)
        eye_y = 260 - eye_h / 2
        pygame.draw.ellipse(surface, color((9, 48, 59)), rect(cx - 72, eye_y - 11, 144, eye_h + 22))
        pygame.draw.ellipse(surface, color((30, 105, 119)), rect(cx - 66, eye_y - 5, 132, eye_h + 10))
        pygame.draw.ellipse(surface, color((137, 224, 237)), rect(cx - 60, eye_y, 120, eye_h))
        # Pupils disappear behind the lids during a blink, never protruding.
        if openness > 0.90:
            dx, dy = pupil_offset(gaze, 60, 105, 24)
            px, py = cx + dx, 260 + dy
            pygame.draw.circle(surface, color((7, 42, 52)), point(px, py), line_width(24))
            pygame.draw.circle(surface, color((206, 251, 252)), point(px - 7, py - 8), line_width(5))
    if mouth_open:
        # The audio gate always wins over a closed expression mouth.
        pygame.draw.ellipse(surface, color((24, 81, 95)), rect(410, 394, 180, 62))
        pygame.draw.ellipse(surface, color((42, 141, 155)), rect(416, 399, 168, 52))
        pygame.draw.ellipse(surface, color((139, 228, 237)), rect(425, 402, 150, 37))
    else:
        mouth = ((431, 418), (457, 426), (491, 429), (528, 425), (569, 412)) if expression == "smirking" else (
            (431, 422), (465, 425), (500, 426), (535, 425), (569, 422))
        points = [point(*p) for p in mouth]
        pygame.draw.lines(surface, color((13, 67, 80)), False, points, line_width(17))
        pygame.draw.lines(surface, color((139, 228, 237)), False, points, line_width(7))


# Shared by either entry point and any future tracking integration.
face_animator = FaceAnimator()
