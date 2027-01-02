"""Lightweight procedural face and independent, normalized gaze controls."""
import math
import random
import threading
import time
from pathlib import Path

EXPRESSIONS = ("neutral", "curious", "happy", "smirking", "eye-roll")
PREVIEW_EXPRESSIONS = ("neutral", "curious", "smirking", "eye-roll")
EYE_ROLL_SECONDS = 1.8


def preview_expression(elapsed, duration=4.0):
    """Choose a looping expression for the standalone preview."""
    return PREVIEW_EXPRESSIONS[int(max(0, elapsed) // duration) % len(PREVIEW_EXPRESSIONS)]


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
        self._tracking = None
        self._brow_override = [None, None]
        self._brows = [0.0, 0.0]
        self._activity = None
        self._thinking_variant = 0
        self._roll_started = None
        self._previous_expression = "neutral"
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

    def set_tracking_gaze(self, gaze):
        """Set or release the lower-priority shared face tracking target."""
        value = None if gaze is None else clamp_gaze(*gaze)
        with self._lock:
            self._tracking = value

    def set_activity(self, activity):
        """Set a transient listening/thinking state without changing gaze targets."""
        if activity not in (None, 'listening', 'thinking'):
            raise ValueError('Unknown face activity')
        with self._lock:
            if activity == 'thinking' and self._activity != 'thinking':
                self._thinking_variant = (self._thinking_variant + 1) % 3
            self._activity = activity

    def get_activity(self):
        with self._lock:
            return self._activity

    def set_brow(self, amount, eye="both"):
        """Set independent brow lift from -1 (lowered) to 1 (raised)."""
        amount = float(amount)
        if not math.isfinite(amount):
            raise ValueError("Brow lift must be finite")
        if eye not in ("left", "right", "both"):
            raise ValueError("eye must be 'left', 'right', or 'both'")
        with self._lock:
            for i in ((0, 1) if eye == "both" else (0,) if eye == "left" else (1,)):
                self._brow_override[i] = max(-1.0, min(1.0, amount))

    def clear_brow(self, eye="both"):
        """Return one or both brows to the current expression."""
        if eye not in ("left", "right", "both"):
            raise ValueError("eye must be 'left', 'right', or 'both'")
        with self._lock:
            for i in ((0, 1) if eye == "both" else (0,) if eye == "left" else (1,)):
                self._brow_override[i] = None

    def get_brows(self):
        with self._lock:
            return tuple(self._brows)

    def set_expression(self, expression, now=None):
        """Set a named expression; eye-roll runs once then yields to gaze control.

        Calls from conversation or tracking workers do not access Pygame.
        Setting the current expression again does not restart its animation.
        """
        if expression not in EXPRESSIONS:
            raise ValueError("Unknown expression: " + str(expression))
        with self._lock:
            if expression != self._expression:
                self._previous_expression = self._expression
                self._expression = expression
                self._expression_started = time.monotonic() if now is None else now

    def trigger_eye_roll(self, now=None):
        """Start one temporary gesture without replacing the speech expression."""
        with self._lock:
            self._roll_started = time.monotonic() if now is None else now

    def clear_eye_roll(self):
        with self._lock:
            self._roll_started = None

    def get_expression(self):
        with self._lock:
            return self._expression

    def get_mouth_fade(self, now=None):
        """Fade the previous smile toward neutral after speech."""
        now = time.monotonic() if now is None else now
        with self._lock:
            elapsed = max(0.0, now - self._expression_started)
            if (self._expression == "neutral" and self._previous_expression in ("happy", "smirking")
                    and elapsed < 0.35):
                return self._previous_expression, round(255 * (1 - elapsed / 0.35))
        return None

    def update(self, now=None):
        """Return left gaze, right gaze, and eyelid openness (0 to 1)."""
        now = time.monotonic() if now is None else now
        dt = max(0.0, min(now - self._last, 0.2))
        self._last = now
        if now >= self._next_idle:
            self._idle = (self._rng.uniform(-0.25, 0.25), self._rng.uniform(-0.18, 0.18))
            self._next_idle = now + self._rng.uniform(1.5, 4.0)
        with self._lock:
            targets = [value if value is not None else
                       (self._tracking if self._tracking is not None else self._idle)
                       for value in self._override]
            expression, started = self._expression, self._expression_started
            roll_started = self._roll_started
            activity = self._activity
            variant = self._thinking_variant
            if activity == "thinking":
                thinking_gaze = ((-0.18, -0.38), (0.15, -0.33), (0.0, -0.43))[variant]
                targets = [thinking_gaze if value is None else value for value in self._override]
            brow_poses = {"neutral": (0.0, 0.12), "curious": (-0.1, 0.85),
                          "smirking": (-0.15, 0.5), "happy": (0.3, 0.3),
                          "eye-roll": (0.25, 0.65)}
            brow_targets = [value if value is not None else brow_poses[expression][i]
                            for i, value in enumerate(self._brow_override)]
            if activity == "thinking":
                brow_targets = [target + (0.24 if self._brow_override[i] is None else 0)
                                for i, target in enumerate(brow_targets)]
            brow_blend = 1.0 - math.exp(-5.0 * dt)
            self._brows = [value + (target - value) * brow_blend
                           for value, target in zip(self._brows, brow_targets)]
        # A brief, smooth arc takes precedence over gaze during the gesture only;
        # stored independent targets are restored afterwards.
        gesture_started = roll_started if roll_started is not None else (started if expression == "eye-roll" else None)
        phase = (now - gesture_started) / EYE_ROLL_SECONDS if gesture_started is not None else -1
        if 0 <= phase < 1:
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
        if activity == "thinking":
            openness *= 0.88
        return self._current[0], self._current[1], openness


def face_layout(width, height):
    """Return an aspect-preserving logical face viewport."""
    scale = min(width / 1000.0, height / 600.0)
    return (width - 1000 * scale) / 2, (height - 600 * scale) / 2, scale


class FaceArtCache:
    """Load and scale layers once per display size or brightness change."""
    def __init__(self):
        self.key = None
        self.assets = {}
        self.sources = None
        self.eye_work = None

    def prepare(self, pygame, scale, brightness):
        # Pixel dimensions and integer brightness keep the cache stable per frame.
        key = (round(1000 * scale), round(600 * scale), round(brightness * 255))
        if key == self.key:
            return
        art_dir = Path(__file__).with_name("face_art")
        names = ["plate", "socket", "iris", "brow"]
        names += [f"{kind}_{i}" for kind in ("mask", "lid") for i in range(11)]
        names += [f"mouth_{pose}_{state}" for pose in ("neutral", "smirking", "happy")
                  for state in ("open", "closed")]
        if self.sources is None:
            self.sources = {name: pygame.image.load(str(art_dir / (name + ".png")))
                            for name in names}
        assets = {}
        for name in names:
            source = self.sources[name]
            size = (max(1, round(source.get_width() * scale)),
                    max(1, round(source.get_height() * scale)))
            layer = pygame.transform.smoothscale(source, size)
            if not name.startswith("mask_"):
                value = key[2]
                layer.fill((value, value, value, 255), special_flags=pygame.BLEND_RGBA_MULT)
            assets[name] = layer
        # Mirrored masks, lid highlights, and brow retain independent movement.
        for name in ["brow", "socket"] + [f"{kind}_{i}" for kind in ("mask", "lid") for i in range(11)]:
            assets[name + "_right"] = pygame.transform.flip(assets[name], True, False)
        listening_iris = assets["iris"].copy()
        listening_iris.fill(tuple(round(channel * key[2] / 255) for channel in (16, 42, 45)) + (0,),
                            special_flags=pygame.BLEND_RGB_ADD)
        assets["iris_listening"] = listening_iris
        self.assets = assets
        self.eye_work = pygame.Surface(assets["socket"].get_size(), pygame.SRCALPHA)
        self.key = key


_face_art_cache = FaceArtCache()


def draw_face(surface, animator, mouth_open=False, brightness=1.0, now=None):
    """Composite cached artwork; only the small eye workspace changes per frame."""
    import pygame
    width, height = surface.get_size()
    ox, oy, scale = face_layout(width, height)
    if scale <= 0:
        return
    brightness = max(0.0, min(1.0, brightness))
    _face_art_cache.prepare(pygame, scale, brightness)
    art = _face_art_cache.assets
    work = _face_art_cache.eye_work
    def point(x, y):
        return round(ox + x * scale), round(oy + y * scale)

    surface.fill((0, 0, 0))
    surface.blit(art["plate"], point(0, 0))
    left, right, openness = animator.update(now)
    expression = animator.get_expression()
    activity = animator.get_activity()
    brows = animator.get_brows()
    frame = max(0, min(10, round(openness * 10)))
    for index, (eye_x, gaze) in enumerate(((120, left), (560, right))):
        suffix = "_right" if index else ""
        work.fill((0, 0, 0, 0))
        work.blit(art["socket" + suffix], (0, 0))
        gx, gy = clamp_gaze(*gaze)
        iris = "iris_listening" if activity == "listening" else "iris"
        work.blit(art[iris], (round((86 + gx * 22) * scale),
                                round((26 + gy * 12) * scale)))
        work.blit(art[f"mask_{frame}" + suffix], (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        surface.blit(work, point(eye_x, 180))
        surface.blit(art[f"lid_{frame}" + suffix], point(eye_x, 180))
        surface.blit(art["brow" + suffix], point(eye_x + 10, 90 - brows[index] * 25))
    pose = expression if expression in ("smirking", "happy") else "neutral"
    speech = "open" if mouth_open else "closed"
    surface.blit(art[f"mouth_{pose}_{speech}"], point(360, 428))
    fade = animator.get_mouth_fade(now)
    if fade:
        old_pose, alpha = fade
        old_mouth = art[f"mouth_{old_pose}_{speech}"]
        old_mouth.set_alpha(alpha)
        try:
            surface.blit(old_mouth, point(360, 428))
        finally:
            old_mouth.set_alpha(255)


# Shared by either entry point and any future tracking integration.
face_animator = FaceAnimator()
