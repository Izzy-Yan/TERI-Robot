"""Small, audio-derived open/closed mouth timeline for speech playback."""
from array import array
import math

WINDOW_SECONDS = 0.04


def mouth_timeline(pcm, sample_rate, sample_format, channels):
    """Return one mouth state per 40 ms of decoded mixer PCM.

    RMS includes all channels without phase cancellation. The relative gate
    follows different TTS volumes; an absolute floor rejects digital silence.
    Pygame reports signed formats as negative bit widths.
    """
    width = abs(sample_format) // 8
    if width not in (1, 2, 4) or sample_rate <= 0 or channels <= 0:
        raise ValueError("Unsupported mixer format")
    frames = max(1, round(sample_rate * WINDOW_SECONDS))
    chunk_size = frames * channels * width
    scale = float(1 << (width * 8 - 1))
    levels = []
    for start in range(0, len(pcm), chunk_size):
        chunk = pcm[start:start + chunk_size]
        values = array({1: "b", 2: "h", 4: "i"}[width])
        values.frombytes(chunk)
        if sample_format > 0:
            # Reinterpret unsigned PCM around zero.
            values = ((value if value >= 0 else value + int(2 * scale)) - scale
                      for value in values)
        levels.append(math.sqrt(sum(value * value for value in values) / (len(chunk) // width)) / scale)
    if not levels:
        return []
    threshold = max(0.008, max(levels) * 0.12)
    return [level >= threshold for level in levels]


def mouth_open(timeline, elapsed):
    """Look up the pose for a monotonic playback offset."""
    index = int(elapsed / WINDOW_SECONDS) if elapsed >= 0 else -1
    return 0 <= index < len(timeline) and bool(timeline[index])
