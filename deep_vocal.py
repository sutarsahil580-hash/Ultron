"""Deep-Vocal modulation of Gemini Live's mono PCM, one playback batch at a time."""
from __future__ import annotations

import numpy as np


def warp_pcm(pcm: bytes, sample_rate: int) -> bytes:
    """Apply the Deep-Vocal preset used for Live playback in AbuZar-Ansarii/Ultron.

    Each batch is self-contained, so interrupting playback leaves no effect tail.
    The input and output contain the same number of signed 16-bit samples.
    """
    if not pcm:
        return pcm

    dry = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    return (warp_samples(dry, sample_rate) * 32767.0).astype("<i2").tobytes()


def warp_samples(dry: np.ndarray, sample_rate: int, *, quiet_pauses: bool = False) -> np.ndarray:
    """Apply the source project's modulation to decoded mono float audio."""
    if not dry.size:
        return dry

    wet = dry.copy()
    for delay_seconds, gain in ((0.0085, 0.38), (0.0132, -0.24)):
        delay = max(1, int(delay_seconds * sample_rate))
        if delay < dry.size:
            wet[delay:] += gain * dry[:-delay]

    envelope = np.maximum(dry, 0)
    window = max(2, sample_rate // 350)
    if envelope.size > window:
        envelope = np.convolve(envelope, np.full(window, 1 / window), mode="same")
    phase = np.pi * np.cumsum(envelope) / sample_rate * 90.0
    bass = 0.16 * np.sin(phase)
    if quiet_pauses:
        # The oscillator retains a nonzero value when its phase stops moving.
        # Gate it with a smoothed speech envelope so it falls quiet in pauses.
        window = min(dry.size, max(1, sample_rate // 100))
        activity = np.convolve(np.abs(dry), np.full(window, 1 / window), mode="same")
        bass *= np.clip((activity - 0.002) / 0.015, 0, 1)
    wet = wet + bass

    saturated = np.tanh(1.30 * wet) / 1.30
    blend = (dry + saturated) * 0.50
    peak = np.max(np.abs(blend))
    if peak > 1e-4:
        blend = blend / peak * 0.90
    return blend.astype(np.float32)
