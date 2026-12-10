"""Transport boundary cleanup, separate from the preserved ULTRON DSP."""
import numpy as np


def trim_boundary_silence(samples, sample_rate=24000, *, threshold_db=-55, lead_ms=20, tail_ms=90, fade_ms=4):
    """Remove only sustained quiet padding at the edges; keep inter-word pauses.

    RMS frames and retained margins protect consonants and short reverb tails.
    Fades touch only retained quiet padding. No loudness normalization or rate
    change occurs, and a fully silent clip is left intact.
    """
    x = np.asarray(samples, dtype=np.float32)
    frame = max(1, round(sample_rate*.005))
    energy = np.array([np.sqrt(np.mean(x[i:i+frame].astype(np.float64)**2)) for i in range(0, len(x), frame)])
    active = np.flatnonzero(energy > 10**(threshold_db/20))
    if not len(active):
        return x.copy(), {"trimmed_leading_samples": 0, "trimmed_trailing_samples": 0}
    start = max(0, int(active[0])*frame-round(sample_rate*lead_ms/1000))
    end = min(len(x), (int(active[-1])+1)*frame+round(sample_rate*tail_ms/1000))
    out = x[start:end].copy()
    fade = min(round(sample_rate*fade_ms/1000), len(out)//2)
    if fade and start:
        out[:fade] *= np.linspace(0, 1, fade)
    if fade and end < len(x):
        out[-fade:] *= np.linspace(1, 0, fade)
    return out, {"trimmed_leading_samples": start, "trimmed_trailing_samples": len(x)-end}
