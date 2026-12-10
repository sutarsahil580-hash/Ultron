"""Streaming mono voice DSP; independent of Kokoro, Qt and playback.

Input/output: 1-D float samples at the declared sample rate, nominally [-1, 1].
Use process() on successive chunks, then flush() ONCE at the end of a response.
reset() discards all buffered audio on interruption. Instances belong to one
utterance/worker; never share a live instance across threads.

The live provider uses process_segment() on each native Kokoro result: the
recovered Pedalboard chain, with no added sentence/audio accumulation. process()
remains a low-lookahead NumPy streaming alternative; it is not the reference
renderer. Pitch there uses a fixed-hop STFT phase vocoder with cepstral
spectral-envelope compensation (approximate formant preservation). Its 74.7 ms
lookahead at 24 kHz is independent of the caller's chunk boundaries. No block
normalization, speed change, engine download or device access happens here.
"""
from __future__ import annotations

from copy import deepcopy
import json
import logging
import math
from pathlib import Path
import threading

import numpy as np

log = logging.getLogger(__name__)
CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "ultron_voice.json"

# Also permits fail-safe operation if the optional user-editable file is missing.
DEFAULTS = {
    "enabled": True, "kokoro_voice": "am_michael", "speed": 0.90,
    "pitch": {"semitones": -5.0, "preserve_formants": False},
    "eq": {"enabled": True, "highpass_enabled": False, "highpass_hz": 65.0,
           "low_shelf_hz": 90.0, "low_shelf_db": 3.0,
           "bass_peak_hz": 180.0, "bass_peak_db": 2.0,
           "low_mid_hz": 350.0, "low_mid_db": -3.0,
           "presence_hz": 2500.0, "presence_db": -2.0,
           "high_shelf_hz": 8000.0, "high_shelf_db": -4.0},
    "compression": {"enabled": True, "threshold_db": -18.0, "ratio": 4.0,
                    "attack_ms": 5.0, "release_ms": 120.0, "makeup_db": 3.0},
    "metallic": {"enabled": True, "saturation_drive": 1.3,
                 "saturation_drive_db": 8.0, "saturation_mix": 0.11, "exciter_mix": 0.0,
                 "comb_ms": 3.7, "comb_feedback": 0.22, "comb_mix": 0.0},
    "growl": {"enabled": True, "semitones": -12.0, "mix": 0.18,
              "low_shelf_hz": 100.0, "low_shelf_db": 4.0,
              "high_shelf_hz": 1500.0, "high_shelf_db": -8.0, "drive_db": 12.0},
    "echo": {"enabled": False, "delay_ms": 110.0, "feedback": 0.12, "wet": 0.07},
    "reverb": {"enabled": True, "decay_s": 0.45, "predelay_ms": 18.0,
               "room_size": 0.25, "damping": 0.5, "wet": 0.10, "dry": 0.90,
               "highpass_hz": 180.0, "lowpass_hz": 6500.0},
    "limiter": {"enabled": True, "ceiling_db": -0.175478486150103, "knee_db": 3.0},
    "latency": {"first_phrase_chars": 72, "phrase_chars": 160, "flush_ms": 180.0, "min_words": 4, "cpu_threads": 8, "trace_enabled": True, "punctuation_grace_ms": 20.0, "parallel_dsp": True},
    "speech": {"trim_boundary_silence": True, "threshold_db": -55.0,
               "lead_ms": 20.0, "tail_ms": 90.0, "fade_ms": 4.0,
               "cache_entries": 8, "cache_max_chars": 100},
}


def _merge(base, override):
    for key, value in override.items():
        if key not in base:
            raise ValueError(f"Unknown ULTRON setting: {key}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be an object")
            _merge(base[key], value)
        else:
            base[key] = value


def _validate(cfg):
    def walk(values):
        for key, value in values.items():
            if isinstance(value, dict):
                walk(value)
            elif key in ("enabled", "preserve_formants", "highpass_enabled", "trace_enabled", "trim_boundary_silence", "parallel_dsp"):
                if not isinstance(value, bool):
                    raise ValueError(f"{key} must be true or false")
            elif key == "kokoro_voice":
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("kokoro_voice must name a Kokoro voice")
            elif not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
            elif key.endswith(("_ms", "_hz", "_s")) and value <= 0:
                raise ValueError(f"{key} must be positive")
            elif key in ("wet", "dry", "mix", "room_size", "damping", "saturation_mix", "exciter_mix", "comb_mix") and not 0 <= value <= 1:
                raise ValueError(f"{key} must be between 0 and 1")
            elif key.endswith("feedback") and not 0 <= value <= 0.8:
                raise ValueError(f"{key} must be between 0 and 0.8")
            elif key.endswith("_db") and not -80 <= value <= 18:
                raise ValueError(f"{key} must be between -80 and 18 dB")
            elif key.endswith("_ms") and value > 2000:
                raise ValueError(f"{key} must not exceed 2000 ms")
            elif key == "decay_s" and value > 3:
                raise ValueError("decay_s must not exceed 3 seconds")
    walk(cfg)
    cfg["speed"] = float(np.clip(cfg["speed"], 0.5, 1.2))
    cfg["pitch"]["semitones"] = float(np.clip(cfg["pitch"]["semitones"], -12, 0))
    cfg["growl"]["semitones"] = float(np.clip(cfg["growl"]["semitones"], -24, 0))
    for key in ("first_phrase_chars", "phrase_chars", "min_words", "cpu_threads"):
        if cfg["latency"][key] < 1 or int(cfg["latency"][key]) != cfg["latency"][key]:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["compression"]["ratio"] < 1 or cfg["metallic"]["saturation_drive"] <= 0:
        raise ValueError("Compression ratio must be >= 1 and saturation drive > 0")
    if not -24 <= cfg["limiter"]["ceiling_db"] <= 0 or cfg["limiter"]["knee_db"] <= 0:
        raise ValueError("Invalid limiter ceiling/knee")


def load_config(path=CONFIG_PATH):
    """Read at provider creation; edits take effect on next provider/restart.

    Invalid files are reported and processing is bypassed, rather than guessing
    a potentially loud effect setting. Never reads or writes API credentials.
    """
    cfg = deepcopy(DEFAULTS)
    try:
        if Path(path).exists():
            _merge(cfg, json.loads(Path(path).read_text(encoding="utf-8")))
        _validate(cfg)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        log.warning("ULTRON config invalid; DSP bypassed: %s", exc)
        cfg = deepcopy(DEFAULTS)
        cfg["enabled"] = False
    return cfg


class _Biquad:
    """RBJ cookbook biquad, transposed direct form II, persistent history."""
    def __init__(self, kind, rate, hz, db=0, q=0.70710678):
        w = 2 * math.pi * min(hz, rate * 0.45) / rate
        c, s = math.cos(w), math.sin(w)
        a = s / (2 * q)
        A = 10 ** (db / 40)
        if kind == "highpass":
            b = [(1+c)/2, -(1+c), (1+c)/2]; den = [1+a, -2*c, 1-a]
        elif kind == "lowpass":
            b = [(1-c)/2, 1-c, (1-c)/2]; den = [1+a, -2*c, 1-a]
        elif kind == "peak":
            b = [1+a*A, -2*c, 1-a*A]; den = [1+a/A, -2*c, 1-a/A]
        else:
            v = 2 * math.sqrt(A) * a
            if kind == "low_shelf":
                b = [A*((A+1)-(A-1)*c+v), 2*A*((A-1)-(A+1)*c), A*((A+1)-(A-1)*c-v)]
                den = [(A+1)+(A-1)*c+v, -2*((A-1)+(A+1)*c), (A+1)+(A-1)*c-v]
            else:
                b = [A*((A+1)+(A-1)*c+v), -2*A*((A-1)+(A+1)*c), A*((A+1)+(A-1)*c-v)]
                den = [(A+1)-(A-1)*c+v, 2*((A-1)-(A+1)*c), (A+1)-(A-1)*c-v]
        self.b = [v / den[0] for v in b]
        self.a = [v / den[0] for v in den[1:]]
        self.reset()

    def reset(self):
        self.z1 = self.z2 = 0.0

    def process(self, x):
        b0, b1, b2 = self.b
        a1, a2 = self.a
        z1, z2 = self.z1, self.z2
        out = np.empty(len(x), dtype=np.float64)
        for i, sample in enumerate(x):
            v = float(sample)
            y = b0*v + z1
            z1 = b1*v - a1*y + z2
            z2 = b2*v - a2*y
            out[i] = y
        self.z1, self.z2 = z1, z2
        return out


class _Delay:
    def __init__(self, samples, feedback=0):
        self.buffer = np.zeros(max(1, int(samples)))
        self.feedback = feedback
        self.reset()

    def reset(self):
        self.buffer.fill(0)
        self.pos = 0

    def process(self, x):
        out = np.empty(len(x), dtype=np.float64)
        start = 0
        while start < len(x):
            n = min(len(x)-start, len(self.buffer)-self.pos)
            end = start+n
            delayed = self.buffer[self.pos:self.pos+n].copy()
            out[start:end] = delayed
            self.buffer[self.pos:self.pos+n] = x[start:end] + self.feedback * delayed
            self.pos = (self.pos+n) % len(self.buffer)
            start = end
        return out


class _Pitch:
    N = 2048
    HOP = 256

    def __init__(self, semitones, preserve_formants):
        self.ratio = 2 ** (semitones / 12)
        self.formants = preserve_formants
        self.window = np.hanning(self.N + 1)[:-1]
        self.bins = np.arange(self.N//2+1)
        self.source = self.bins / self.ratio
        self.omega = 2*np.pi*self.HOP*self.bins/self.N
        self.reset()

    def reset(self):
        self.pending = np.zeros(self.N-self.HOP)
        self.ola = np.zeros(self.N)
        self.weight = np.zeros(self.N)
        self.previous = np.zeros(len(self.bins))
        self.phase = None
        self.skip = self.N-self.HOP
        self.received = self.emitted = 0

    def process(self, x):
        self.received += len(x)
        self.pending = np.concatenate((self.pending, x))
        out = []
        offset = 0
        while len(self.pending)-offset >= self.N:
            spectrum = np.fft.rfft(self.pending[offset:offset+self.N] * self.window)
            mag, phase = np.abs(spectrum), np.angle(spectrum)
            delta = phase-self.previous-self.omega
            delta -= 2*np.pi*np.round(delta/(2*np.pi))
            advance = np.interp(self.source, self.bins, self.omega+delta, right=0) * self.ratio
            self.previous = phase
            if self.phase is None:
                self.phase = np.interp(self.source, self.bins, phase)
            else:
                self.phase += advance
                self.phase = (self.phase+np.pi) % (2*np.pi)-np.pi
            shifted = np.interp(self.source, self.bins, mag, right=0)
            if self.formants:
                cepstrum = np.fft.irfft(np.log(np.maximum(mag, 1e-7)), n=self.N)
                cepstrum[32:-31] = 0
                envelope = np.exp(np.fft.rfft(cepstrum).real)
                source_env = np.interp(self.source, self.bins, envelope, right=1)
                shifted *= np.clip(envelope / np.maximum(source_env, 1e-7), 0.5, 2)
            frame = np.fft.irfft(shifted * np.exp(1j*self.phase), n=self.N)
            self.ola += frame * self.window
            self.weight += self.window**2
            piece = self.ola[:self.HOP] / np.maximum(self.weight[:self.HOP], 1e-8)
            if self.skip:
                self.skip -= self.HOP
            else:
                out.append(piece.copy())
            self.ola[:-self.HOP] = self.ola[self.HOP:]
            self.ola[-self.HOP:] = 0
            self.weight[:-self.HOP] = self.weight[self.HOP:]
            self.weight[-self.HOP:] = 0
            offset += self.HOP
        self.pending = self.pending[offset:].copy()
        result = np.concatenate(out) if out else np.empty(0)
        self.emitted += len(result)
        return result

    def flush(self):
        remaining = self.received-self.emitted
        result = self.process(np.zeros(self.N+self.HOP))[:remaining]
        self.reset()
        return result


class UltronVoice:
    """Stateful effects. process() may buffer up to 2048 pitch samples.

    Disabled processing is an exact float32 pass-through, including flush().
    finish/flush drains latency and a bounded, faded tail and resets all state.
    """
    def __init__(self, sample_rate=24000, config=None):
        if sample_rate < 8000:
            raise ValueError("ULTRON needs a sample rate of at least 8000 Hz")
        self.sample_rate = int(sample_rate)
        self.config = load_config() if config is None else deepcopy(DEFAULTS)
        if config is not None:
            _merge(self.config, config)
            _validate(self.config)
        self.enabled = self.config["enabled"]
        self._recovered = None
        c, sr = self.config, self.sample_rate
        self.pitch = None
        if self.enabled and c["pitch"]["semitones"]:
            try:
                self.pitch = _Pitch(c["pitch"]["semitones"], c["pitch"]["preserve_formants"])
            except Exception:
                log.exception("ULTRON pitch unavailable; using remaining effects")
        g = c["growl"]
        self.growl_pitch = _Pitch(g["semitones"], True) if self.enabled and g["enabled"] and g["mix"] else None
        self.growl_filters = [_Biquad("low_shelf", sr, g["low_shelf_hz"], g["low_shelf_db"]),
                              _Biquad("high_shelf", sr, g["high_shelf_hz"], g["high_shelf_db"])]
        # Both parallel voices use the same lookahead, even at zero main pitch.
        if self.growl_pitch is not None and self.pitch is None:
            self.pitch = _Pitch(0, c["pitch"]["preserve_formants"])
        e = c["eq"]
        self.filters = [
            _Biquad("low_shelf", sr, e["low_shelf_hz"], e["low_shelf_db"]),
            _Biquad("peak", sr, e["bass_peak_hz"], e["bass_peak_db"], 1.0),
            _Biquad("peak", sr, e["low_mid_hz"], e["low_mid_db"], 0.9),
            _Biquad("peak", sr, e["presence_hz"], e["presence_db"], 0.8),
            _Biquad("high_shelf", sr, e["high_shelf_hz"], e["high_shelf_db"]),
        ]
        if e["highpass_enabled"]:
            self.filters.insert(0, _Biquad("highpass", sr, e["highpass_hz"]))
        m, d, r = c["metallic"], c["echo"], c["reverb"]
        self.exciter = _Biquad("highpass", sr, 2800)
        self.comb = _Delay(sr*m["comb_ms"]/1000, m["comb_feedback"])
        self.echo = _Delay(sr*d["delay_ms"]/1000, d["feedback"])
        self.predelay = _Delay(sr*r["predelay_ms"]/1000)
        self.reverb = [_Delay(round(sr*t), 10**(-3*t/r["decay_s"]))
                       for t in (0.0297, 0.0371, 0.0411, 0.0437)]
        self.wet_filters = [_Biquad("highpass", sr, r["highpass_hz"]),
                            _Biquad("lowpass", sr, r["lowpass_hz"])]
        comp = c["compression"]
        self.attack = math.exp(-1/(sr*comp["attack_ms"]/1000))
        self.release = math.exp(-1/(sr*comp["release_ms"]/1000))
        self.reset()

    @property
    def latency_samples(self):
        return self.pitch.N-self.pitch.HOP if self.enabled and self.pitch else 0

    def reset(self):
        """Discard everything on interruption; call on the DSP's owning worker."""
        if self.pitch:
            self.pitch.reset()
        if self.growl_pitch:
            self.growl_pitch.reset()
        for effect in self.growl_filters:
            effect.reset()
        for effect in self.filters + [self.exciter, self.comb, self.echo, self.predelay] + self.reverb + self.wet_filters:
            effect.reset()
        self.envelope = 0.0
        self.active = False
        if self._recovered is not None:
            self._recovered.reset()

    def process_segment(self, audio):
        """Render one complete native Kokoro segment using the recovered chain.

        This matches the old voice.py boundary. Kokoro already returns a complete
        segment; processing it here introduces no extra audio collection/wait.
        Do not call this on transport-sized 50 ms slices: pitch shifting those
        independently would change the voice. The provider slices AFTER DSP.
        """
        x = np.asarray(audio, dtype=np.float32)
        if x.ndim != 1:
            raise ValueError("Expected one-dimensional mono float audio")
        if not self.enabled or not len(x):
            return x.copy()
        if self._recovered is None:
            self._recovered = _RecoveredChain(self.config, self.sample_rate)
        return self._recovered.process(np.nan_to_num(x, nan=0, posinf=1, neginf=-1))

    def process(self, audio):
        x = np.asarray(audio, dtype=np.float32)
        if x.ndim != 1:
            raise ValueError("Expected one-dimensional mono float audio")
        if not self.enabled:
            return x.copy()
        if not len(x):
            return x.copy()
        self.active = True
        x = np.nan_to_num(x, nan=0, posinf=1, neginf=-1).astype(np.float64)
        growl = self.growl_pitch.process(x) if self.growl_pitch is not None else None
        if self.pitch:
            x = self.pitch.process(x)
        return self._effects(x, growl).astype(np.float32)

    def _effects(self, x, growl=None):
        if not len(x):
            return x
        c = self.config
        if c["eq"]["enabled"]:
            for f in self.filters:
                x = f.process(x)
        comp = c["compression"]
        if comp["enabled"]:
            gain = np.empty(len(x))
            env = self.envelope
            for i, v in enumerate(x):
                level = abs(float(v))
                a = self.attack if level > env else self.release
                env = a*env + (1-a)*level
                above = max(0, 20*math.log10(max(env, 1e-10))-comp["threshold_db"])
                gain[i] = 10**((comp["makeup_db"]-above*(1-1/comp["ratio"]))/20)
            self.envelope = env
            x = x*gain
        m = c["metallic"]
        if m["enabled"]:
            bright = self.exciter.process(x)
            x = x + m["exciter_mix"]*(np.tanh(3*bright)/3-bright)
            x = x + m["comb_mix"]*self.comb.process(x)
        d = c["echo"]
        if d["enabled"]:
            x = (1-d["wet"])*x + d["wet"]*self.echo.process(x)
        r = c["reverb"]
        if r["enabled"]:
            pre = self.predelay.process(x)
            wet = sum(delay.process(pre) for delay in self.reverb) / len(self.reverb)
            for f in self.wet_filters:
                wet = f.process(wet)
            x = (1-r["wet"])*x + r["wet"]*wet
        if growl is not None:
            g = c["growl"]
            for f in self.growl_filters:
                growl = f.process(growl)
            growl = np.tanh(growl*10**(g["drive_db"]/20))
            x = x*(1-g["mix"]) + growl*g["mix"]
        if m["enabled"]:
            saturated = np.tanh(x*10**(m["saturation_drive_db"]/20))
            x = x*(1-m["saturation_mix"]) + saturated*m["saturation_mix"]
        lim = c["limiter"]
        if lim["enabled"]:
            ceiling = 10**(lim["ceiling_db"]/20)
            knee = ceiling*10**(-lim["knee_db"]/20)
            excess = np.maximum(np.abs(x)-knee, 0)
            x = np.sign(x)*(np.minimum(np.abs(x), knee) + (ceiling-knee)*np.tanh(excess/(ceiling-knee)))
        return x

    def flush(self):
        """Drain pitch and spatial tails once; reset prevents cross-response leaks."""
        if not self.enabled or not self.active:
            self.reset()
            return np.empty(0, dtype=np.float32)
        out = []
        if self.pitch:
            growl = self.growl_pitch.flush() if self.growl_pitch is not None else None
            out.append(self._effects(self.pitch.flush(), growl))
        d, r, m = self.config["echo"], self.config["reverb"], self.config["metallic"]
        tail_s = 0.03  # EQ/compressor settling
        if d["enabled"] and d["wet"]:
            repeats = max(1, math.ceil(math.log(1e-4)/math.log(max(d["feedback"], 1e-8))))
            tail_s = max(tail_s, d["delay_ms"]/1000 * repeats)
        if r["enabled"] and r["wet"]:
            tail_s = max(tail_s, r["predelay_ms"]/1000 + r["decay_s"]*1.35)
        if m["enabled"] and m["comb_mix"]:
            tail_s = max(tail_s, m["comb_ms"]/1000*40)
        tail = self._effects(np.zeros(round(self.sample_rate*min(tail_s, 3))))
        fade = min(len(tail), round(self.sample_rate*0.02))
        tail[-fade:] *= np.linspace(1, 0, fade)
        # Trim only inaudible trailing tail, never normalize chunks or speech.
        audible = np.flatnonzero(np.abs(tail) > 1e-5)
        if len(audible):
            tail = tail[:min(len(tail), audible[-1]+1+round(self.sample_rate*0.01))]
            tail[-min(fade, len(tail)):] *= np.linspace(1, 0, min(fade, len(tail)))
        else:
            tail = tail[:0]
        out.append(tail)
        self.reset()
        return np.concatenate(out).astype(np.float32)


class _RecoveredChain:
    """Exact recovered operators/order; source snapshot is in voice_tests/recovered.

    Reuse plugin objects, resetting at native synthesis-segment boundaries just
    as the old implementation did. The historical whole-segment peak scaling is
    retained; transport chunks are never independently normalized.
    """
    def __init__(self, config, sample_rate):
        from pedalboard import (Pedalboard, PitchShift, LowShelfFilter, PeakFilter,
                                HighShelfFilter, HighpassFilter, Compressor, Gain,
                                Distortion, Reverb, Delay)
        self.config, self.sample_rate = config, sample_rate
        c = config
        e, comp, r, g, m = [c[k] for k in ("eq", "compression", "reverb", "growl", "metallic")]
        main = []
        self.formants = c["pitch"]["preserve_formants"]
        if not self.formants:
            main.append(PitchShift(semitones=c["pitch"]["semitones"]))
        if e["enabled"]:
            if e["highpass_enabled"]:
                main.append(HighpassFilter(cutoff_frequency_hz=e["highpass_hz"]))
            main += [LowShelfFilter(cutoff_frequency_hz=e["low_shelf_hz"], gain_db=e["low_shelf_db"]),
                     PeakFilter(cutoff_frequency_hz=e["bass_peak_hz"], gain_db=e["bass_peak_db"], q=1.0),
                     PeakFilter(cutoff_frequency_hz=e["low_mid_hz"], gain_db=e["low_mid_db"], q=1.0),
                     PeakFilter(cutoff_frequency_hz=e["presence_hz"], gain_db=e["presence_db"], q=1.0),
                     HighShelfFilter(cutoff_frequency_hz=e["high_shelf_hz"], gain_db=e["high_shelf_db"])]
        if comp["enabled"]:
            main += [Compressor(threshold_db=comp["threshold_db"], ratio=comp["ratio"],
                                attack_ms=comp["attack_ms"], release_ms=comp["release_ms"]),
                     Gain(gain_db=comp["makeup_db"])]
        if r["enabled"]:
            main.append(Reverb(room_size=r["room_size"], wet_level=r["wet"],
                               dry_level=r["dry"], damping=r["damping"]))
        if c["echo"]["enabled"]:
            d = c["echo"]
            main.append(Delay(delay_seconds=d["delay_ms"]/1000, feedback=d["feedback"], mix=d["wet"]))
        self.main = Pedalboard(main)
        self.growl = Pedalboard([
            PitchShift(semitones=g["semitones"]),
            LowShelfFilter(cutoff_frequency_hz=g["low_shelf_hz"], gain_db=g["low_shelf_db"]),
            HighShelfFilter(cutoff_frequency_hz=g["high_shelf_hz"], gain_db=g["high_shelf_db"]),
            Distortion(drive_db=g["drive_db"])])
        self.saturation = Pedalboard([Distortion(drive_db=m["saturation_drive_db"])])

    def reset(self):
        for board in (self.main, self.growl, self.saturation):
            board.reset()

    def process(self, audio):
        x = audio
        if self.formants:
            from pedalboard import time_stretch
            x = time_stretch(x, self.sample_rate, stretch_factor=1.0,
                             pitch_shift_in_semitones=self.config["pitch"]["semitones"],
                             preserve_formants=True).reshape(-1)
        g, m, lim = [self.config[k] for k in ("growl", "metallic", "limiter")]
        growl = None
        if g["enabled"] and g["mix"] and self.config["latency"].get("parallel_dsp", False):
            main_future = _dsp_workers().submit(self.main, x, self.sample_rate, reset=True)
            growl_future = _dsp_workers().submit(self.growl, audio, self.sample_rate, reset=True)
            # Await both branches even if one fails, so reset/cleanup can never
            # race a surviving branch. Mixing/order remain exactly historical.
            from concurrent.futures import wait
            wait([main_future, growl_future])
            processed, growl = main_future.result(), growl_future.result()
        else:
            processed = self.main(x, self.sample_rate, reset=True)
            if g["enabled"] and g["mix"]:
                growl = self.growl(audio, self.sample_rate, reset=True)
        if growl is not None:
            processed = processed*(1-g["mix"]) + growl*g["mix"]
        if m["enabled"] and m["saturation_mix"]:
            saturated = self.saturation(processed, self.sample_rate, reset=True)
            processed = processed*(1-m["saturation_mix"]) + saturated*m["saturation_mix"]
        if lim["enabled"]:
            peak = np.max(np.abs(processed))
            ceiling = 10**(lim["ceiling_db"]/20)
            if peak > ceiling:
                processed = processed/peak*ceiling
        return np.asarray(processed, dtype=np.float32).reshape(-1)


_parallel_dsp_workers = None
_parallel_dsp_lock = threading.Lock()


def _dsp_workers():
    global _parallel_dsp_workers
    with _parallel_dsp_lock:
        if _parallel_dsp_workers is None:
            from concurrent.futures import ThreadPoolExecutor
            _parallel_dsp_workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ultron-dsp")
        return _parallel_dsp_workers
