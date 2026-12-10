"""Bounded, per-utterance post-processing of the existing Christopher PCM.

Start from decoded Microsoft speech, not the legacy wet mix. Pitch and stretch
the main/growl layers independently with formant locking, then apply continuous
EQ, compression, saturation and room ambience. Overlapping windows hide pitch
boundaries independently of packet sizes. All state belongs to one utterance.
"""
import numpy as np

from core.speech_trace import TracedPCM


class ProfileAudio:
    def __init__(self, profile, sample_rate):
        from pedalboard import (time_stretch, Pedalboard, LowShelfFilter, PeakFilter,
                                HighShelfFilter, Compressor, Gain, Distortion, Reverb)

        self._stretch = time_stretch
        self.profile = profile
        if profile.dsp is None:
            raise ValueError("This profile does not use cinematic DSP")
        c = self.config = profile.dsp
        self.rate = sample_rate
        self.frame = int(sample_rate * 0.48)
        self.hop = int(sample_rate * 0.36)
        self.context = int(sample_rate * 0.08)
        self.pending = np.empty((1, 0), dtype=np.float32)
        self.tail = None
        self.input_frames = 0
        self.main = Pedalboard([
            LowShelfFilter(cutoff_frequency_hz=c.low_shelf[0], gain_db=c.low_shelf[1]),
            *(PeakFilter(cutoff_frequency_hz=hz, gain_db=db, q=q) for hz, db, q in c.peaks),
            HighShelfFilter(cutoff_frequency_hz=c.high_shelf[0], gain_db=c.high_shelf[1]),
            Compressor(threshold_db=c.threshold_db, ratio=c.ratio,
                       attack_ms=c.attack_ms, release_ms=c.release_ms),
            Gain(gain_db=c.makeup_db),
        ])
        self.growl = Pedalboard([
            LowShelfFilter(cutoff_frequency_hz=c.growl_low_shelf[0], gain_db=c.growl_low_shelf[1]),
            HighShelfFilter(cutoff_frequency_hz=c.growl_high_shelf[0], gain_db=c.growl_high_shelf[1]),
            Distortion(drive_db=c.growl_drive_db),
            # Compensate drive gain so the mix stays an undertone, rather than
            # amplifying quiet source speech fourfold before mixing it.
            Gain(gain_db=-c.growl_drive_db),
        ])
        self.saturation = Distortion(drive_db=c.saturation_drive_db)
        self.reverb = Reverb(room_size=c.room_size, damping=c.damping,
                             wet_level=c.reverb_wet, dry_level=c.reverb_dry)

    def _output_frames(self, count):
        # Round cumulative positions, not each window: fractional speeds such
        # as 0.65 otherwise lose a sample every few hops on long replies.
        speed = self.profile.playback_speed
        return round((self.input_frames + count) / speed) - round(self.input_frames / speed)

    def _render(self, samples):
        speed = self.profile.playback_speed
        # Context keeps the stretcher's start/end transients outside the voice.
        padded = np.pad(samples, ((0, 0), (self.context, self.context)))
        start = round(self.context / speed)
        count = self._output_frames(samples.shape[1])
        layers = []
        for semitones in (self.config.pitch_semitones, self.config.growl_semitones):
            rendered = self._stretch(padded, self.rate, stretch_factor=speed,
                                     pitch_shift_in_semitones=semitones,
                                     preserve_formants=self.config.preserve_formants)
            layers.append(rendered.reshape(-1)[start:start + count])
        return np.stack(layers)

    def _blend(self, rendered):
        if self.tail is not None:
            count = min(self.tail.shape[1], rendered.shape[1])
            ramp = np.linspace(0, 1, count, dtype=np.float32)
            rendered[:, :count] = self.tail[:, :count] * (1 - ramp) + rendered[:, :count] * ramp
        return rendered

    def _packet(self, samples, *, final=False):
        c = self.config
        main = self.main(samples[0], self.rate, reset=False).reshape(-1)
        growl = self.growl(samples[1], self.rate, reset=False).reshape(-1)
        wet = (1 - c.growl_mix) * main + c.growl_mix * growl
        saturated = self.saturation(wet, self.rate, reset=False).reshape(-1)
        saturated = saturated / (10 ** (c.saturation_drive_db / 20))
        wet = (1 - c.saturation_mix) * wet + c.saturation_mix * saturated
        wet = self.reverb(wet, self.rate, reset=False).reshape(-1)
        # Smooth protection only above the knee; no per-packet normalization
        # or hard-clipped peaks. The -1 dB ceiling leaves conversion headroom.
        wet = np.nan_to_num(wet, nan=0.0, posinf=1.0, neginf=-1.0)
        ceiling = 10 ** (c.ceiling_db / 20)
        knee = 0.8 * ceiling
        magnitude = np.abs(wet)
        limited = knee + (ceiling - knee) * np.tanh(np.maximum(magnitude - knee, 0) / (ceiling - knee))
        wet = np.where(magnitude > knee, np.sign(wet) * limited, wet)
        if final:
            # End the quiet room tail smoothly, without extending stretched
            # playback or allowing this utterance's effects into the next one.
            fade = min(len(wet), max(1, self.rate // 200))
            wet[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        pcm = (wet * 32767).astype("<i2").tobytes()
        # This profile delivers the identical processed timeline to the speaker,
        # avatar analysis and echo reference. The original keeps its dry reference.
        return TracedPCM(pcm, articulation=pcm)

    def process(self, packet):
        dry = packet.articulation if packet.articulation is not None else packet
        samples = np.frombuffer(dry, dtype="<i2").reshape(1, -1)
        self.pending = np.concatenate((self.pending, samples.astype(np.float32) / 32768), axis=1)
        output = []
        while self.pending.shape[1] >= self.frame:
            rendered = self._blend(self._render(self.pending[:, :self.frame]))
            hop = self._output_frames(self.hop)
            output.append(self._packet(rendered[:, :hop]))
            self.tail = rendered[:, hop:]
            self.pending = self.pending[:, self.hop:]
            self.input_frames += self.hop
        return output

    def flush(self):
        if not self.pending.shape[1]:
            return []
        rendered = self._blend(self._render(self.pending))
        self.input_frames += self.pending.shape[1]
        self.pending = np.empty((1, 0), dtype=np.float32)
        self.tail = None
        return [self._packet(rendered, final=True)]
