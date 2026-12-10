"""Selectable ULTRON presets; Christopher variants share one speech provider."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CinematicDSP:
    """Christopher-only DSP; defaults retain the historical metallic audition."""
    pitch_semitones: float = -5.0
    preserve_formants: bool = True
    low_shelf: tuple = (90.0, 3.0)
    peaks: tuple = ((180.0, 2.0, 1.0), (350.0, -3.0, 1.0), (2500.0, -2.0, 1.0))
    high_shelf: tuple = (8000.0, -4.0)
    threshold_db: float = -18.0
    ratio: float = 4.0
    attack_ms: float = 5.0
    release_ms: float = 120.0
    makeup_db: float = 3.0
    growl_semitones: float = -12.0
    growl_low_shelf: tuple = (100.0, 4.0)
    growl_high_shelf: tuple = (1500.0, -8.0)
    growl_drive_db: float = 12.0
    growl_mix: float = 0.18
    saturation_drive_db: float = 8.0
    saturation_mix: float = 0.11
    room_size: float = 0.25
    damping: float = 0.5
    reverb_wet: float = 0.10
    reverb_dry: float = 0.90
    ceiling_db: float = -1.0


@dataclass(frozen=True)
class ChristopherProfile:
    label: str
    playback_speed: float = 1.0
    dsp: CinematicDSP | None = None


CHRISTOPHER_PROFILES = {
    "deep_vocal": ChristopherProfile("Deep-Vocal Christopher"),
    "deep_vocal_metallic": ChristopherProfile(
        "Deep-Vocal Christopher (ULTRON 0.65x)", playback_speed=0.65,
        dsp=CinematicDSP(
            pitch_semitones=-6.0,
            low_shelf=(85.0, 5.0),
            peaks=((155.0, 2.5, 1.0), (350.0, -4.0, 1.0), (2500.0, -1.5, 1.0)),
            high_shelf=(6500.0, -5.0),
            growl_mix=0.24,
            saturation_drive_db=9.5,
            saturation_mix=0.14,
            room_size=0.29,
            damping=0.58)),
}
ULTRON_VOICE_LABELS = {
    **{key: profile.label for key, profile in CHRISTOPHER_PROFILES.items()},
    "charon": "Deep-Vocal (Gemini Charon)",
    "kokoro": "Kokoro / ULTRON",
}


def normalize_ultron_voice(value) -> str:
    return value if isinstance(value, str) and value in ULTRON_VOICE_LABELS else "deep_vocal"


def is_christopher_profile(value) -> bool:
    return value in CHRISTOPHER_PROFILES
