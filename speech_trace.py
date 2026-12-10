"""Per-response monotonic timing from Live through synthesis and playback."""
import json
import logging
from pathlib import Path
import threading
import time
import uuid

_write_lock = threading.Lock()


class SpeechTrace:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.id = uuid.uuid4().hex[:12]
        self.origin = time.perf_counter()
        self.events = []
        self.lock = threading.Lock()
        self.playout_until = None
        self.last_segment = None
        self.once = set()

    def mark(self, stage, *, at=None, **values):
        if not self.enabled:
            return
        with self.lock:
            self.events.append({"stage": stage, "elapsed_ms": ((time.perf_counter() if at is None else at)-self.origin)*1000, **values})

    def first_phrase_summary(self):
        """Independent intervals on ONE perf_counter clock; absent means unknown.

        PCM-minus-turn-end is signed ordering, never a waiting-time duration.
        The sum of the non-overlapping first-phrase intervals telescopes to
        first-transcript -> playback queue, without double-counting inference.
        """
        with self.lock:
            events = list(self.events)
        def first(name, segment=None):
            return next((e["elapsed_ms"] for e in events if e["stage"] == name
                         and (segment is None or e.get("segment") == segment)
                         and e.get("has_audio", True)), None)
        write_call = first("speaker_write_call", 0)
        points = {
            "first_transcript": first("first_transcript_received"),
            "last_transcript_for_first_phrase": first("phrase_last_transcript", 0),
            "phrase_ready": first("phrase_ready", 0),
            "tts_job_start": first("tts_job_start", 0),
            "voice_ready_for_phrase": first("voice_ready_for_phrase", 0),
            "worker_submit": first("tts_worker_submit", 0),
            "tts_worker_start": first("tts_worker_start", 0),
            "model_lock_wait_start": first("model_lock_wait_start", 0),
            "model_lock_acquired": first("model_lock_acquired", 0),
            "kokoro_start": first("kokoro_synthesis_start", 0),
            "kokoro_end": first("kokoro_synthesis_end", 0),
            "dsp_start": first("dsp_start", 0), "dsp_end": first("dsp_end", 0),
            "microsoft_request": first("microsoft_request_start", 0),
            "microsoft_first_audio": first("microsoft_first_audio", 0),
            "microsoft_stream_end": first("microsoft_stream_end", 0),
            "microsoft_pcm_ready": first("microsoft_pcm_ready", 0),
            "pcm_enqueue": first("pcm_enqueue", 0),
            "pcm_delivered": first("pcm_delivered", 0),
            "playback_queue": first("playback_queue_submit", 0),
            "playback_write": write_call if write_call is not None else first("speaker_write_start", 0),
            "live_generation_end": first("gemini_generation_complete"),
            "live_turn_end": first("gemini_turn_end"),
        }
        pairs = {
            "phrase_accumulation_ms": ("first_transcript", "last_transcript_for_first_phrase"),
            "segmentation_after_last_update_ms": ("last_transcript_for_first_phrase", "phrase_ready"),
            "bridge_queue_wait_ms": ("phrase_ready", "tts_job_start"),
            "tts_warmup_wait_ms": ("tts_job_start", "voice_ready_for_phrase"),
            "provider_setup_ms": ("voice_ready_for_phrase" if points["voice_ready_for_phrase"] is not None
                                  else "tts_job_start", "worker_submit"),
            "worker_queue_wait_ms": ("worker_submit", "tts_worker_start"),
            "worker_setup_ms": ("tts_worker_start", "model_lock_wait_start"),
            "model_lock_wait_ms": ("model_lock_wait_start", "model_lock_acquired"),
            "pre_inference_setup_ms": ("model_lock_acquired", "kokoro_start"),
            "kokoro_inference_ms": ("kokoro_start", "kokoro_end"),
            "conversion_before_dsp_ms": ("kokoro_end", "dsp_start"),
            "ultron_dsp_ms": ("dsp_start", "dsp_end"),
            "pcm_preparation_ms": ("dsp_end", "pcm_enqueue"),
            "provider_delivery_ms": ("pcm_enqueue", "pcm_delivered"),
            "receive_queue_handoff_ms": ("pcm_delivered", "playback_queue"),
            "playback_queue_wait_ms": ("playback_queue", "playback_write"),
            "first_text_to_pcm_ms": ("first_transcript", "pcm_delivered"),
            "first_text_to_playback_ms": ("first_transcript", "playback_write"),
            "pcm_minus_live_turn_end_ms": ("live_turn_end", "pcm_delivered"),
        }
        return {"points_ms": points, "durations_ms": {
            name: points[b]-points[a] if points[a] is not None and points[b] is not None else None
            for name, (a,b) in pairs.items()},
            "playback_timestamp_source": "actual_stream_write_call" if write_call is not None else "write_dispatch_estimate",
            "cached_audio": any(e["stage"] == "synthesis_cache_hit" and e.get("segment") == 0 for e in events)}

    def mark_once(self, stage, *, identity=None, at=None, **values):
        if not self.enabled:
            return
        with self.lock:
            key = (stage, identity)
            if key in self.once:
                return
            self.once.add(key)
            self.events.append({"stage": stage, "elapsed_ms": ((time.perf_counter() if at is None else at)-self.origin)*1000, **values})

    def playback(self, segment, frames, rate, *, scheduled_at=None):
        now = time.perf_counter()
        gap = max(0, now-self.playout_until)*1000 if self.playout_until is not None else 0
        self.mark("speaker_write_start", segment=segment, frames=frames,
                  estimated_underflow_ms=gap, scheduled_avatar_time=scheduled_at,
                  physical_audibility_measured=False)
        self.playout_until = max(now, self.playout_until or now)+frames/rate
        self.last_segment = segment

    def save(self):
        if not self.enabled:
            return
        with self.lock:
            record = {"response": self.id, "clock": "perf_counter", "origin": self.origin, "events": list(self.events)}
        record["first_phrase"] = self.first_phrase_summary()
        path = Path(__file__).resolve().parents[1]/"logs/ultron_speech.jsonl"
        try:
            with _write_lock:
                path.parent.mkdir(exist_ok=True)
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record)+"\n")
        except OSError as exc:
            logging.getLogger(__name__).warning("ULTRON timing log unavailable: %s", exc)


class TracedPCM(bytes):
    """A byte-compatible queue item whose slices retain diagnostic metadata."""
    def __new__(cls, data, trace=None, segment=None, *, articulation=None):
        obj = super().__new__(cls, data)
        obj.trace, obj.segment = trace, segment
        obj.articulation = articulation
        return obj

    def __getitem__(self, key):
        result = super().__getitem__(key)
        if isinstance(key, slice):
            reference = self.articulation[key] if self.articulation is not None else None
            return TracedPCM(result, self.trace, self.segment, articulation=reference)
        return result
