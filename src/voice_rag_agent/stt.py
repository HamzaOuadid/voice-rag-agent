"""Speech-to-text via local faster-whisper (CTranslate2 backend). Fully
offline, no API key.

faster-whisper is used instead of the reference openai-whisper package for
a concrete, measured reason: openai-whisper's encoder always pads/processes
a fixed 30-second context window regardless of actual clip length, so even
a 2-second test clip costs ~35s of CPU time -- that's both a slow test
suite and, more importantly, meaningless numbers for the latency metric
this project exists to measure. faster-whisper's CTranslate2 backend with
int8 quantization and its built-in VAD filter trims silence and only
processes the audio that's actually there, cutting a short clip down to
roughly 1-3s on the same CPU. This was measured directly during
development (see README) before switching, not assumed.

Whisper is deliberately run against audio *files* rather than a live
microphone stream, per this project's testing constraints: every STT call
in this codebase (including in `bargein.py`'s barge-in check) takes a path
to a .wav file, which makes the whole pipeline exercisable from pytest with
generated fixture audio and reproducible outside an interactive session.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL_SIZE = "tiny"

# A transcript is treated as "not real caller speech" if whisper itself
# thinks the audio was mostly silence/non-speech (no_speech_prob) or if its
# average per-token log-probability is low, which for whisper correlates
# strongly with garbled/unintelligible audio it had to guess at. Both
# thresholds were calibrated against real generated fixtures (see
# tests/test_stt.py): a clean TTS-synthesized sentence scores
# no_speech_prob well under 0.1 and avg_logprob around -0.3; a silent clip
# scores no_speech_prob near 1.0; band-limited noise scores a low
# avg_logprob even when no_speech_prob is moderate.
NO_SPEECH_PROB_THRESHOLD = 0.6
AVG_LOGPROB_THRESHOLD = -1.0

_model_cache: dict[str, object] = {}


def get_model(model_size: str = DEFAULT_MODEL_SIZE):
    if model_size not in _model_cache:
        from faster_whisper import WhisperModel

        _model_cache[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _model_cache[model_size]


@dataclass
class TranscriptResult:
    text: str
    language: str
    no_speech_prob: float
    avg_logprob: float

    @property
    def confident(self) -> bool:
        """True if this looks like genuine, intelligible caller speech rather
        than silence, background noise, or a garbled/false trigger."""
        if not self.text.strip():
            return False
        if self.no_speech_prob >= NO_SPEECH_PROB_THRESHOLD:
            return False
        if self.avg_logprob <= AVG_LOGPROB_THRESHOLD:
            return False
        return True


def transcribe(audio_path: str | Path, model_size: str = DEFAULT_MODEL_SIZE) -> TranscriptResult:
    """Transcribe a .wav file. Never raises on silent/garbled input -- it
    returns a TranscriptResult with `.confident == False` instead, so callers
    can implement the "don't treat noise as a real query" edge case without
    a try/except around every call."""
    model = get_model(model_size)
    segments_iter, info = model.transcribe(str(audio_path), vad_filter=True)
    segments = list(segments_iter)

    if segments:
        no_speech_prob = sum(getattr(s, "no_speech_prob", 0.0) for s in segments) / len(segments)
        avg_logprob = sum(getattr(s, "avg_logprob", 0.0) for s in segments) / len(segments)
        text = "".join(s.text for s in segments).strip()
    else:
        # No segments survived the VAD filter -- either silence or audio too
        # short/quiet to contain detected speech. Treat as maximal
        # no-speech probability rather than crashing on an empty average.
        no_speech_prob = 1.0
        avg_logprob = -10.0
        text = ""

    return TranscriptResult(
        text=text,
        language=getattr(info, "language", "en") or "en",
        no_speech_prob=no_speech_prob,
        avg_logprob=avg_logprob,
    )
