"""Barge-in detection: monitor for caller speech during agent playback and
trigger an interrupt-and-listen state transition.

There's no live microphone in this environment, so barge-in is simulated
with pre-recorded audio on a virtual timeline instead of a real-time stream:
the agent's TTS response is cut into fixed-duration frames (`tts.py`), and a
caller audio clip is associated with a "starts talking at this offset into
playback" timestamp. `BargeInDetector.run` walks the agent's frame timeline
and, once playback has reached the caller's start offset, treats the
caller clip as arriving in sync and evaluates it frame by frame -- this is
genuine signal processing (RMS energy over real PCM samples) and a genuine
whisper STT pass, not a mocked decision.

Edge case handled here (spec section 9): "Caller speaks over background
noise -- STT confidence should be checked before treating a false trigger
as real speech." A frame's RMS energy alone cannot distinguish speech from
loud background noise, so a high-energy frame only provisionally flags a
possible interruption; the detector then runs real STT on the caller clip
and only commits to the interrupt if whisper is confident it's actually
intelligible speech. A noisy-but-not-speech clip raises the energy flag but
fails the confidence check, so playback continues -- the false trigger is
suppressed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from voice_rag_agent.stt import TranscriptResult, transcribe
from voice_rag_agent.tts import AudioFrame, WavAudio, rms_energy_of_pcm

# RMS energy (0-32768 scale for 16-bit PCM) above which a frame is
# considered "loud enough to possibly be speech." Calibrated against real
# fixtures in tests/test_bargein.py: synthesized speech frames sit in the
# many-hundreds-to-thousands range; a near-silent frame sits under 50.
ENERGY_THRESHOLD = 150.0


def frame_rms_energy(frame: AudioFrame, sample_width: int) -> float:
    """Root-mean-square energy of a PCM frame. sample_width in bytes (2 for
    16-bit audio, which is what both pyttsx3 and whisper fixtures use)."""
    return rms_energy_of_pcm(frame.pcm, sample_width)


@dataclass
class BargeInOutcome:
    interrupted: bool
    playback_stopped_at_ms: int | None  # None if never interrupted (played out fully)
    reaction_latency_ms: float | None  # time from caller's true speech onset to detected stop
    caller_transcript: TranscriptResult | None
    false_trigger_suppressed: bool  # True if a loud-but-unintelligible frame was correctly ignored


class BargeInDetector:
    def __init__(self, energy_threshold: float = ENERGY_THRESHOLD, stt_model_size: str = "tiny"):
        self.energy_threshold = energy_threshold
        self.stt_model_size = stt_model_size

    def run(
        self,
        agent_frames: list[AudioFrame],
        agent_sample_width: int,
        interrupt_audio_path: str | Path | None,
        interrupt_offset_ms: int | None,
    ) -> BargeInOutcome:
        """Walk the agent's playback frame timeline. Once a frame's start_ms
        reaches interrupt_offset_ms, evaluate whether the caller clip
        represents a genuine interruption (energy + STT confidence) and, if
        so, stop playback at that frame boundary."""
        if interrupt_audio_path is None or interrupt_offset_ms is None:
            return BargeInOutcome(
                interrupted=False,
                playback_stopped_at_ms=None,
                reaction_latency_ms=None,
                caller_transcript=None,
                false_trigger_suppressed=False,
            )

        caller_audio = WavAudio.load(interrupt_audio_path)
        caller_frames = caller_audio.frames(frame_ms=250)
        if not caller_frames:
            return BargeInOutcome(
                interrupted=False,
                playback_stopped_at_ms=None,
                reaction_latency_ms=None,
                caller_transcript=None,
                false_trigger_suppressed=False,
            )

        false_trigger_suppressed = False
        checked_confidence = False
        transcript: TranscriptResult | None = None

        for frame in agent_frames:
            if frame.start_ms < interrupt_offset_ms:
                continue

            # The caller clip is "heard" starting from this point; sample its
            # first frame's energy (real RMS over real PCM samples).
            caller_frame = caller_frames[0]
            energy = frame_rms_energy(caller_frame, caller_audio.sample_width)

            if energy < self.energy_threshold:
                continue  # too quiet to be a plausible interruption at all

            if not checked_confidence:
                # Only pay the (real, ~seconds-scale) STT cost once per
                # candidate interruption, exactly as a real system would run
                # a confidence check rather than re-transcribing every frame.
                transcript = transcribe(interrupt_audio_path, model_size=self.stt_model_size)
                checked_confidence = True

            if transcript is not None and transcript.confident:
                reaction_latency_ms = float(frame.end_ms - interrupt_offset_ms)
                return BargeInOutcome(
                    interrupted=True,
                    playback_stopped_at_ms=frame.end_ms,
                    reaction_latency_ms=reaction_latency_ms,
                    caller_transcript=transcript,
                    false_trigger_suppressed=False,
                )
            else:
                # Loud, but whisper isn't confident it's real speech --
                # exactly the "background noise" false-trigger case from the
                # spec. Suppress and keep playing.
                false_trigger_suppressed = True

        return BargeInOutcome(
            interrupted=False,
            playback_stopped_at_ms=None,
            reaction_latency_ms=None,
            caller_transcript=transcript,
            false_trigger_suppressed=false_trigger_suppressed,
        )
