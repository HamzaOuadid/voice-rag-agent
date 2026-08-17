"""Tests for barge-in detection: real signal-energy analysis plus a real
STT confidence check, run against genuinely synthesized/recorded audio on a
simulated playback timeline (see bargein.py's module docstring for why a
simulated timeline is used instead of a live audio stream)."""

from __future__ import annotations

from voice_rag_agent.bargein import BargeInDetector, frame_rms_energy
from voice_rag_agent.tts import synthesize_frames

LATENCY_BUDGET_MS = 500  # spec section 14: "measured against a latency budget"


def test_frame_rms_energy_of_silent_frame_is_zero():
    from voice_rag_agent.tts import AudioFrame

    frame = AudioFrame(index=0, start_ms=0, end_ms=250, pcm=b"\x00\x00" * 100)
    assert frame_rms_energy(frame, sample_width=2) == 0.0


def test_genuine_interruption_stops_playback_within_latency_budget(tmp_path, interrupt_wav):
    """User story: "As a caller who interrupts mid-response, the agent
    stops talking and listens instead of talking over me." A real caller
    utterance arriving partway through agent playback must be detected and
    must stop the agent within the latency budget."""
    audio, frames = synthesize_frames(
        "Thank you for calling Nimbus support. Our business hours are Monday through "
        "Friday, eight AM to eight PM Eastern Time, and Saturday nine to five.",
        tmp_path / "agent_response.wav",
    )
    assert audio.duration_ms > 1500, "fixture response must be long enough for a mid-playback interrupt"

    interrupt_offset_ms = 800
    detector = BargeInDetector()
    outcome = detector.run(frames, audio.sample_width, interrupt_wav, interrupt_offset_ms)

    assert outcome.interrupted is True
    assert outcome.false_trigger_suppressed is False
    assert outcome.playback_stopped_at_ms is not None
    assert outcome.playback_stopped_at_ms >= interrupt_offset_ms
    assert outcome.reaction_latency_ms is not None
    assert outcome.reaction_latency_ms <= LATENCY_BUDGET_MS
    assert outcome.caller_transcript is not None
    assert outcome.caller_transcript.confident


def test_background_noise_does_not_falsely_trigger_barge_in(tmp_path, noise_wav):
    """Edge case (spec section 9): "Caller speaks over background noise --
    STT confidence should be checked before treating a false trigger as
    real speech." Loud noise alone (high energy, not intelligible speech)
    must not stop the agent mid-response."""
    audio, frames = synthesize_frames(
        "Thank you for calling Nimbus support. Our business hours are Monday through "
        "Friday, eight AM to eight PM Eastern Time, and Saturday nine to five.",
        tmp_path / "agent_response.wav",
    )

    detector = BargeInDetector()
    outcome = detector.run(frames, audio.sample_width, noise_wav, interrupt_offset_ms=800)

    assert outcome.interrupted is False
    assert outcome.false_trigger_suppressed is True
    assert outcome.playback_stopped_at_ms is None


def test_no_interruption_when_no_caller_audio_given(tmp_path):
    audio, frames = synthesize_frames("A short response.", tmp_path / "agent_response.wav")
    detector = BargeInDetector()
    outcome = detector.run(frames, audio.sample_width, interrupt_audio_path=None, interrupt_offset_ms=None)
    assert outcome.interrupted is False
    assert outcome.playback_stopped_at_ms is None
