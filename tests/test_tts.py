"""Tests for the local pyttsx3 TTS wrapper and the frame-slicing used to
simulate a playback timeline for barge-in detection."""

from __future__ import annotations

from voice_rag_agent.tts import WavAudio, rms_energy_of_pcm, synthesize, synthesize_frames


def test_synthesize_produces_a_real_playable_wav_file(tmp_path):
    out_path = synthesize("Thank you for calling Nimbus support.", tmp_path / "out.wav")
    assert out_path.exists()
    audio = WavAudio.load(out_path)
    assert audio.duration_ms > 0
    assert len(audio.pcm) > 0
    assert audio.rms_energy() > 0  # actually contains sound, not silence


def test_synthesize_frames_covers_the_whole_clip_contiguously(tmp_path):
    audio, frames = synthesize_frames("This is a somewhat longer sentence for framing.", tmp_path / "out.wav", frame_ms=250)
    assert frames
    assert frames[0].start_ms == 0
    assert frames[-1].end_ms == audio.duration_ms
    # contiguous: each frame starts exactly where the previous one ended
    for prev, nxt in zip(frames, frames[1:]):
        assert nxt.start_ms == prev.end_ms


def test_rms_energy_of_pcm_zero_for_silence():
    silent_pcm = (0).to_bytes(2, "little", signed=True) * 1000
    assert rms_energy_of_pcm(silent_pcm) == 0.0


def test_rms_energy_of_pcm_positive_for_a_tone():
    import array
    import math

    samples = array.array("h", [int(10000 * math.sin(i / 5)) for i in range(1000)])
    assert rms_energy_of_pcm(samples.tobytes()) > 1000
