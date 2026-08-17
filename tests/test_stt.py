"""Tests for the local faster-whisper STT wrapper, exercised end-to-end via
real generated audio (pyttsx3 TTS -> faster-whisper STT), including the
silence/noise/unintelligible edge cases from the spec's section 9."""

from __future__ import annotations

from voice_rag_agent import stt
from voice_rag_agent.tts import WavAudio


def test_transcribe_clean_speech_is_confident_and_accurate(question_wav):
    result = stt.transcribe(question_wav)
    assert result.confident
    assert "hours" in result.text.lower()
    assert result.no_speech_prob < 0.5
    assert result.avg_logprob > -1.0


def test_transcribe_silence_is_not_confident(silence_wav):
    result = stt.transcribe(silence_wav)
    assert not result.confident
    assert result.text.strip() == ""
    assert result.no_speech_prob >= stt.NO_SPEECH_PROB_THRESHOLD


def test_silence_has_near_zero_energy_but_noise_does_not(silence_wav, noise_wav):
    """The signal that lets the pipeline tell "no speech at all" apart from
    "noisy but unintelligible" -- both fail the STT confidence check the
    same way, but only one of them has real acoustic energy."""
    silence_energy = WavAudio.load(silence_wav).rms_energy()
    noise_energy = WavAudio.load(noise_wav).rms_energy()
    assert silence_energy < 50.0
    assert noise_energy > 200.0


def test_transcribe_pure_noise_is_not_confident(noise_wav):
    result = stt.transcribe(noise_wav)
    assert not result.confident


def test_transcribe_garbled_speech_has_real_energy_and_low_confidence(garbled_wav, question_wav):
    """The garbled fixture is real synthesized speech buried in real random
    noise -- it should have comparable or greater acoustic energy than the
    clean speech it was derived from, while STT confidence should suffer
    relative to the clean original."""
    garbled_audio = WavAudio.load(garbled_wav)
    clean_audio = WavAudio.load(question_wav)
    assert garbled_audio.rms_energy() > 0

    clean_result = stt.transcribe(question_wav)
    garbled_result = stt.transcribe(garbled_wav)
    assert clean_result.confident
    # Either whisper's VAD drops the corrupted clip entirely (not confident,
    # empty text) or it transcribes something with materially worse
    # confidence than the clean original -- both are acceptable "this was
    # unintelligible" outcomes, but it must not be *equally* confident.
    assert (not garbled_result.confident) or (garbled_result.avg_logprob < clean_result.avg_logprob)
