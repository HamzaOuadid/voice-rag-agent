"""Shared pytest fixtures: real generated .wav audio (via pyttsx3 offline
TTS) and a real hybrid-RAG KB index built from kb_docs/, both built once per
test session so the (genuinely slow -- model loading, TTS rendering)
fixture generation cost is paid once rather than once per test.

Every audio fixture here is produced by *running* the project's own TTS
engine or raw PCM synthesis -- none of it is hand-crafted/mocked audio, so
tests that feed these files through `stt.transcribe()` are exercising a
real TTS -> STT round trip, not a stub.
"""

from __future__ import annotations

import random
import struct
import wave
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
KB_DOCS_DIR = REPO_ROOT / "kb_docs"


@pytest.fixture(scope="session")
def audio_dir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("audio_fixtures")


@pytest.fixture(scope="session")
def question_wav(audio_dir) -> Path:
    """A real synthesized clip of an in-domain question."""
    from voice_rag_agent import tts

    return tts.synthesize("What are your customer support hours?", audio_dir / "question.wav")


@pytest.fixture(scope="session")
def out_of_domain_wav(audio_dir) -> Path:
    """A real synthesized clip of a question with no answer in the KB."""
    from voice_rag_agent import tts

    return tts.synthesize("What is the weather like on Mars today?", audio_dir / "out_of_domain.wav")


@pytest.fixture(scope="session")
def interrupt_wav(audio_dir) -> Path:
    """A real synthesized clip of a caller interruption."""
    from voice_rag_agent import tts

    return tts.synthesize("Wait, actually, never mind that.", audio_dir / "interrupt.wav")


@pytest.fixture(scope="session")
def silence_wav(audio_dir) -> Path:
    """A genuinely silent (all-zero-sample) 2-second 16kHz mono clip."""
    path = audio_dir / "silence.wav"
    sample_rate = 16000
    n_samples = sample_rate * 2
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<%dh" % n_samples, *([0] * n_samples)))
    return path


@pytest.fixture(scope="session")
def noise_wav(audio_dir) -> Path:
    """Genuine random white noise, 2 seconds at 16kHz mono -- has real
    acoustic energy but is not speech, so STT should neither transcribe it
    confidently nor confuse it with silence."""
    path = audio_dir / "noise.wav"
    sample_rate = 16000
    n_samples = sample_rate * 2
    rng = random.Random(42)
    samples = [rng.randint(-8000, 8000) for _ in range(n_samples)]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<%dh" % len(samples), *samples))
    return path


@pytest.fixture(scope="session")
def garbled_wav(audio_dir, question_wav) -> Path:
    """Real synthesized speech heavily corrupted with real random noise --
    high acoustic energy, but not cleanly transcribable. Used for the
    "unintelligible audio" edge case, distinct from both clean speech and
    pure silence."""
    path = audio_dir / "garbled.wav"
    with wave.open(str(question_wav), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        speech = struct.unpack("<%dh" % n, wf.readframes(n))

    rng = random.Random(7)
    noisy = []
    for s in speech:
        noise = rng.randint(-16000, 16000)
        v = s * 0.15 + noise * 1.5
        v = max(-32768, min(32767, int(v)))
        noisy.append(v)

    with wave.open(str(path), "wb") as wf2:
        wf2.setnchannels(1)
        wf2.setsampwidth(2)
        wf2.setframerate(sr)
        wf2.writeframes(struct.pack("<%dh" % len(noisy), *noisy))
    return path


@pytest.fixture(scope="session")
def kb_index_dir(tmp_path_factory):
    """A real hybrid-RAG index built from the project's actual kb_docs/
    fixtures (sentence-transformer embeddings + BM25), shared read-only
    across the whole test session."""
    from voice_rag_agent.kb.ingest import build_index

    index_dir = tmp_path_factory.mktemp("kb_index")
    build_index(KB_DOCS_DIR, index_dir)
    return index_dir
