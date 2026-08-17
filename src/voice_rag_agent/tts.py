"""Text-to-speech via pyttsx3 (SAPI5 on Windows). Fully offline, no API key.

This is the "TTS streams the response back as audio" component from the
spec's architecture section. pyttsx3 does not expose a true incremental
streaming API (it renders to a complete buffer/file), so genuine chunked
network streaming is out of scope here -- instead, `synthesize_frames`
below cuts the *rendered* audio into fixed-duration frames and yields them
in order, which is what `bargein.py` uses to simulate a playback timeline
that can be interrupted mid-utterance. This is a documented simplification;
see the README for what a production telephony deployment would swap in.
"""

from __future__ import annotations

import array
import wave
from dataclasses import dataclass
from pathlib import Path

DEFAULT_RATE = 175


def rms_energy_of_pcm(pcm: bytes, sample_width: int = 2) -> float:
    """Root-mean-square energy of a raw 16-bit PCM buffer. Shared by
    WavAudio.rms_energy() (whole-clip) and bargein.py's frame-level check,
    so silence/noise/speech energy is always computed the same way."""
    if not pcm:
        return 0.0
    if sample_width != 2:
        raise ValueError(f"only 16-bit PCM is supported, got sample_width={sample_width}")
    usable = pcm[: len(pcm) - (len(pcm) % 2)]
    if not usable:
        return 0.0
    samples = array.array("h")
    samples.frombytes(usable)
    if not samples:
        return 0.0
    mean_sq = sum(s * s for s in samples) / len(samples)
    return mean_sq**0.5


def synthesize(text: str, out_path: str | Path, rate: int = DEFAULT_RATE) -> Path:
    """Render `text` to a .wav file at out_path using the local SAPI5 voice.
    Returns out_path."""
    import pyttsx3

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    engine = pyttsx3.init()
    try:
        engine.setProperty("rate", rate)
        engine.save_to_file(text, str(out_path))
        engine.runAndWait()
    finally:
        engine.stop()

    return out_path


@dataclass
class AudioFrame:
    index: int
    start_ms: int
    end_ms: int
    pcm: bytes


@dataclass
class WavAudio:
    sample_rate: int
    sample_width: int
    channels: int
    pcm: bytes

    @property
    def duration_ms(self) -> int:
        bytes_per_ms = self.sample_rate * self.sample_width * self.channels / 1000.0
        return int(len(self.pcm) / bytes_per_ms) if bytes_per_ms else 0

    def rms_energy(self) -> float:
        """Whole-clip RMS energy, used to tell genuine silence apart from
        noisy-but-unintelligible audio (both produce an empty/low-confidence
        STT transcript, but only one of them actually has acoustic energy)."""
        return rms_energy_of_pcm(self.pcm, self.sample_width)

    @classmethod
    def load(cls, path: str | Path) -> "WavAudio":
        with wave.open(str(path), "rb") as wf:
            return cls(
                sample_rate=wf.getframerate(),
                sample_width=wf.getsampwidth(),
                channels=wf.getnchannels(),
                pcm=wf.readframes(wf.getnframes()),
            )

    def frames(self, frame_ms: int = 250) -> list[AudioFrame]:
        """Split into consecutive fixed-duration frames covering the whole
        clip, in order. The last frame may be shorter than frame_ms."""
        bytes_per_ms = self.sample_rate * self.sample_width * self.channels / 1000.0
        frame_bytes = max(1, int(bytes_per_ms * frame_ms))
        out: list[AudioFrame] = []
        pos = 0
        idx = 0
        total = len(self.pcm)
        while pos < total:
            chunk = self.pcm[pos : pos + frame_bytes]
            start_ms = int(pos / bytes_per_ms) if bytes_per_ms else 0
            end_ms = int((pos + len(chunk)) / bytes_per_ms) if bytes_per_ms else 0
            out.append(AudioFrame(index=idx, start_ms=start_ms, end_ms=end_ms, pcm=chunk))
            pos += frame_bytes
            idx += 1
        return out


def synthesize_frames(text: str, out_path: str | Path, frame_ms: int = 250, rate: int = DEFAULT_RATE):
    """Synthesize `text` to out_path and return (WavAudio, list[AudioFrame])
    representing the agent's "streamed" playback timeline."""
    path = synthesize(text, out_path, rate=rate)
    audio = WavAudio.load(path)
    return audio, audio.frames(frame_ms=frame_ms)
