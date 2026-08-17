"""End-to-end orchestrator: caller audio -> STT -> hybrid retrieval ->
answer synthesis -> TTS, with latency measurement, barge-in handling, call
persistence, and the edge cases from the spec's section 9.

Latency measurement note: `latency_end_of_speech_to_response_ms` is
measured from the moment STT transcription starts (the closest available
proxy for "end of speech" when working from a pre-recorded file rather than
a live mic stream that would give a true end-of-speech timestamp via VAD)
to the moment the response text and source citations are finalized -- i.e.
the point at which a real streaming-TTS engine would start speaking.
pyttsx3 itself is not a streaming engine (it renders a complete file), so
the wall-clock time spent actually rendering that file is tracked
separately (`tts_render_ms`) and is NOT included in the persisted latency
metric, since that field measures decision latency, not playback-engine
overhead. Both numbers are logged; see the README for the honest breakdown.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from voice_rag_agent import stt, tts
from voice_rag_agent.answer import AnswerProvider, Passage, get_provider
from voice_rag_agent.bargein import BargeInDetector, BargeInOutcome
from voice_rag_agent.db import CallLog, CallTurn
from voice_rag_agent.kb.retrieve import HybridRetriever, load_hybrid_retriever
from voice_rag_agent.kb.storage import KBIndex

# Cosine similarity (dense retriever, MiniLM embeddings) below which the top
# hit is treated as "not actually relevant" rather than the best of a bad
# lot. Calibrated in tests/test_pipeline.py against real in-domain vs.
# clearly-out-of-domain questions against the Nimbus KB fixture.
RETRIEVAL_CONFIDENCE_THRESHOLD = 0.30

# Whole-clip RMS energy (16-bit PCM scale) below which a non-transcribable
# clip is classified as genuine silence rather than unintelligible audio.
# Calibrated in tests/test_stt.py against real fixtures: a true-silence clip
# measures ~0, synthesized speech ~2600, and injected noise ~4600+ -- both
# comfortably above this threshold, both clearly not "nothing happened."
SILENCE_ENERGY_THRESHOLD = 200.0

NO_SPEECH_RESPONSE = "I'm sorry, I didn't catch that. Could you repeat your question?"
UNINTELLIGIBLE_RESPONSE = "Sorry, that didn't come through clearly. Could you say that again?"


@dataclass
class AnswerResult:
    """Return shape for the internal answer() call from the spec's API
    contract: answer(transcript: str) -> {response_text, source_ids, audio_stream}"""

    response_text: str
    source_ids: list[int]
    audio_stream: bytes | None


@dataclass
class TurnResult:
    call_id: int
    turn_number: int
    transcript: str
    outcome: str  # answered | no_match | no_speech | unintelligible
    response_text: str
    source_ids: list[int]
    audio_out_path: Path | None
    latency_ms: float
    tts_render_ms: float
    interrupted: bool
    bargein: BargeInOutcome | None


class VoiceAgentPipeline:
    def __init__(
        self,
        kb_index_dir: str | Path,
        db_path: str | Path,
        stt_model_size: str = "tiny",
        provider: AnswerProvider | None = None,
        audio_out_dir: str | Path | None = None,
    ):
        self.kb_index = KBIndex(kb_index_dir)
        self.retriever: HybridRetriever = load_hybrid_retriever(self.kb_index)
        self.log = CallLog(db_path)
        self.log.init()
        self.stt_model_size = stt_model_size
        self.provider = provider or get_provider()
        self.audio_out_dir = Path(audio_out_dir) if audio_out_dir else Path(db_path).parent / "audio_out"
        self.audio_out_dir.mkdir(parents=True, exist_ok=True)
        self.bargein_detector = BargeInDetector(stt_model_size=stt_model_size)

    # -- call lifecycle -----------------------------------------------

    def start_call(self) -> int:
        with self.log.connect() as conn:
            return self.log.start_call(conn)

    def end_call(self, call_id: int, final_status: str = "completed") -> None:
        with self.log.connect() as conn:
            self.log.end_call(conn, call_id, final_status)

    # -- internal answer() per the API contract ------------------------

    def answer(self, transcript: str) -> AnswerResult:
        result = self.retriever.search(transcript, top_k=3)
        if not result.hits or result.top_dense_similarity < RETRIEVAL_CONFIDENCE_THRESHOLD:
            from voice_rag_agent.answer import NO_MATCH_RESPONSE

            return AnswerResult(response_text=NO_MATCH_RESPONSE, source_ids=[], audio_stream=None)

        with self.kb_index.connect() as conn:
            chunk_ids = [cid for cid, _ in result.hits]
            records = self.kb_index.get_chunks(conn, chunk_ids)

        passages = [
            Passage(chunk_id=cid, text=records[cid].text, title=records[cid].title, source_path=records[cid].source_path)
            for cid, _ in result.hits
            if cid in records
        ]
        response_text = self.provider.synthesize(transcript, passages)
        return AnswerResult(response_text=response_text, source_ids=[p.chunk_id for p in passages], audio_stream=None)

    # -- full turn: STT -> RAG -> TTS (+ optional barge-in) -------------

    def handle_turn(
        self,
        call_id: int,
        turn_number: int,
        caller_audio_path: str | Path,
        interrupt_audio_path: str | Path | None = None,
        interrupt_offset_ms: int | None = None,
    ) -> TurnResult:
        t0 = time.monotonic()
        transcript_result = stt.transcribe(caller_audio_path, model_size=self.stt_model_size)

        if not transcript_result.confident:
            # Both silence and noisy-but-unintelligible audio fail the STT
            # confidence check the same way (empty transcript, no_speech_prob
            # near 1.0), so they're told apart by whether the clip actually
            # has acoustic energy: true silence measures near-zero RMS, noise
            # does not. See SILENCE_ENERGY_THRESHOLD's calibration note above.
            energy = tts.WavAudio.load(caller_audio_path).rms_energy()
            outcome = "no_speech" if energy < SILENCE_ENERGY_THRESHOLD else "unintelligible"
            response_text = NO_SPEECH_RESPONSE if outcome == "no_speech" else UNINTELLIGIBLE_RESPONSE
            latency_ms = (time.monotonic() - t0) * 1000
            audio_out_path, tts_render_ms = self._synthesize_response(call_id, turn_number, response_text)
            self._persist_turn(
                call_id, turn_number, transcript_result.text, response_text, [], latency_ms, False, outcome
            )
            return TurnResult(
                call_id=call_id,
                turn_number=turn_number,
                transcript=transcript_result.text,
                outcome=outcome,
                response_text=response_text,
                source_ids=[],
                audio_out_path=audio_out_path,
                latency_ms=latency_ms,
                tts_render_ms=tts_render_ms,
                interrupted=False,
                bargein=None,
            )

        answer_result = self.answer(transcript_result.text)
        outcome = "answered" if answer_result.source_ids else "no_match"
        latency_ms = (time.monotonic() - t0) * 1000  # response text/citations finalized here

        audio_out_path, tts_render_ms = self._synthesize_response(call_id, turn_number, answer_result.response_text)

        interrupted = False
        bargein_outcome: BargeInOutcome | None = None
        if interrupt_audio_path is not None:
            wav = tts.WavAudio.load(audio_out_path)
            frames = wav.frames()
            bargein_outcome = self.bargein_detector.run(
                frames, wav.sample_width, interrupt_audio_path, interrupt_offset_ms
            )
            interrupted = bargein_outcome.interrupted

        self._persist_turn(
            call_id,
            turn_number,
            transcript_result.text,
            answer_result.response_text,
            answer_result.source_ids,
            latency_ms,
            interrupted,
            outcome,
        )

        return TurnResult(
            call_id=call_id,
            turn_number=turn_number,
            transcript=transcript_result.text,
            outcome=outcome,
            response_text=answer_result.response_text,
            source_ids=answer_result.source_ids,
            audio_out_path=audio_out_path,
            latency_ms=latency_ms,
            tts_render_ms=tts_render_ms,
            interrupted=interrupted,
            bargein=bargein_outcome,
        )

    # -- helpers --------------------------------------------------------

    def _synthesize_response(self, call_id: int, turn_number: int, text: str) -> tuple[Path, float]:
        out_path = self.audio_out_dir / f"call{call_id}_turn{turn_number}_response.wav"
        t0 = time.monotonic()
        tts.synthesize(text, out_path)
        render_ms = (time.monotonic() - t0) * 1000
        return out_path, render_ms

    def _persist_turn(
        self,
        call_id: int,
        turn_number: int,
        transcript: str,
        response_text: str,
        source_ids: list[int],
        latency_ms: float,
        interrupted: bool,
        outcome: str,
    ) -> None:
        with self.log.connect() as conn:
            self.log.add_turn(
                conn,
                CallTurn(
                    id=0,
                    call_id=call_id,
                    turn_number=turn_number,
                    caller_transcript=transcript,
                    agent_response=response_text,
                    retrieved_source_ids=source_ids,
                    latency_end_of_speech_to_response_ms=latency_ms,
                    interrupted=interrupted,
                    outcome=outcome,
                ),
            )
