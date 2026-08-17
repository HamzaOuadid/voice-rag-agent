"""FastAPI surface implementing the spec's API/Interface Contract (section 7):

- POST /voice/incoming            -- telephony provider's call-start webhook
- WebSocket /voice/{call_id}/stream -- bidirectional audio, STT partials pushed
                                        as they arrive, final answer at the end
- POST /voice/{call_id}/turn       -- simpler non-streaming turn endpoint used
                                        by the CLI demo and most tests: upload
                                        one caller .wav, get back the full
                                        TurnResult as JSON
- POST /voice/{call_id}/end        -- end a call with an explicit final_status

There is no real Twilio account wired up here (this project has none of the
telephony-provider costs the spec's Risks section flags) -- `/voice/incoming`
is a realistic stand-in for what a Twilio "call started" webhook would hit,
and the WebSocket endpoint is a realistic stand-in for Twilio Media Streams:
both accept/produce the same shapes those providers use (base64-free raw PCM
chunks over the socket, JSON events for partials/finals), so swapping in a
real provider later is a matter of adding a translation layer at the edge,
not restructuring this module.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from voice_rag_agent import stt
from voice_rag_agent.pipeline import VoiceAgentPipeline

DEFAULT_KB_INDEX_DIR = os.environ.get("VOICE_RAG_KB_INDEX", "var/kb_index")
DEFAULT_DB_PATH = os.environ.get("VOICE_RAG_DB", "var/calls.db")

_pipeline: VoiceAgentPipeline | None = None


def get_pipeline() -> VoiceAgentPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = VoiceAgentPipeline(kb_index_dir=DEFAULT_KB_INDEX_DIR, db_path=DEFAULT_DB_PATH)
    return _pipeline


def set_pipeline(pipeline: VoiceAgentPipeline) -> None:
    """Test/CLI hook to inject a pipeline pointed at a temp KB/db instead of
    the module-level default."""
    global _pipeline
    _pipeline = pipeline


app = FastAPI(title="voice-rag-agent")


class IncomingCallRequest(BaseModel):
    caller_id: str | None = None


class IncomingCallResponse(BaseModel):
    call_id: int
    status: str


@app.post("/voice/incoming", response_model=IncomingCallResponse)
def voice_incoming(_body: IncomingCallRequest | None = None) -> IncomingCallResponse:
    """Telephony provider's call-start webhook: creates a `calls` row and
    returns the call_id the provider should reference for the rest of the
    call (subsequent turns / the WebSocket stream)."""
    pipeline = get_pipeline()
    call_id = pipeline.start_call()
    return IncomingCallResponse(call_id=call_id, status="in_progress")


class EndCallRequest(BaseModel):
    final_status: str = "completed"


@app.post("/voice/{call_id}/end")
def voice_end(call_id: int, body: EndCallRequest) -> dict:
    pipeline = get_pipeline()
    pipeline.end_call(call_id, final_status=body.final_status)
    return {"call_id": call_id, "final_status": body.final_status}


class TurnResponse(BaseModel):
    call_id: int
    turn_number: int
    transcript: str
    outcome: str
    response_text: str
    source_ids: list[int]
    latency_ms: float
    interrupted: bool


@app.post("/voice/{call_id}/turn", response_model=TurnResponse)
async def voice_turn(call_id: int, turn_number: int, caller_audio: UploadFile) -> TurnResponse:
    """Non-streaming turn: upload one caller .wav, get the full result back.
    This is what the CLI demo hits; the WebSocket endpoint below is the
    spec-mandated streaming variant."""
    pipeline = get_pipeline()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(await caller_audio.read())
        tmp_path = Path(tmp.name)
    try:
        result = pipeline.handle_turn(call_id, turn_number, tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    return TurnResponse(
        call_id=result.call_id,
        turn_number=result.turn_number,
        transcript=result.transcript,
        outcome=result.outcome,
        response_text=result.response_text,
        source_ids=result.source_ids,
        latency_ms=result.latency_ms,
        interrupted=result.interrupted,
    )


class AnswerRequest(BaseModel):
    transcript: str


class AnswerResponse(BaseModel):
    response_text: str
    source_ids: list[int]


@app.post("/answer", response_model=AnswerResponse)
def answer_endpoint(body: AnswerRequest) -> AnswerResponse:
    """HTTP exposure of the internal answer(transcript) -> {response_text,
    source_ids, audio_stream} contract from spec section 7 (audio_stream is
    omitted from the HTTP JSON response; it's available via the Python
    VoiceAgentPipeline.answer() method directly, or by fetching
    /voice/{call_id}/turn's synthesized audio)."""
    pipeline = get_pipeline()
    result = pipeline.answer(body.transcript)
    return AnswerResponse(response_text=result.response_text, source_ids=result.source_ids)


@app.websocket("/voice/{call_id}/stream")
async def voice_stream(websocket: WebSocket, call_id: int) -> None:
    """Bidirectional audio stream. Protocol (JSON control messages over the
    same socket, matching how Twilio Media Streams frames events):

      caller -> server: {"event": "media_chunk", "audio_b64": "...",
                          "sample_rate": 16000, "sample_width": 2, "channels": 1}  (repeated;
                          format fields optional after the first chunk, default 16kHz/16-bit/mono)
      caller -> server: {"event": "end_of_turn", "turn_number": N}
      server -> caller: {"event": "partial_transcript", "text": "..."}
      server -> caller: {"event": "final", "response_text": ..., "source_ids": [...], "outcome": ...}

    Partial transcripts are pushed by re-running STT on the audio
    accumulated so far each time a chunk arrives -- genuinely incremental
    (each partial reflects strictly more audio than the last, and is pushed
    before the caller's turn ends), if not a true low-latency streaming
    ASR decoder. See the README for what a production system would swap in
    (a real streaming ASR API) versus what's genuinely running here.
    """
    import base64
    import json

    await websocket.accept()
    pipeline = get_pipeline()
    buffer = bytearray()
    sample_rate, sample_width, channels = 16000, 2, 1

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)

            if msg["event"] == "media_chunk":
                sample_rate = msg.get("sample_rate", sample_rate)
                sample_width = msg.get("sample_width", sample_width)
                channels = msg.get("channels", channels)
                buffer.extend(base64.b64decode(msg["audio_b64"]))
                if len(buffer) > 0:
                    partial_path = _write_wav_from_pcm_chunks(buffer, sample_rate, sample_width, channels)
                    try:
                        partial = stt.transcribe(partial_path, model_size=pipeline.stt_model_size)
                        await websocket.send_json({"event": "partial_transcript", "text": partial.text})
                    finally:
                        Path(partial_path).unlink(missing_ok=True)

            elif msg["event"] == "end_of_turn":
                turn_number = msg["turn_number"]
                final_path = _write_wav_from_pcm_chunks(buffer, sample_rate, sample_width, channels)
                try:
                    result = pipeline.handle_turn(call_id, turn_number, final_path)
                finally:
                    Path(final_path).unlink(missing_ok=True)
                await websocket.send_json(
                    {
                        "event": "final",
                        "transcript": result.transcript,
                        "response_text": result.response_text,
                        "source_ids": result.source_ids,
                        "outcome": result.outcome,
                        "latency_ms": result.latency_ms,
                    }
                )
                buffer = bytearray()

    except WebSocketDisconnect:
        # Spec edge case: "Call drops mid-turn -- must be logged as a
        # distinct outcome, not conflated with a normal completed call."
        pipeline.end_call(call_id, final_status="dropped")


def _write_wav_from_pcm_chunks(pcm: bytes, sample_rate: int = 16000, sample_width: int = 2, channels: int = 1) -> Path:
    import wave

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(pcm))
    return Path(tmp.name)
