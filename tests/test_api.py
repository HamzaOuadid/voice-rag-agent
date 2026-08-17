"""Tests for the FastAPI surface: the telephony webhook, the internal
answer() HTTP exposure, the non-streaming turn endpoint, and the WebSocket
streaming endpoint with partial transcripts (spec section 7's API contract)."""

from __future__ import annotations

import base64
import json
import wave

import pytest
from fastapi.testclient import TestClient

from voice_rag_agent import api
from voice_rag_agent.pipeline import VoiceAgentPipeline


@pytest.fixture
def client(kb_index_dir, tmp_path):
    pipeline = VoiceAgentPipeline(
        kb_index_dir=kb_index_dir, db_path=tmp_path / "calls.db", audio_out_dir=tmp_path / "audio_out"
    )
    api.set_pipeline(pipeline)
    return TestClient(api.app)


def test_voice_incoming_starts_a_call(client):
    resp = client.post("/voice/incoming", json={"caller_id": "+15551234567"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "in_progress"
    assert isinstance(body["call_id"], int)


def test_voice_end_sets_final_status(client):
    call_id = client.post("/voice/incoming", json={}).json()["call_id"]
    resp = client.post(f"/voice/{call_id}/end", json={"final_status": "completed"})
    assert resp.status_code == 200
    assert resp.json()["final_status"] == "completed"


def test_answer_endpoint_grounds_response_in_kb(client):
    resp = client.post("/answer", json={"transcript": "What are your customer support hours?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["source_ids"]
    assert "hours" in body["response_text"].lower() or "8" in body["response_text"]


def test_answer_endpoint_is_honest_when_out_of_domain(client):
    resp = client.post("/answer", json={"transcript": "What's the airspeed velocity of a swallow?"})
    body = resp.json()
    assert body["source_ids"] == []


def test_voice_turn_endpoint_full_round_trip(client, question_wav):
    call_id = client.post("/voice/incoming", json={}).json()["call_id"]
    with open(question_wav, "rb") as f:
        resp = client.post(
            f"/voice/{call_id}/turn",
            params={"turn_number": 1},
            files={"caller_audio": ("question.wav", f, "audio/wav")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["outcome"] == "answered"
    assert "hours" in body["transcript"].lower()
    assert body["source_ids"]


def test_voice_stream_websocket_pushes_partials_and_final(client, question_wav):
    call_id = client.post("/voice/incoming", json={}).json()["call_id"]

    # Extract the raw PCM payload (not the .wav container) plus its real
    # format, matching what a telephony provider's Media Streams protocol
    # sends -- raw audio frames, format declared out of band.
    with wave.open(str(question_wav), "rb") as wf:
        sample_rate, sample_width, channels = wf.getframerate(), wf.getsampwidth(), wf.getnchannels()
        pcm_bytes = wf.readframes(wf.getnframes())

    with client.websocket_connect(f"/voice/{call_id}/stream") as ws:
        # Send the whole clip's PCM as a couple of "media_chunk" frames to
        # exercise the incremental-partial-transcript path.
        midpoint = len(pcm_bytes) // 2
        ws.send_text(
            json.dumps(
                {
                    "event": "media_chunk",
                    "audio_b64": base64.b64encode(pcm_bytes[:midpoint]).decode(),
                    "sample_rate": sample_rate,
                    "sample_width": sample_width,
                    "channels": channels,
                }
            )
        )
        first_partial = ws.receive_json()
        assert first_partial["event"] == "partial_transcript"

        ws.send_text(json.dumps({"event": "media_chunk", "audio_b64": base64.b64encode(pcm_bytes[midpoint:]).decode()}))
        second_partial = ws.receive_json()
        assert second_partial["event"] == "partial_transcript"

        ws.send_text(json.dumps({"event": "end_of_turn", "turn_number": 1}))
        final = ws.receive_json()
        assert final["event"] == "final"
        assert final["outcome"] == "answered"
        assert final["source_ids"]
