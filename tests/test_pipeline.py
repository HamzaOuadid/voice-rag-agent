"""End-to-end pipeline tests: real caller .wav -> real STT -> real hybrid
retrieval -> deterministic answer synthesis -> real TTS, covering both user
stories and the edge cases from spec section 9. No LLM API key is
configured in this environment, so every test here exercises the
deterministic TemplateFallbackProvider -- the whole loop runs with zero
network dependency."""

from __future__ import annotations

import pytest

from voice_rag_agent.answer import NO_MATCH_RESPONSE
from voice_rag_agent.pipeline import NO_SPEECH_RESPONSE, UNINTELLIGIBLE_RESPONSE, VoiceAgentPipeline

LATENCY_BUDGET_MS = 500


@pytest.fixture
def pipeline(kb_index_dir, tmp_path):
    return VoiceAgentPipeline(kb_index_dir=kb_index_dir, db_path=tmp_path / "calls.db", audio_out_dir=tmp_path / "audio_out")


def test_grounded_answer_traceable_to_a_real_source(pipeline, question_wav):
    """User story: "As a caller, I get an answer grounded in the real
    knowledge base, not a hallucinated one." Acceptance criterion:
    responses include or are traceable to a retrieved source."""
    call_id = pipeline.start_call()
    result = pipeline.handle_turn(call_id, 1, question_wav)

    assert result.outcome == "answered"
    assert "hours" in result.transcript.lower()
    assert result.source_ids, "answer must be traceable to at least one retrieved source"

    # The response is not free-form model recall -- it's built from the
    # actual retrieved chunk's text, so it's traceable to that source.
    with pipeline.kb_index.connect() as conn:
        cited_chunk = pipeline.kb_index.get_chunks(conn, [result.source_ids[0]])[result.source_ids[0]]
    assert cited_chunk.text in result.response_text

    assert result.audio_out_path.exists()
    assert result.latency_ms > 0


def test_no_match_answers_honestly_instead_of_fabricating(pipeline, out_of_domain_wav):
    """Edge case: no relevant KB match -> honest "I don't know", not a
    fabricated answer."""
    call_id = pipeline.start_call()
    result = pipeline.handle_turn(call_id, 1, out_of_domain_wav)

    assert result.outcome == "no_match"
    assert result.source_ids == []
    assert result.response_text == NO_MATCH_RESPONSE


def test_silence_is_handled_without_fabricating_a_response(pipeline, silence_wav):
    call_id = pipeline.start_call()
    result = pipeline.handle_turn(call_id, 1, silence_wav)

    assert result.outcome == "no_speech"
    assert result.response_text == NO_SPEECH_RESPONSE
    assert result.source_ids == []


def test_unintelligible_audio_is_handled_distinctly_from_silence(pipeline, noise_wav):
    call_id = pipeline.start_call()
    result = pipeline.handle_turn(call_id, 1, noise_wav)

    assert result.outcome == "unintelligible"
    assert result.response_text == UNINTELLIGIBLE_RESPONSE
    assert result.outcome != "no_speech"  # distinguished from true silence


def test_turn_is_persisted_to_the_call_log(pipeline, question_wav):
    call_id = pipeline.start_call()
    pipeline.handle_turn(call_id, 1, question_wav)
    pipeline.end_call(call_id, "completed")

    with pipeline.log.connect() as conn:
        call_row = pipeline.log.get_call(conn, call_id)
        turns = pipeline.log.get_turns(conn, call_id)

    assert call_row["final_status"] == "completed"
    assert len(turns) == 1
    assert turns[0].outcome == "answered"
    assert turns[0].latency_end_of_speech_to_response_ms > 0


def test_call_drop_mid_turn_is_a_distinct_logged_outcome(pipeline, question_wav):
    """Edge case: a call that drops mid-turn must be logged as a distinct
    outcome, not conflated with a normal completed call."""
    call_id = pipeline.start_call()
    pipeline.handle_turn(call_id, 1, question_wav)
    # Simulate the caller's connection dropping before a second turn
    # completes/the call is cleanly ended -- the API layer's
    # WebSocketDisconnect handler does exactly this (see api.py).
    pipeline.end_call(call_id, "dropped")

    with pipeline.log.connect() as conn:
        call_row = pipeline.log.get_call(conn, call_id)
    assert call_row["final_status"] == "dropped"
    assert call_row["final_status"] != "completed"


def test_barge_in_interrupts_the_answer_within_latency_budget(pipeline, question_wav, interrupt_wav):
    """User story: "As a caller who interrupts mid-response, the agent
    stops talking and listens instead of talking over me," exercised
    through the full pipeline (not just the BargeInDetector unit)."""
    call_id = pipeline.start_call()
    result = pipeline.handle_turn(
        call_id,
        1,
        question_wav,
        interrupt_audio_path=interrupt_wav,
        interrupt_offset_ms=500,
    )

    assert result.interrupted is True
    assert result.bargein is not None
    assert result.bargein.reaction_latency_ms <= LATENCY_BUDGET_MS

    with pipeline.log.connect() as conn:
        turns = pipeline.log.get_turns(conn, call_id)
    assert turns[0].interrupted is True
