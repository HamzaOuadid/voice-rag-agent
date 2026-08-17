"""Tests for the SQLite calls/call_turns persistence layer (data model per
spec section 6)."""

from __future__ import annotations

from voice_rag_agent.db import CallLog, CallTurn


def test_start_and_end_call_tracks_status(tmp_path):
    log = CallLog(tmp_path / "calls.db")
    log.init()

    with log.connect() as conn:
        call_id = log.start_call(conn)
        row = log.get_call(conn, call_id)
        assert row["final_status"] == "in_progress"
        assert row["end_time"] is None

        log.end_call(conn, call_id, "completed")
        row = log.get_call(conn, call_id)
        assert row["final_status"] == "completed"
        assert row["end_time"] is not None


def test_call_drop_is_a_distinct_final_status_from_completed(tmp_path):
    """Edge case (spec section 9): a call that drops mid-turn must be
    logged as a distinct outcome, not conflated with a normal completed
    call."""
    log = CallLog(tmp_path / "calls.db")
    log.init()

    with log.connect() as conn:
        completed_call = log.start_call(conn)
        log.end_call(conn, completed_call, "completed")

        dropped_call = log.start_call(conn)
        log.end_call(conn, dropped_call, "dropped")

        assert log.get_call(conn, completed_call)["final_status"] == "completed"
        assert log.get_call(conn, dropped_call)["final_status"] == "dropped"
        assert log.get_call(conn, completed_call)["final_status"] != log.get_call(conn, dropped_call)["final_status"]


def test_add_and_get_turns_round_trips_all_fields(tmp_path):
    log = CallLog(tmp_path / "calls.db")
    log.init()

    with log.connect() as conn:
        call_id = log.start_call(conn)
        log.add_turn(
            conn,
            CallTurn(
                id=0,
                call_id=call_id,
                turn_number=1,
                caller_transcript="What are your hours?",
                agent_response="8am to 8pm ET.",
                retrieved_source_ids=[3, 7],
                latency_end_of_speech_to_response_ms=812.5,
                interrupted=False,
                outcome="answered",
            ),
        )
        log.add_turn(
            conn,
            CallTurn(
                id=0,
                call_id=call_id,
                turn_number=2,
                caller_transcript="Never mind",
                agent_response="Understood.",
                retrieved_source_ids=[],
                latency_end_of_speech_to_response_ms=200.0,
                interrupted=True,
                outcome="answered",
            ),
        )

        turns = log.get_turns(conn, call_id)

    assert len(turns) == 2
    assert turns[0].turn_number == 1
    assert turns[0].retrieved_source_ids == [3, 7]
    assert turns[0].interrupted is False
    assert turns[1].interrupted is True
    assert turns[1].retrieved_source_ids == []
