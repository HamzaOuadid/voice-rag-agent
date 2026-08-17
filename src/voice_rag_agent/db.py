"""SQLite persistence for the `calls` / `call_turns` data model from the spec.

    calls (id, start_time, end_time, final_status)
    call_turns (call_id, turn_number, caller_transcript, agent_response,
                retrieved_source_ids, latency_end_of_speech_to_response_ms,
                interrupted bool)
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    start_time TEXT NOT NULL,
    end_time TEXT,
    final_status TEXT NOT NULL DEFAULT 'in_progress'
);

CREATE TABLE IF NOT EXISTS call_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id INTEGER NOT NULL REFERENCES calls(id),
    turn_number INTEGER NOT NULL,
    caller_transcript TEXT,
    agent_response TEXT,
    retrieved_source_ids TEXT NOT NULL DEFAULT '[]',
    latency_end_of_speech_to_response_ms REAL,
    interrupted INTEGER NOT NULL DEFAULT 0,
    outcome TEXT NOT NULL DEFAULT 'answered'
);
"""

# final_status values: in_progress, completed, dropped, error
# outcome values (per call_turn): answered, no_match, no_speech, unintelligible


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class CallTurn:
    id: int
    call_id: int
    turn_number: int
    caller_transcript: str | None
    agent_response: str | None
    retrieved_source_ids: list[int] = field(default_factory=list)
    latency_end_of_speech_to_response_ms: float | None = None
    interrupted: bool = False
    outcome: str = "answered"


class CallLog:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)

    def init(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def start_call(self, conn: sqlite3.Connection) -> int:
        cur = conn.execute(
            "INSERT INTO calls (start_time, final_status) VALUES (?, ?)",
            (_now(), "in_progress"),
        )
        conn.commit()
        return cur.lastrowid

    def end_call(self, conn: sqlite3.Connection, call_id: int, final_status: str) -> None:
        conn.execute(
            "UPDATE calls SET end_time = ?, final_status = ? WHERE id = ?",
            (_now(), final_status, call_id),
        )
        conn.commit()

    def get_call(self, conn: sqlite3.Connection, call_id: int) -> sqlite3.Row | None:
        return conn.execute("SELECT * FROM calls WHERE id = ?", (call_id,)).fetchone()

    def add_turn(self, conn: sqlite3.Connection, turn: CallTurn) -> int:
        cur = conn.execute(
            """
            INSERT INTO call_turns (
                call_id, turn_number, caller_transcript, agent_response,
                retrieved_source_ids, latency_end_of_speech_to_response_ms,
                interrupted, outcome
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                turn.call_id,
                turn.turn_number,
                turn.caller_transcript,
                turn.agent_response,
                json.dumps(turn.retrieved_source_ids),
                turn.latency_end_of_speech_to_response_ms,
                int(turn.interrupted),
                turn.outcome,
            ),
        )
        conn.commit()
        return cur.lastrowid

    def get_turns(self, conn: sqlite3.Connection, call_id: int) -> list[CallTurn]:
        rows = conn.execute(
            "SELECT * FROM call_turns WHERE call_id = ? ORDER BY turn_number", (call_id,)
        ).fetchall()
        return [
            CallTurn(
                id=r["id"],
                call_id=r["call_id"],
                turn_number=r["turn_number"],
                caller_transcript=r["caller_transcript"],
                agent_response=r["agent_response"],
                retrieved_source_ids=json.loads(r["retrieved_source_ids"]),
                latency_end_of_speech_to_response_ms=r["latency_end_of_speech_to_response_ms"],
                interrupted=bool(r["interrupted"]),
                outcome=r["outcome"],
            )
            for r in rows
        ]
