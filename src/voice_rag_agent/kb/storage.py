"""SQLite-backed storage for knowledge-base documents, chunks, and chunk
embeddings.

SQLite (not Postgres+pgvector) is the storage engine here for the same
reason as the sibling `ragbench` project: it needs no server process, which
keeps ingestion a one-command, zero-config operation, and Docker Desktop is
not available in this environment anyway. Swapping in pgvector later would
only touch this module's I/O -- the retriever interfaces in `retrieve.py`
are storage-agnostic.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_path TEXT NOT NULL,
    title TEXT NOT NULL,
    raw_text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id),
    text TEXT NOT NULL,
    position INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS chunk_embeddings (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id),
    embedding BLOB NOT NULL,
    dim INTEGER NOT NULL,
    model_name TEXT NOT NULL
);
"""


@dataclass
class IndexMeta:
    model_name: str


@dataclass
class ChunkRecord:
    id: int
    document_id: int
    text: str
    position: int
    source_path: str
    title: str


class KBIndex:
    """A voice-rag-agent knowledge-base index directory: index.db + meta.json
    + bm25.pkl (written by `sparse.py`)."""

    def __init__(self, index_dir: str | Path):
        self.index_dir = Path(index_dir)
        self.db_path = self.index_dir / "index.db"
        self.meta_path = self.index_dir / "meta.json"
        self.bm25_path = self.index_dir / "bm25.pkl"

    def init(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    def exists(self) -> bool:
        return self.db_path.exists() and self.meta_path.exists() and self.bm25_path.exists()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def write_meta(self, meta: IndexMeta) -> None:
        self.meta_path.write_text(json.dumps({"model_name": meta.model_name}), encoding="utf-8")

    def read_meta(self) -> IndexMeta:
        data = json.loads(self.meta_path.read_text(encoding="utf-8"))
        return IndexMeta(**data)

    def add_document(self, conn: sqlite3.Connection, source_path: str, title: str, raw_text: str) -> int:
        cur = conn.execute(
            "INSERT INTO documents (source_path, title, raw_text) VALUES (?, ?, ?)",
            (source_path, title, raw_text),
        )
        return cur.lastrowid

    def add_chunk(
        self,
        conn: sqlite3.Connection,
        document_id: int,
        text: str,
        position: int,
        embedding: np.ndarray,
        model_name: str,
    ) -> int:
        cur = conn.execute(
            "INSERT INTO chunks (document_id, text, position) VALUES (?, ?, ?)",
            (document_id, text, position),
        )
        chunk_id = cur.lastrowid
        vec = np.asarray(embedding, dtype=np.float32)
        conn.execute(
            "INSERT INTO chunk_embeddings (chunk_id, embedding, dim, model_name) VALUES (?, ?, ?, ?)",
            (chunk_id, vec.tobytes(), vec.shape[0], model_name),
        )
        return chunk_id

    def all_chunks(self, conn: sqlite3.Connection) -> list[sqlite3.Row]:
        return conn.execute(
            """
            SELECT chunks.id AS id, chunks.document_id AS document_id, chunks.text AS text,
                   chunks.position AS position, documents.source_path AS source_path,
                   documents.title AS title
            FROM chunks JOIN documents ON documents.id = chunks.document_id
            ORDER BY chunks.id
            """
        ).fetchall()

    def get_chunks(self, conn: sqlite3.Connection, chunk_ids: list[int]) -> dict[int, ChunkRecord]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = conn.execute(
            f"""
            SELECT chunks.id AS id, chunks.document_id AS document_id, chunks.text AS text,
                   chunks.position AS position, documents.source_path AS source_path,
                   documents.title AS title
            FROM chunks JOIN documents ON documents.id = chunks.document_id
            WHERE chunks.id IN ({placeholders})
            """,
            chunk_ids,
        ).fetchall()
        return {
            r["id"]: ChunkRecord(
                id=r["id"],
                document_id=r["document_id"],
                text=r["text"],
                position=r["position"],
                source_path=r["source_path"],
                title=r["title"],
            )
            for r in rows
        }

    def all_embeddings(self, conn: sqlite3.Connection) -> tuple[list[int], np.ndarray]:
        rows = conn.execute(
            "SELECT chunk_id, embedding, dim FROM chunk_embeddings ORDER BY chunk_id"
        ).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        dim = rows[0]["dim"]
        ids = [r["chunk_id"] for r in rows]
        mat = np.zeros((len(rows), dim), dtype=np.float32)
        for i, r in enumerate(rows):
            mat[i] = np.frombuffer(r["embedding"], dtype=np.float32)
        return ids, mat

    def chunk_count(self, conn: sqlite3.Connection) -> int:
        return conn.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()["c"]
