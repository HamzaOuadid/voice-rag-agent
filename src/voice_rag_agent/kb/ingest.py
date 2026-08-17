"""Build a KBIndex from a folder of plain-text documents.

Chunking is intentionally simple: each document in this project is a short,
single-topic support article (a few paragraphs), so we chunk by paragraph
group up to a target size rather than a sliding token window -- there is no
benefit to sub-paragraph chunking at this corpus size, and whole-paragraph
chunks keep retrieved passages coherent for the answer-synthesis step.
"""

from __future__ import annotations

from pathlib import Path

from voice_rag_agent.kb.embed import DEFAULT_MODEL, embed_texts
from voice_rag_agent.kb.sparse import BM25Index
from voice_rag_agent.kb.storage import IndexMeta, KBIndex

TARGET_CHUNK_CHARS = 600


def chunk_text(text: str, target_chars: int = TARGET_CHUNK_CHARS) -> list[str]:
    """Split text into chunks along paragraph boundaries, grouping consecutive
    paragraphs up to ~target_chars each."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for para in paragraphs:
        if current and current_len + len(para) > target_chars:
            chunks.append("\n\n".join(current))
            current = []
            current_len = 0
        current.append(para)
        current_len += len(para)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def title_from_filename(path: Path) -> str:
    return path.stem.replace("_", " ").title()


def build_index(docs_dir: str | Path, index_dir: str | Path, model_name: str = DEFAULT_MODEL) -> int:
    """Ingest every .txt file in docs_dir into a fresh KBIndex at index_dir.
    Returns the number of chunks indexed."""
    docs_dir = Path(docs_dir)
    index = KBIndex(index_dir)
    index.init()

    paths = sorted(docs_dir.glob("*.txt"))
    if not paths:
        raise ValueError(f"No .txt documents found in {docs_dir}")

    all_chunk_texts: list[str] = []
    all_chunk_ids: list[int] = []

    with index.connect() as conn:
        for path in paths:
            raw_text = path.read_text(encoding="utf-8")
            title = title_from_filename(path)
            doc_id = index.add_document(conn, source_path=str(path.name), title=title, raw_text=raw_text)

            chunks = chunk_text(raw_text)
            if not chunks:
                continue
            embeddings = embed_texts(chunks, model_name=model_name)
            for position, (chunk, emb) in enumerate(zip(chunks, embeddings)):
                chunk_id = index.add_chunk(
                    conn,
                    document_id=doc_id,
                    text=chunk,
                    position=position,
                    embedding=emb,
                    model_name=model_name,
                )
                all_chunk_texts.append(chunk)
                all_chunk_ids.append(chunk_id)
        conn.commit()

    bm25 = BM25Index.build(all_chunk_ids, all_chunk_texts)
    bm25.save(index.bm25_path)
    index.write_meta(IndexMeta(model_name=model_name))
    return len(all_chunk_ids)
