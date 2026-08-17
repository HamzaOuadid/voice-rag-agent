"""Tests for the hybrid dense+BM25 knowledge-base retrieval stack."""

from __future__ import annotations

from voice_rag_agent.kb.ingest import chunk_text
from voice_rag_agent.kb.retrieve import load_hybrid_retriever, reciprocal_rank_fusion
from voice_rag_agent.kb.sparse import BM25Index, tokenize
from voice_rag_agent.kb.storage import KBIndex


def test_chunk_text_splits_on_paragraph_groups():
    text = "Para one.\n\nPara two.\n\nPara three, which is quite a bit longer than the others so it triggers a new chunk on its own once the running total crosses the target size threshold used by the chunker."
    chunks = chunk_text(text, target_chars=40)
    assert len(chunks) >= 2
    assert "Para one." in chunks[0]


def test_chunk_text_empty_input_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n\n   ") == []


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("What's the Refund Policy?") == ["what", "s", "the", "refund", "policy"]


def test_bm25_search_ranks_matching_doc_first():
    ids = [1, 2, 3]
    texts = [
        "Password reset instructions for locked accounts.",
        "Pricing tiers for the Pro and Business plans.",
        "Refund policy for annual subscriptions.",
    ]
    index = BM25Index.build(ids, texts)
    results = index.search("How do I reset my password?", top_k=3)
    assert results[0][0] == 1


def test_reciprocal_rank_fusion_combines_two_rankings():
    dense = [(10, 0.9), (20, 0.5), (30, 0.1)]
    sparse = [(20, 5.0), (10, 3.0), (40, 1.0)]
    fused = reciprocal_rank_fusion([dense, sparse], k=60, top_k=4)
    fused_ids = [chunk_id for chunk_id, _ in fused]
    # 10 and 20 both appear near the top of both rankings, so both should
    # out-rank 30 (only in one ranking, at the bottom) and 40 (only in one
    # ranking, at the bottom).
    assert set(fused_ids[:2]) == {10, 20}
    assert fused_ids.index(10) < fused_ids.index(30)
    assert fused_ids.index(20) < fused_ids.index(40)


def test_reciprocal_rank_fusion_is_deterministic_on_ties():
    ranking = [(5, 1.0), (3, 1.0)]
    fused_once = reciprocal_rank_fusion([ranking])
    fused_again = reciprocal_rank_fusion([ranking])
    assert fused_once == fused_again


def test_build_index_and_retrieve_real_kb(kb_index_dir):
    """End-to-end: real sentence-transformer embeddings + real BM25 index,
    built from the project's actual support-article fixtures."""
    index = KBIndex(kb_index_dir)
    assert index.exists()

    retriever = load_hybrid_retriever(index)
    result = retriever.search("How do I reset a forgotten password?", top_k=3)

    assert result.hits, "expected at least one retrieved chunk"
    assert result.top_dense_similarity > 0.3

    with index.connect() as conn:
        top_chunk = index.get_chunks(conn, [result.hits[0][0]])[result.hits[0][0]]
    assert "password" in top_chunk.text.lower()


def test_retrieval_confidence_is_low_for_out_of_domain_query(kb_index_dir):
    index = KBIndex(kb_index_dir)
    retriever = load_hybrid_retriever(index)

    in_domain = retriever.search("What are your business hours?", top_k=3)
    out_of_domain = retriever.search("What is the airspeed velocity of an unladen swallow?", top_k=3)

    assert out_of_domain.top_dense_similarity < in_domain.top_dense_similarity
