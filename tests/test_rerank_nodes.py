
import math
import sys
import types
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from app.nodes.confidence_gate import route_by_confidence
from app.config import CONFIDENCE_THRESHOLD, MULTIHOP_CONFIDENCE_THRESHOLD

_fake_retrieve_direct = types.ModuleType("app.nodes.retrieve_direct")
_fake_retrieve_direct.retrieve_direct = MagicMock(name="retrieve_direct")
_fake_retrieve_direct.rewrite_query = MagicMock(name="rewrite_query")
sys.modules.setdefault("app.nodes.retrieve_direct", _fake_retrieve_direct)


with patch("sentence_transformers.CrossEncoder") as mock_encoder, \
     patch("langchain_groq.ChatGroq") as mock_groq:
    mock_encoder.return_value = MagicMock()
    
    mock_groq.return_value.with_structured_output.return_value = RunnableLambda(lambda _: None)

    from app.nodes import rerank as rerank_module
    from app.nodes import retrieve_multihop as multihop_module




def make_documents():
    return [
        Document(
            page_content="Document A",
            metadata={"source_file": "A.pdf", "page": 1}
        ),
        Document(
            page_content="Document B",
            metadata={"source_file": "B.pdf", "page": 2}
        ),
        Document(
            page_content="Document C",
            metadata={"source_file": "C.pdf", "page": 3}
        ),
    ]


def make_state(query_type="specific_ref", chunks=None, scores=None, subquery_top_scores=None):
    return {
        "query": "Test query",
        "query_type": query_type,
        "hyde_passage": None,
        "retrieved_chunks": chunks or [],
        "reranked_chunks": None,
        "rerank_scores": scores,
         "subquery_top_scores": subquery_top_scores,
        "answer": None,
        "grounded": None,
        "path": None,
    }


# --------------------------------------------------
# TEST 1: rerank() returns sorted documents and scores
# --------------------------------------------------

def test_rerank_returns_aligned_documents_and_scores(monkeypatch):

    docs = make_documents()

    monkeypatch.setattr(
        rerank_module._cross_encoder,
        "predict",
        lambda pairs: [0.2, 2.0, 1.0]
    )

    ranked_docs, scores = rerank_module.rerank(
        "Test query",
        docs
    )

    assert ranked_docs == [docs[1], docs[2], docs[0]]

    expected_scores = [
        1 / (1 + math.exp(-2.0)),
        1 / (1 + math.exp(-1.0)),
        1 / (1 + math.exp(-0.2)),
    ]

    assert scores == pytest.approx(expected_scores)

    assert len(ranked_docs) == len(scores)


# --------------------------------------------------
# TEST 2: Original Document metadata remains unchanged
# --------------------------------------------------

def test_rerank_does_not_modify_document_metadata(monkeypatch):

    docs = make_documents()

    original_metadata = [
        doc.metadata.copy()
        for doc in docs
    ]

    monkeypatch.setattr(
    rerank_module._cross_encoder,
    "predict",
    lambda pairs: [0.5, 1.5, 1.0],
    raising=False
)
    rerank_module.rerank("Test query", docs)

    for doc, original in zip(docs, original_metadata):
        assert doc.metadata == original
        assert "rerank_score" not in doc.metadata


# --------------------------------------------------
# TEST 3: Direct / HyDE rerank_node stores scores
# --------------------------------------------------

def test_direct_rerank_node_stores_documents_and_scores(monkeypatch):

    docs = make_documents()
    expected_scores = [0.95, 0.80, 0.60]

    monkeypatch.setattr(
        rerank_module,
        "rerank",
        lambda query, chunks: (docs, expected_scores)
    )

    state = make_state(
        query_type="specific_ref",
        chunks=docs
    )

    result = rerank_module.rerank_node(state)

    assert result["reranked_chunks"] == docs
    assert result["rerank_scores"] == expected_scores


# --------------------------------------------------
# TEST 4: Multi-Hop rerank_node skips reranking
# --------------------------------------------------

def test_multihop_rerank_node_skips_reranking(monkeypatch):

    docs = make_documents()
    expected_scores = [0.90, 0.75, 0.50]

    def unexpected_rerank(*args, **kwargs):
        pytest.fail("Multi-Hop should not rerank again")

    monkeypatch.setattr(
        rerank_module,
        "rerank",
        unexpected_rerank
    )

    state = make_state(
        query_type="multi_hop",
        chunks=docs,
        scores=expected_scores
    )

    state["reranked_chunks"] = docs

    result = rerank_module.rerank_node(state)

    assert result["reranked_chunks"] == docs
    assert result["rerank_scores"] == expected_scores


# --------------------------------------------------
# TEST 5: Multi-Hop node stores documents and scores
# --------------------------------------------------

def test_multihop_node_stores_documents_and_scores(monkeypatch):

    docs = make_documents()

    expected_scores = [0.91, 0.72, 0.45]
    expected_subquery_scores = [0.91, 0.88]

    monkeypatch.setattr(
        multihop_module,
        "retrieve_multihop",
        lambda query: (
            docs,
            expected_scores,
            expected_subquery_scores
        )
    )

    state = make_state(query_type="multi_hop")

    result = multihop_module.retrieve_multihop_node(state)

    assert result["retrieved_chunks"] == docs
    assert result["reranked_chunks"] == docs
    assert result["rerank_scores"] == expected_scores
    assert result["subquery_top_scores"] == expected_subquery_scores

def test_multihop_keeps_one_chunk_per_subquery(monkeypatch):
    """
    Sub-questions 1 and 2 each find 5 strong chunks, sub-question 3 only a
    weak one. Sorting by score alone would fill all 6 slots from 1 and 2;
    sub-question 3's best chunk must still be kept.
    """
    def make_chunks(name, count):
        return [Document(page_content=f"{name}{i}", metadata={"source_file": f"{name}.pdf", "chunk_id": i})
                for i in range(count)]

    results = {
        "sub 1": (make_chunks("A", 5), [0.95, 0.94, 0.93, 0.92, 0.91]),
        "sub 2": (make_chunks("B", 5), [0.90, 0.89, 0.88, 0.87, 0.86]),
        "sub 3": (make_chunks("C", 1), [0.30]),
    }

    monkeypatch.setattr(
        multihop_module, "_decompose_chain",
        RunnableLambda(lambda _: types.SimpleNamespace(sub_queries=["sub 1", "sub 2", "sub 3"])),
    )
    monkeypatch.setattr(multihop_module, "rewrite_query", lambda q: q)
    monkeypatch.setattr(multihop_module, "retrieve_direct", lambda q: q)
    monkeypatch.setattr(multihop_module, "rerank", lambda q, chunks: results[chunks])

    chunks, scores, subquery_top_scores = multihop_module.retrieve_multihop("compound question")

    assert len(chunks) == 6
    assert results["sub 3"][0][0] in chunks
    assert scores == sorted(scores, reverse=True)
    assert subquery_top_scores == [0.95, 0.90, 0.30]


# --------------------------------------------------
# TEST 6: Confidence gate generates for high scores
# --------------------------------------------------

def test_confidence_gate_generates_for_high_score():

    state = make_state(
        scores=[min(1.0, CONFIDENCE_THRESHOLD + 0.1)]
    )

    assert route_by_confidence(state) == "generate"


# --------------------------------------------------
# TEST 7: Confidence gate abstains for low scores
# --------------------------------------------------

def test_confidence_gate_abstains_for_low_score():

    state = make_state(
        scores=[max(0.0, CONFIDENCE_THRESHOLD - 0.1)]
    )

    assert route_by_confidence(state) == "abstain"


# --------------------------------------------------
# TEST 8: Confidence gate abstains for empty scores
# --------------------------------------------------

def test_confidence_gate_abstains_for_empty_scores():

    state = make_state(scores=[])

    assert route_by_confidence(state) == "abstain"


# --------------------------------------------------
# TEST 9: Multi-Hop confidence uses average
# --------------------------------------------------

def test_multihop_confidence_generates_for_high_average():

    state = make_state(
        query_type="multi_hop",
        scores=[0.95, 0.90, 0.80],
        subquery_top_scores=[0.95, 0.90]
    )

    assert route_by_confidence(state) == "generate"


# --------------------------------------------------
# TEST 10: Multi-Hop confidence abstains for low average
# --------------------------------------------------



def test_multihop_confidence_abstains_for_low_average():

    low_score = max(0.0, MULTIHOP_CONFIDENCE_THRESHOLD - 0.1)

    state = make_state(
        query_type="multi_hop",
        scores=[low_score, low_score],
        subquery_top_scores=[low_score, low_score]
    )

    assert route_by_confidence(state) == "abstain"



# --------------------------------------------------
# TEST 11: Multi-Hop confidence abstains for missing scores
# --------------------------------------------------

def test_multihop_confidence_abstains_for_missing_subquery_scores():

    state = make_state(
        query_type="multi_hop",
        scores=[0.95, 0.90],
        subquery_top_scores=None
    )

    assert route_by_confidence(state) == "abstain"    
