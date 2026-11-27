
"""
Run with:
    python -m tests.test_grounding_check

Tests grounding_check_node() with:
1. A real generated answer.
2. A deliberately fabricated answer.

Verifies both the grounding result and graph state updates.
"""

from app.nodes.retrieve_direct import retrieve_direct
from app.nodes.rerank import rerank
from app.nodes.generate import generate_answer
from app.nodes.grounding_check import grounding_check_node

TEST_QUERY = "What is the process for filing a customer grievance?"


if __name__ == "__main__":

    # 1. Retrieve candidate documents
    candidates = retrieve_direct(TEST_QUERY)

    # 2. Rerank candidates
    reranked_chunks, rerank_scores = rerank(TEST_QUERY, candidates)

    print(f"Query: {TEST_QUERY}")
    print(f"Using {len(reranked_chunks)} reranked chunks")

    # 3. Generate a real answer
    real_answer = generate_answer(TEST_QUERY, reranked_chunks)

    # 4. Prepare graph state
    state = {
        "query": TEST_QUERY,
        "reranked_chunks": reranked_chunks,
        "rerank_scores": rerank_scores,
        "answer": real_answer,
        "grounded": None,
    }

    # 5. Case 1: Real generated answer
    result_real = grounding_check_node(state)

    print("\n=== Case 1: Real generated answer ===")
    print(f"Grounded: {result_real['grounded']}")
    print(f"Path: {result_real['path']}")

    assert result_real["grounded"] is True, (
        "Real answer was incorrectly classified as ungrounded"
    )
    assert result_real["path"] == "generated"

    # 6. Case 2: Deliberately fabricated answer
    fake_answer = (
        "Customer grievances must be filed within 24 hours via the company's "
        "dedicated WhatsApp hotline, and Home Credit guarantees resolution "
        "within 2 hours or the customer receives automatic compensation of Rs. 5000."
    )

    fake_state = {
        **state,
        "answer": fake_answer,
    }

    result_fake = grounding_check_node(fake_state)

    print("\n=== Case 2: Fabricated answer ===")
    print(f"Grounded: {result_fake['grounded']}")
    print(f"Path: {result_fake['path']}")

    assert result_fake["grounded"] is False, (
        "Fabricated answer was incorrectly classified as grounded"
    )
    assert result_fake["path"] == "abstained_ungrounded"

    print("\nAll grounding-check tests passed!")
