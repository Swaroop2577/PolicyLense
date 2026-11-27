
"""
Run with:
    python -m tests.test_retrieve_multihop
"""

from app.nodes.retrieve_multihop import (
    retrieve_multihop,
    _decompose_chain
)

TEST_QUERY = (
    "If a customer's complaint about penal charges isn't resolved by Home "
    "Credit, what's the full escalation path, and what are HCIN's fair "
    "practice commitments regarding those charges in the first place?"
)


if __name__ == "__main__":

    # Inspect the generated sub-queries
    sub_queries = _decompose_chain.invoke(
        {"query": TEST_QUERY}
    ).sub_queries

    print("--- Decomposed sub-queries ---")

    for sq in sub_queries:
        print(f"  - {sq}")

    print()

    # Retrieve documents and their scores
    chunks, scores = retrieve_multihop(TEST_QUERY)

    print(f"Query: {TEST_QUERY}")
    print(f"Total chunks retrieved: {len(chunks)}")
    print(f"Total scores returned: {len(scores)}\n")

    # Verify document-score alignment
    assert len(chunks) == len(scores)

    for i, (chunk, score) in enumerate(zip(chunks, scores)):

        print(
            f"--- Rank {i} | score: {score:.4f} "
            f"(source: {chunk.metadata.get('source_file')}, "
            f"page: {chunk.metadata.get('page')}) ---"
        )

        print(chunk.page_content[:200])
        print()

    print("Document-score alignment check passed.")
