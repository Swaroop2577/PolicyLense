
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

    # Retrieve documents, their scores, and subquery-level scores
    chunks, scores, subquery_top_scores = retrieve_multihop(TEST_QUERY)

    print(f"Query: {TEST_QUERY}")
    print(f"Total chunks retrieved: {len(chunks)}")
    print(f"Total scores returned: {len(scores)}")
    print(f"Subqueries generated: {len(subquery_top_scores)}\n")

    # Verify document-score alignment
    assert len(chunks) == len(scores)

    # Verify one best score exists for each generated subquery
    assert len(sub_queries) == len(subquery_top_scores)

    print("--- Best score from each subquery ---")

    for i, (sq, score) in enumerate(
        zip(sub_queries, subquery_top_scores)
    ):
        print(f"Subquery {i + 1}: {score:.4f}")
        print(f"Question: {sq}\n")

    print("--- Retrieved documents ---")

    for i, (chunk, score) in enumerate(zip(chunks, scores)):

        print(
            f"--- Document {i + 1} | score: {score:.4f} "
            f"(source: {chunk.metadata.get('source_file')}, "
            f"page: {chunk.metadata.get('page')}) ---"
        )

        print(chunk.page_content[:200])
        print()

    print("Document-score alignment check passed.")
    print("Subquery-score alignment check passed.")
