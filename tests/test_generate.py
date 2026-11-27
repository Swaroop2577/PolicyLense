
"""
Run with:
    python -m tests.test_generate

Tests generate_answer() using real reranked chunks, so we're testing
against actual retrieval quality, not fake context.
"""

from app.nodes.retrieve_direct import retrieve_direct
from app.nodes.rerank import rerank
from app.nodes.generate import generate_answer


TEST_QUERY = "What is the process for filing a customer grievance?"


if __name__ == "__main__":

    # Retrieve candidate documents
    candidates = retrieve_direct(TEST_QUERY)

    # Separate reranked documents from their scores
    reranked_chunks, rerank_scores = rerank(TEST_QUERY, candidates)

    print(f"Query: {TEST_QUERY}")
    print(f"Using {len(reranked_chunks)} reranked chunks as context")

    if rerank_scores:
        print(f"Top reranking score: {rerank_scores[0]:.4f}")

    print()

    # Pass only the document list to the generation function
    answer = generate_answer(TEST_QUERY, reranked_chunks)

    print("--- Generated Answer ---")
    print(answer)
