
"""
Run with:
    python -m tests.test_confidence_gate

Tests both branches: a query that SHOULD pass the gate (relevant to your
PDFs) and one that SHOULD fail it (nonsense/off-topic), to confirm
routing actually branches both ways, not just one.
"""

from app.nodes.retrieve_direct import retrieve_direct
from app.nodes.rerank import rerank
from app.nodes.confidence_gate import route_by_confidence, abstain_node
from app.state import GraphState


TEST_CASES = [
    (
        "What is the process for filing a customer grievance?",
        "expected: generate"
    ),
    (
        "What is the capital of France and how many moons does Jupiter have?",
        "expected: abstain"
    ),
]


if __name__ == "__main__":

    for query, expectation in TEST_CASES:

        # Retrieve candidate documents
        candidates = retrieve_direct(query)

        # Rerank returns two separate lists:
        # 1. Reranked documents
        # 2. Their corresponding scores
        reranked_chunks, rerank_scores = rerank(query, candidates)

        # Build the state expected by the confidence gate
        state: GraphState = {
            "query": query,
            "query_type": "specific_ref",
            "reranked_chunks": reranked_chunks,
            "rerank_scores": rerank_scores,
        }

        # Decide whether to generate or abstain
        decision = route_by_confidence(state)

        top_score = rerank_scores[0] if rerank_scores else None

        print(f"Query: {query}")
        print(f"  top_score: {top_score}")
        print(f"  routed to: {decision}  ({expectation})")

        if decision == "abstain":
            result_state = abstain_node(state)
            print(f"  abstain message: {result_state['answer']}")

        print()
