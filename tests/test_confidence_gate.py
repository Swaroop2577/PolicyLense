
"""
Run with:
    python -m tests.test_confidence_gate

Tests the confidence gate for:
1. Specific reference queries that should generate an answer.
2. Irrelevant queries that should abstain.
3. Multi-Hop queries using the average of subquery top scores.
"""

from app.nodes.retrieve_direct import retrieve_direct
from app.nodes.retrieve_multihop import retrieve_multihop
from app.nodes.rerank import rerank
from app.nodes.confidence_gate import route_by_confidence, abstain_node
from app.state import GraphState


TEST_CASES = [
    (
        "What is the process for filing a customer grievance?",
        "specific_ref",
        "expected: generate",
    ),
    (
        "What is the capital of France and how many moons does Jupiter have?",
        "specific_ref",
        "expected: abstain",
    ),
    (
        "How do KYC requirements and customer grievance redressal work together?",
        "multi_hop",
        "expected: check actual result",
    ),
]


if __name__ == "__main__":

    for query, query_type, expectation in TEST_CASES:

        print(f"\nQuery: {query}")
        print(f"Query type: {query_type}")

        if query_type == "multi_hop":

            # Multi-Hop retrieval already performs retrieval and reranking
            chunks, rerank_scores, subquery_top_scores = retrieve_multihop(query)

        else:

            # Specific reference: retrieve first, then rerank
            candidates = retrieve_direct(query)
            chunks, rerank_scores = rerank(query, candidates)
            subquery_top_scores = []

        # Construct the state expected by the confidence gate
        state: GraphState = {
            "query": query,
            "query_type": query_type,
            "retrieved_chunks": chunks,
            "reranked_chunks": chunks,
            "rerank_scores": rerank_scores,
            "subquery_top_scores": subquery_top_scores,
        }

        # Calculate the confidence value used by the gate
        if query_type == "multi_hop":
            confidence = (
                sum(subquery_top_scores) / len(subquery_top_scores)
                if subquery_top_scores else None
            )
        else:
            confidence = rerank_scores[0] if rerank_scores else None

        # Decide whether to generate or abstain
        decision = route_by_confidence(state)

        print(f"  Retrieved chunks: {len(chunks)}")
        print(f"  Rerank scores: {rerank_scores}")
        print(f"  Subquery top scores: {subquery_top_scores}")
        print(f"  Confidence used: {confidence}")
        print(f"  Routed to: {decision}")
        print(f"  {expectation}")

        if decision == "abstain":
            result_state = abstain_node(state)
            print(f"  Abstain message: {result_state['answer']}")

        print("-" * 60)
