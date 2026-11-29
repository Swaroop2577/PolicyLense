
"""
Run with:
    python -m tests.test_generate

Tests generate_node() using real retrieved and reranked chunks.
Also verifies citation mapping and graph state updates.
"""

from app.nodes.retrieve_direct import retrieve_direct
from app.nodes.rerank import rerank
from app.nodes.generate import generate_node, cited_numbers, clean_citations
TEST_QUERY = "What is the process for filing a customer grievance?"


if __name__ == "__main__":

    # 1. Retrieve candidate documents
    candidates = retrieve_direct(TEST_QUERY)

    # 2. Rerank the candidates
    reranked_chunks, rerank_scores = rerank(TEST_QUERY, candidates)

    print(f"Query: {TEST_QUERY}")
    print(f"Using {len(reranked_chunks)} reranked chunks as context")

    if rerank_scores:
        print(f"Top reranking score: {rerank_scores[0]:.4f}")

    # 3. Prepare the graph state
    state = {
        "query": TEST_QUERY,
        "reranked_chunks": reranked_chunks,
        "rerank_scores": rerank_scores,
    }

    # 4. Execute the complete generation node
    result = generate_node(state)

    print("\n--- Generated Answer ---")
    print(result["answer"])

    # 5. Verify graph state updates
    assert result["answer"], "Answer was not generated"

    assert result["grounded"] is None, (
        "Grounded should remain None until grounding verification"
    )

    assert result["reranked_chunks"] == reranked_chunks, (
        "Reranked chunks were not preserved"
    )

    # 6. Verify citation mapping
    citations = result["citations"]
    answer = result["answer"]

    body = answer.split("Sources:")[0]
    cited_ids = cited_numbers(body)
    valid_ids = set(range(1, len(reranked_chunks) + 1))

    assert cited_ids <= valid_ids, f"Invalid citation numbers: {cited_ids - valid_ids}"

    citation_ids = {c["id"] for c in citations}
    assert citation_ids == cited_ids, (
        f"Sources {citation_ids} don't match citations in the answer {cited_ids}"
    )

    if cited_ids:
        expected_footer = "Sources: " + "".join(f"[{n}]" for n in sorted(cited_ids))
        assert answer.endswith(expected_footer), "Sources line doesn't match the citations"
    else:
        assert "Sources:" not in answer, "Sources line shown without any citations"

    for citation in citations:
        chunk = reranked_chunks[citation["id"] - 1]
        assert citation["source_file"] == chunk.metadata.get("source_file")
        assert citation["page"] == chunk.metadata.get("page") + 1

    # 7. Invalid citations are removed (fixed input, no LLM call)
    fake = "Rule A [1][99]. Rule B [3].\n\nSources: [1][3][99]"
    assert clean_citations(fake, 3) == "Rule A [1]. Rule B [3].\n\nSources: [1][3]"
    assert clean_citations("Not covered [7].\nSources: [7]", 3) == "Not covered."
    print("\n--- Citation Mapping ---")
    for citation in citations:
        print(citation)

    print("\nAll generation and citation checks passed!")
