
from app.nodes.classify_query import classify_query
from app.nodes.retrieve_multihop import _decompose_chain
from app.nodes.retrieve_direct import retrieve_direct
from app.nodes.rerank import rerank
from app.ingestion.loader import load_pdfs


QUERY = "What documents and information are required for completing KYC of an individual customer?"


# 1. Check query classification
classification = classify_query(QUERY)

print("\n========== CLASSIFICATION ==========")
print("Query type:", classification.query_type)
print("Reasoning:", classification.reasoning)


# 2. Generate Multi-Hop subqueries
sub_queries = _decompose_chain.invoke(
    {"query": QUERY}
).sub_queries

print("\n========== DECOMPOSED SUBQUERIES ==========")

for i, sq in enumerate(sub_queries):
    print(f"\nSubquery {i + 1}: {sq}")


# 3. Retrieve and rerank each subquery independently
print("\n========== RETRIEVAL RESULTS ==========")

for i, sq in enumerate(sub_queries):

    retrieved = retrieve_direct(sq)

    # Inspect all candidates BEFORE reranking
    print(f"\n--- SUBQUERY {i + 1}: BEFORE RERANKING ---")
    print("Question:", sq)
    print("Retrieved candidates:", len(retrieved))

    for j, chunk in enumerate(retrieved):
        print(f"\nCandidate {j + 1}")
        print("Source:", chunk.metadata.get("source_file"))
        print("Page:", chunk.metadata.get("page_label"))
        print("Content:")
        print(chunk.page_content)
        print("-" * 60)

    # Apply cross-encoder reranking
    reranked_chunks, scores = rerank(sq, retrieved)

    print(f"\n--- SUBQUERY {i + 1}: AFTER RERANKING ---")
    print("Reranked chunks:", len(reranked_chunks))

    for j, (chunk, score) in enumerate(
        zip(reranked_chunks, scores)
    ):
        print(f"\nChunk {j + 1} | Score: {score:.4f}")
        print("Source:", chunk.metadata.get("source_file"))
        print("Page:", chunk.metadata.get("page_label"))
        print("Content:")
        print(chunk.page_content[:500])
        print("-" * 60)


# 4. Retrieve and rerank the original query
print("\n========== ORIGINAL QUERY RETRIEVAL ==========")

retrieved = retrieve_direct(QUERY)

print("\n--- ORIGINAL QUERY: BEFORE RERANKING ---")
print("Retrieved candidates:", len(retrieved))

for i, chunk in enumerate(retrieved):
    print(f"\nCandidate {i + 1}")
    print("Source:", chunk.metadata.get("source_file"))
    print("Page:", chunk.metadata.get("page_label"))
    print("Content:")
    print(chunk.page_content)
    print("-" * 80)

reranked_chunks, scores = rerank(QUERY, retrieved)

print("\n--- ORIGINAL QUERY: AFTER RERANKING ---")
print("Reranked chunks:", len(reranked_chunks))

for i, (chunk, score) in enumerate(
    zip(reranked_chunks, scores)
):
    print(f"\nChunk {i + 1} | Score: {score:.4f}")
    print("Source:", chunk.metadata.get("source_file"))
    print("Page:", chunk.metadata.get("page_label"))
    print("\nFull content:")
    print(chunk.page_content)
    print("-" * 80)

# 4.1 Focused retrieval tests (before reranking)

focused_queries = [
    "What documents are required for individual customer due diligence under paragraph 16?",
    "What documents are considered Officially Valid Documents (OVDs) under RBI KYC directions?"
]

print("\n========== FOCUSED RETRIEVAL TESTS ==========")

for query in focused_queries:
    print(f"\nQUERY: {query}")

    candidates = retrieve_direct(query)

    for i, chunk in enumerate(candidates, start=1):
        print(f"\n--- Candidate {i} ---")
        print("Source:", chunk.metadata.get("source_file"))
        print("Page:", chunk.metadata.get("page_label"))
        print("Chunk ID:", chunk.metadata.get("chunk_id"))
        print(chunk.page_content)
        print("-" * 60)

# 5. Inspect the complete Grievance Redressal Policy pages
documents = load_pdfs()

target_file = "Grievance Redressal Policy_2020.pdf"
target_pages = [1, 2, 3, 4]

print("\n========== COMPLETE GRIEVANCE POLICY PAGES ==========")

for doc in documents:
    if (
        doc.metadata.get("source_file") == target_file
        and doc.metadata.get("page") in target_pages
    ):
        print(
            f"\nPAGE {doc.metadata.get('page')} "
            f"(PDF page index)"
        )

        print(doc.page_content)
        print("\n" + "=" * 90)
