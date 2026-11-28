"""
Test retrieve_hyde.py in isolation - no LangGraph needed yet.

Run with:
    python -m tests.test_retrieve_hyde
"""

from app.nodes.retrieve_hyde import generate_hyde_passage

TEST_QUERIES = [
    "Explain HCIN's approach to fair treatment of borrowers",
    "What is the purpose of the RBI's scale-based regulation framework for NBFCs?",
]

if __name__ == "__main__":
    for q in TEST_QUERIES:
        passage = generate_hyde_passage(q)
        print(f"\nQuery : {q}")
        print(f"Passage:\n{passage}")