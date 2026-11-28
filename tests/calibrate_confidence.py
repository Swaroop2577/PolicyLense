"""
Run with:  python -m tests.calibrate_confidence
Prints the top rerank score for questions the bot SHOULD answer and
SHOULD refuse, so CONFIDENCE_THRESHOLD can be set from real numbers.
No LLM calls - retrieval + rerank only.
"""

from app.nodes.retrieve_direct import retrieve_direct
from app.nodes.rerank import rerank
from app.config import CONFIDENCE_THRESHOLD

IN_SCOPE = [
    "What is the process for filing a customer grievance?",
    "What documents are accepted as Officially Valid Documents for KYC?",
    "How must penal charges be disclosed to borrowers?",
    "Who is the Grievance Redressal Officer and how can they be contacted?",
    "What are the layers in the RBI scale based regulation framework?",
]

OUT_OF_SCOPE = [
    "What is the capital of France?",
    "How do I bake a chocolate cake?",
    "Who won the cricket world cup in 2011?",
    "Explain how attention mechanisms work in transformers",
    "What is the minimum CIBIL score to get a home loan from SBI?",
]


def top_score(query: str) -> float:
    _, scores = rerank(query, retrieve_direct(query))
    return scores[0] if scores else 0.0


if __name__ == "__main__":
    print(f"Current CONFIDENCE_THRESHOLD = {CONFIDENCE_THRESHOLD}\n")

    in_scores = []
    print("--- IN-SCOPE (should generate) ---")
    for q in IN_SCOPE:
        s = top_score(q)
        in_scores.append(s)
        print(f"{s:.4f}  {q}")

    out_scores = []
    print("\n--- OUT-OF-SCOPE (should abstain) ---")
    for q in OUT_OF_SCOPE:
        s = top_score(q)
        out_scores.append(s)
        print(f"{s:.4f}  {q}")

    lowest_in = min(in_scores)
    highest_out = max(out_scores)
    print(f"\nLowest in-scope score:      {lowest_in:.4f}")
    print(f"Highest out-of-scope score: {highest_out:.4f}")

    if highest_out < lowest_in:
        print(f"Suggested threshold (midpoint): {(lowest_in + highest_out) / 2:.2f}")
    else:
        print("Ranges overlap - see which questions overlap and decide which "
              "mistake is worse (refusing a real question vs answering an off-topic one).")