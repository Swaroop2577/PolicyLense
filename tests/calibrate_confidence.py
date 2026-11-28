

from app.nodes.retrieve_direct import retrieve_direct
from app.nodes.retrieve_multihop import retrieve_multihop
from app.nodes.rerank import rerank
from app.config import CONFIDENCE_THRESHOLD
from app.config import CONFIDENCE_THRESHOLD, MULTIHOP_CONFIDENCE_THRESHOLD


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

MULTIHOP_IN_SCOPE = [
    "Can a recovery agent call me at night, and where do I complain if they harass me?",
    "If a complaint about penal charges isn't resolved by Home Credit, what is the escalation path, and what are the fair practice rules on penal charges?",
    "How do KYC requirements and customer grievance redressal work together?",
    "What must a Key Facts Statement contain, and how must penal charges be disclosed?",
]

MULTIHOP_OUT_OF_SCOPE = [
    "What is the capital of France and how many moons does Jupiter have?",
    "How do I bake a chocolate cake and what oven temperature should I use?",
    "What is SBI's home loan interest rate and how do I prepay an SBI home loan?",
]


def multihop_confidence(query: str) -> float:
    _, _, subquery_top_scores = retrieve_multihop(query)
    if not subquery_top_scores:
        return 0.0
    return sum(subquery_top_scores) / len(subquery_top_scores)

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

    
    
    print(f"Current MULTIHOP_CONFIDENCE_THRESHOLD = {MULTIHOP_CONFIDENCE_THRESHOLD}\n")

    mh_in_scores = []
    print("--- MULTI-HOP IN-SCOPE (should generate) ---")
    for q in MULTIHOP_IN_SCOPE:
        s = multihop_confidence(q)
        mh_in_scores.append(s)
        print(f"{s:.4f}  {q}")

    mh_out_scores = []
    print("\n--- MULTI-HOP OUT-OF-SCOPE (should abstain) ---")
    for q in MULTIHOP_OUT_OF_SCOPE:
        s = multihop_confidence(q)
        mh_out_scores.append(s)
        print(f"{s:.4f}  {q}")

    lowest_in = min(mh_in_scores)
    highest_out = max(mh_out_scores)
    print(f"\nLowest multi-hop in-scope average:      {lowest_in:.4f}")
    print(f"Highest multi-hop out-of-scope average: {highest_out:.4f}")

    if highest_out < lowest_in:
        print(f"Suggested MULTIHOP threshold (midpoint): {(lowest_in + highest_out) / 2:.2f}")
    else:
        print("Ranges overlap - see which questions overlap and decide which "
              "mistake is worse (refusing a real question vs answering an off-topic one).")   