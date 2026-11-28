"""
format_response.py

Final node in the graph. Takes whatever state the query ended up in
(successful generation + grounded, generation but ungrounded, or abstained)
and produces one consistent, user-facing response shape.
"""



from app.state import GraphState

def format_response(state: GraphState) -> str:
    # Only the ungrounded path changes the text. The generated answer and
    # abstain_node's refusal message are already final.
    if state["path"] == "abstained_ungrounded":
        return (
            f"{state['answer']}\n\n"
            f" Note: parts of this answer could not be fully verified against "
            f"the source documents. Please confirm with an official Home Credit "
            f"representative before relying on this."
        )
    return state["answer"]


def format_response_node(state: GraphState) -> GraphState:
    return {**state, "answer": format_response(state)}