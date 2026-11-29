"""
generate.py

Produces the final answer from the top reranked chunks. This is where
the LLM finally sees retrieved context and writes a response - every
prior node existed to get good chunks to this point.
"""
import re
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

from app.config import GROQ_API_KEY, GENERATION_MODEL, GENERATION_TEMPERATURE
from app.state import GraphState

def _display_page(chunk: Document):
    """PyPDFLoader's 'page' is 0-based; show the 1-based page a PDF viewer uses."""
    page = chunk.metadata.get("page")
    return page + 1 if isinstance(page, int) else page


def _format_context(chunks: list[Document]) -> str:
    """
    Turns a list of chunks into a single numbered context block, so the
    LLM can cite which chunk supports which part of its answer.
    """
    return "\n\n".join(
        f"[{i+1}] (Source: {chunk.metadata.get('source_file')}, "
        f"Page: {_display_page(chunk)})\n{chunk.page_content}"
        for i, chunk in enumerate(chunks)
    )

def _build_citation_map(chunks: list[Document]) -> list[dict]:
    """
    Maps each citation number to its original document metadata.
    Citation numbering must match _format_context().
    """
    return [
        {
            "id": i + 1,
            "source_file": chunk.metadata.get("source_file"),
            "page": _display_page(chunk),
        }
        for i, chunk in enumerate(chunks)
    ]

_llm = ChatGroq(
    model=GENERATION_MODEL,
    temperature=GENERATION_TEMPERATURE,
    api_key=GROQ_API_KEY,
)

_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a policy assistant answering questions using ONLY the
provided context. Every sentence you write will be fact-checked against the
context, and any claim not found there causes the whole answer to be rejected.
Follow these rules strictly:

1. Base your answer ONLY on the context below - do not use outside knowledge,
   even if it is common or obviously true.
2. Never add details the context does not state. In particular, do NOT invent
   or give examples of: contact channels (phone, email, website, online form,
   app), authorities or escalation bodies (RBI, Ombudsman, courts), time limits,
   amounts, or process steps. If the context says "various channels" without
   listing them, say exactly that - do not fill in examples.
3. If the context only partly answers the question, answer that part and say
   plainly which part the documents do not cover. If it does not answer it at
   all, say so instead of guessing.
4. Cite the source number(s) after each claim in this EXACT format: [1] or [1][3].
   Only plain square brackets with numbers - never 【1】 or 【1†L1-L5】.
5. End with one line listing every source you cited, in this format:
   Sources: [1][3]
6. Be concise and direct - this is a policy reference tool, not a conversation.

Context:
{context}"""),
    ("human", "{query}"),
])

_generation_chain = _prompt | _llm | StrOutputParser()



DAGGER_CITATION = re.compile(r"【(\d+)(?:†[^】]*)?】")


def generate_answer(query: str, chunks: list[Document]) -> str:
    """
    Generates a grounded answer from the query and its reranked chunks.
    """
    context = _format_context(chunks)
    answer = _generation_chain.invoke({"query": query, "context": context})
    return DAGGER_CITATION.sub(r"[\1]", answer)


CITATION = re.compile(r"【(\d+)(?:†[^】]*)?】")


def generate_answer(query: str, chunks: list[Document]) -> str:
    """
    Generates a grounded answer from the query and its reranked chunks.
    """
    context = _format_context(chunks)
    answer = _generation_chain.invoke({"query": query, "context": context})
    return DAGGER_CITATION.sub(r"[\1]", answer)


CITATION = re.compile(r"\[(\d+)\]")
SOURCES_LINE = re.compile(r"^\W*sources\W*:.*$", re.IGNORECASE | re.MULTILINE)


def cited_numbers(answer: str) -> set[int]:
    
    return {int(n) for n in CITATION.findall(answer)}


def clean_citations(answer: str, num_chunks: int) -> str:
    """
    Makes the answer's citations match the retrieved chunks:
    - removes the model's own "Sources:" line,
    - removes citation numbers with no matching chunk, like [99],
    - adds a new "Sources:" line built from the citations left in the body.
    """
    body = SOURCES_LINE.sub("", answer).strip()

    def keep_if_valid(match):
        return match.group(0) if 1 <= int(match.group(1)) <= num_chunks else ""

    body = re.sub(r" ?\[(\d+)\]", keep_if_valid, body)

    cited = sorted(cited_numbers(body))
    if not cited:
        return body
    return body + "\n\nSources: " + "".join(f"[{n}]" for n in cited)


def generate_node(state: GraphState) -> GraphState:
    chunks = state["reranked_chunks"]
    answer = generate_answer(state["query"], chunks)
    answer = clean_citations(answer, len(chunks))

    cited = cited_numbers(answer)
    citations = [c for c in _build_citation_map(chunks) if c["id"] in cited]

    return {**state,
            "answer": answer,
            "grounded": None,
            "citations": citations
            }

"""
Why "grounded": None here
Setting it to None here (rather than defaulting to True) is a deliberate signal: "not yet verified," so nothing downstream 
could mistake an unverified answer for a confirmed one if the graph wiring ever skipped the grounding step by mistake.
"""

