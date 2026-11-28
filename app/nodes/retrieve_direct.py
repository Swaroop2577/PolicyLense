"""
retrieve_direct.py

Handles retrieval for specific_ref queries - the "user knows exactly what
they want" case (e.g. "what does Section 4.2 say about X"). Combines two
retrieval methods: BM25 (keyword/lexical match) and dense (semantic/vector
match) via RRF, then merges their results.

Both retrievers are built at MODULE IMPORT TIME (not lazily on first
query) - this eliminates any first-query loading delay, since import
happens once when app/graph.py builds the graph at startup.
"""

from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from app.config import TOP_K_PER_RETRIEVER, GROQ_API_KEY, CLASSIFIER_MODEL
from app.state import GraphState
from app.ingestion.build_vectorstore import load_vectorstore, load_bm25_index


# ── Eager, module-level construction ────────────────────────
# Runs once, the moment this module is first imported.

_bm25_retriever = load_bm25_index()
_bm25_retriever.k = TOP_K_PER_RETRIEVER

_dense_retriever = load_vectorstore().as_retriever(
    search_kwargs={"k": TOP_K_PER_RETRIEVER}
)

_ensemble_retriever = EnsembleRetriever(
    retrievers=[_bm25_retriever, _dense_retriever],
    weights=[0.5, 0.5],
)


def retrieve_direct(query: str, semantic_query: str | None = None) -> list[Document]:
  
    if semantic_query is None:
        return _ensemble_retriever.invoke(query)

    bm25_docs = _bm25_retriever.invoke(query)
    dense_docs = _dense_retriever.invoke(semantic_query)

    
    return _ensemble_retriever.weighted_reciprocal_rank([bm25_docs, dense_docs])

rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """Rewrite the user's question as a search query for Indian banking
and NBFC policy documents (RBI directions and circulars, the KYC Master Direction,
a lender's Fair Practices Code and Grievance Redressal Policy).

Rules:
- Use the formal terms those documents use instead of casual words. Examples:
  "without visiting a branch" -> "non-face-to-face customer onboarding, video based
  customer identification process (V-CIP), digital KYC";
  "call me at night" -> "recovery agent calling hours, contact timings";
  "complain" -> "grievance redressal, lodge a complaint".
- Keep every specific detail from the question (names, numbers, products).
- Do NOT answer the question and do NOT add facts.
- Output only the rewritten query on one line, nothing else."""),
    ("human", "{query}"),
])

rewrite_chain = rewrite_prompt | ChatGroq(
    model=CLASSIFIER_MODEL,
    temperature=0,
    api_key=GROQ_API_KEY,
) | StrOutputParser()


def rewrite_query(query: str) -> str:
    
    try:
        rewritten = rewrite_chain.invoke({"query": query}).strip()
    except Exception as e:                      
        print(f"[rewrite_query] failed, using original query: {e}")
        return query
    return rewritten or query


def retrieve_direct_node(state: GraphState) -> GraphState:
    """
    LangGraph node. Uses hyde_passage for retrieval if it exists (conceptual
    path), otherwise the raw query (specific_ref path). Always writes back
    to retrieved_chunks - the original query is preserved separately for
    generation later.
    """
    search_query = rewrite_query(state["query"])
    print(f"[retrieve_direct_node] search query: {search_query}")

    chunks = retrieve_direct(
        search_query,
        semantic_query=state.get("hyde_passage"),
    )
    return {**state, "retrieved_chunks": chunks, "search_query": search_query}