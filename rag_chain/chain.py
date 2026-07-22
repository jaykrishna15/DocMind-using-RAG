"""The RAG chain — exactly this shape:

    retriever | format_docs | prompt_template | llm | StrOutputParser

`retriever` here is `get_hybrid_retriever()` — dense (Qdrant, sentence-
transformers embeddings) + BM25, fused via `EnsembleRetriever`'s native RRF
(see `retrieval.py`). No reranking stage, no citation parsing — hybrid
retrieval feeding the canonical LangChain RAG pattern, kept simple.
"""
from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from . import config
from .retrieval import get_hybrid_retriever

_TEMPLATE = """Answer the question using only the following context. \
If the answer isn't in the context, say you don't know — don't guess.

Context:
{context}

Question: {question}

Answer:"""


def format_docs(docs) -> str:
    """retriever -> format_docs: turns the retrieved Documents into one
    plain-text context block for the prompt."""
    return "\n\n".join(d.page_content for d in docs)


def get_llm():
    from langchain_groq import ChatGroq

    return ChatGroq(model=config.GROQ_MODEL, temperature=0.2)


def build_chain(k: int = config.TOP_K):
    retriever = get_hybrid_retriever(k=k)
    prompt = ChatPromptTemplate.from_template(_TEMPLATE)
    llm = get_llm()

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


def ask(question: str, k: int = config.TOP_K) -> str:
    return build_chain(k=k).invoke(question)


def ask_stream(question: str, k: int = config.TOP_K):
    """Same chain, streamed token-by-token (StrOutputParser streams cleanly
    since it just passes each chunk's text through)."""
    yield from build_chain(k=k).stream(question)


def get_sources(question: str, k: int = config.TOP_K) -> list:
    """Separate call to show *what* was retrieved, since the chain above
    only returns the final answer string."""
    return get_hybrid_retriever(k=k).invoke(question)
