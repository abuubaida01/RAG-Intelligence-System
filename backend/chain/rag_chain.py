from __future__ import annotations

import logging
from typing import List

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnableSequence,
)
from langchain_core.vectorstores import VectorStoreRetriever
from backend.config import settings
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

# Prompt
_RAG_SYSTEM = (
    "You are a precise document Q&A assistant. "
    "Answer ONLY using the provided context. "
    "If the answer is not in the context, say: "
    "'I cannot find this information in the uploaded documents.' "
    "Never hallucinate or use outside knowledge. "
    "Be concise and to the point."
)

_RAG_HUMAN = (
    "Context:\n{context}\n\n"
    "Question: {question}"
)

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [("system", _RAG_SYSTEM), ("human", _RAG_HUMAN)]
)


# Helper runnables
def _format_docs(docs: List[Document]) -> str:
    """
    RunnableLambda target: join retrieved document chunks into a single
    context string separated by double newlines.

    Parameters
    ----------
    docs : list[Document] Chunks returned by the vector-store retriever.

    Returns
    -------
    str: Concatenated page content ready to be inserted into the prompt.
    """
    return "\n\n".join(doc.page_content for doc in docs)


format_docs_runnable = RunnableLambda(_format_docs)
"""Runnable wrapper around :func:`_format_docs`."""


# Chain factory
def build_rag_chain(retriever: VectorStoreRetriever) -> RunnableSequence:
    """
    Build and return the full RAG RunnableSequence.

    The chain is composable — callers can extend it with .with_config()
    or pipe additional runnables after it.

    Parameters
    ----------
    retriever : VectorStoreRetriever
        A LangChain retriever backed by the Chroma vector store.

    Returns
    -------
    RunnableSequence
        A fully wired LCEL pipeline: retrieve → prompt → LLM → parse.

    Examples
    --------
    >>> chain = build_rag_chain(retriever)
    >>> answer = chain.invoke({"question": "What is the refund policy?"})
    >>> print(answer)
    'Refunds must be requested within 30 days of purchase.'
    """
    
    llm = ChatOpenAI(
        model=settings.openai_model,
        temperature=0.3,
        api_key=settings.openai_api_key,
    )

    # Step 1 – fan-out: retrieve docs AND pass the raw question through
    retrieve_step: RunnableParallel = RunnableParallel(
        {
            "context": retriever | format_docs_runnable,
            "question": RunnablePassthrough(),
        }
    )

    # Full pipeline via | (pipe) operator
    chain: RunnableSequence = (
        retrieve_step      # {"context": "...", "question": "..."}
        | RAG_PROMPT       # ChatPromptValue
        | llm              # AIMessage  (primary or fallback)
        | StrOutputParser()  # plain str
    )

    logger.debug("RAG chain built successfully.")
    return chain


# Streaming variant
def build_rag_stream_chain(retriever: VectorStoreRetriever) -> RunnableSequence:
    """
    Identical to :func:`build_rag_chain` but intended for streaming usage.

    Call .stream({"question": "..."}) on the returned chain to get a
    token-by-token generator suitable for Server-Sent Events.

    Parameters
    ----------
    retriever : VectorStoreRetriever
        Chroma-backed retriever.

    Returns
    -------
    RunnableSequence
        Same pipeline; streaming is activated at call time via .stream().
    """
    return build_rag_chain(retriever)