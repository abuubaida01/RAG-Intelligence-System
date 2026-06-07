from __future__ import annotations

import logging
from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.chain.rag_chain import build_rag_chain
from backend.memory.fifo_memory import get_session_memory
from backend.vectorstore.store import get_vector_store_manager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/qa", tags=["Q&A"])


# Request / Response models
class AskRequest(BaseModel):
    """Payload for a Q&A request."""
    question: str = Field(..., min_length=1, description="User's question")
    session_id: str = Field("default", description="Session identifier for memory")


class AskResponse(BaseModel):
    """Response from the RAG pipeline."""
    question: str
    answer: str
    session_id: str
    memory_items: int = Field(description="Current number of items in FIFO memory")


class HistoryItem(BaseModel):
    """A single Q&A pair from memory."""
    question: str
    answer: str
    timestamp: str


class HistoryResponse(BaseModel):
    """Full memory history for a session."""
    session_id: str
    items: List[HistoryItem]


# Endpoints
@router.post("/ask", response_model=AskResponse)
async def ask_question(body: AskRequest):
    """
    Answer body.question using the RAG pipeline.

    Flow
    ----
    1. Build the RAG chain (retriever → prompt → LLM → parser).
    2. Invoke the chain with the user's question.
    3. Persist the Q&A pair to FIFO memory for body.session_id.
    4. Return the answer plus current memory item count.

    Parameters
    ----------
    body : AskRequest
        JSON body containing ``question`` and ``session_id``.

    Returns
    -------
    AskResponse
        The model's answer and memory metadata.

    Raises
    ------
    HTTPException 500
        If the chain raises an unexpected error.
    """
    mgr = get_vector_store_manager()
    retriever = mgr.get_retriever()
    chain = build_rag_chain(retriever)

    try:
        answer: str = await chain.ainvoke({"question": body.question})
    except Exception as exc:
        logger.exception("RAG chain error for session '%s'.", body.session_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Persist to FIFO memory
    memory = get_session_memory(body.session_id)
    memory.add_qa(body.question, answer)

    return AskResponse(
        question=body.question,
        answer=answer,
        session_id=body.session_id,
        memory_items=len(memory.get_all_pairs()),
    )


@router.get("/history/{session_id}", response_model=HistoryResponse)
async def get_history(session_id: str):
    """
    Return all Q&A pairs stored in session_id's FIFO memory.

    Parameters
    ----------
    session_id : str
        Path parameter identifying the user session.

    Returns
    -------
    HistoryResponse
        Session ID and list of Q&A items with timestamps.
    """
    memory = get_session_memory(session_id)
    pairs = memory.get_all_pairs()
    return HistoryResponse(
        session_id=session_id,
        items=[
            HistoryItem(
                question=p.question,
                answer=p.answer,
                timestamp=p.timestamp,
            )
            for p in pairs
        ],
    )


@router.delete("/history/{session_id}")
async def clear_history(session_id: str):
    """
    Clear all Q&A memory for session_id.

    Parameters
    ----------
    session_id : str
        Session whose memory should be wiped.

    Returns
    -------
    dict
        Confirmation message.
    """
    memory = get_session_memory(session_id)
    memory.clear()
    return {"message": f"Memory cleared for session '{session_id}'."}