from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.agents.summary_agent import run_summary_agent

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/agent", tags=["Agent"])


# Request / Response models
class AgentRequest(BaseModel):
    """
    Payload for the agent endpoint.

    Examples
    --------
    {"instruction": "Summarise my docs and email me at bob@example.com",
       "session_id": "bob_session"}
    """
    instruction: str = Field(
        ...,
        min_length=1,
        description=(
            "Natural-language instruction for the agent.  It can request "
            "document summarisation, Q&A history summarisation, email delivery, "
            "or any combination."
        ),
    )
    session_id: str = Field(
        "default",
        description="Session identifier used to look up Q&A memory.",
    )


class AgentResponse(BaseModel):
    """Agent's final textual output."""
    output: str
    session_id: str


# Endpoints
@router.post("/run", response_model=AgentResponse)
async def run_agent(body: AgentRequest):
    """
    Execute the summarisation agent with *body.instruction*.

    The agent decides which tools to call (document summary, Q&A history
    summary, email) based on the instruction.  It may make multiple
    sequential tool calls before returning a final answer.

    Parameters
    ----------
    body : AgentRequest
        instruction — what the user wants the agent to do.
        session_id  — used by the Q&A history tool.

    Returns
    -------
    AgentResponse
        The agent's final output string.

    Raises
    ------
    HTTPException 500
        If the agent raises an unexpected error.
    """
    try:
        result = await run_summary_agent(
            user_request=body.instruction,
            session_id=body.session_id,
        )
    except Exception as exc:
        logger.exception("Agent error for session '%s'.", body.session_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return AgentResponse(
        output=result.get("output", "Agent completed without output."),
        session_id=body.session_id,
    )