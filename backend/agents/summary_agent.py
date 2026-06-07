from __future__ import annotations

import logging
from typing import Any, Dict

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from backend.agents.tools import ALL_TOOLS
from backend.config import settings

logger = logging.getLogger(__name__)

# System prompt
_AGENT_SYSTEM = """You are a helpful document analysis assistant.
You have access to tools that can:
  1. Retrieve and summarise the uploaded documents.
  2. Retrieve and summarise the user's Q&A history.
  3. Send an email with the summary.

Always produce clear, concise summaries.  Do not fabricate information.
When asked to email, compose a professional subject line and body, then call
the send_email_tool.
"""

AGENT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _AGENT_SYSTEM),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)
"""
Prompt template for the summarisation agent.

agent_scratchpad is filled automatically by AgentExecutor with
intermediate tool call / result messages so the model can reason step-by-step.
"""


# Agent factory
def build_summary_agent() -> AgentExecutor:
    """
    Build and return the summarisation AgentExecutor.

    Uses the primary OpenAI model directly (not the llm wrapper)
    because create_openai_tools_agent requires an OpenAI-compatible
    model.  The llm model is used for the RAG chain; here the agent
    falls back gracefully via handle_parsing_errors.

    Returns
    -------
    AgentExecutor
        Configured agent ready to .invoke() or .ainvoke().
    """

    llm = ChatOpenAI(
        model=settings.openai_model,
        temperature=0.0,
        api_key=settings.openai_api_key,
    )

    agent = create_openai_tools_agent(
        llm=llm,
        tools=ALL_TOOLS,
        prompt=AGENT_PROMPT,
    )

    executor = AgentExecutor(
        agent=agent,
        tools=ALL_TOOLS,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=6,
        return_intermediate_steps=False,
    )

    logger.debug("Summarisation AgentExecutor built.")
    return executor


# Convenience async runner
async def run_summary_agent(user_request: str, session_id: str) -> Dict[str, Any]:
    """
    Run the summarisation agent asynchronously.

    Injects session_id into the user request so the Q&A history tool can
    look up the correct memory store.

    Parameters
    ----------
    user_request : str
        Natural-language instruction from the user (e.g. "summarise and email
        me at bob@example.com").
    session_id : str
        Session identifier appended to the input so the agent passes it to
        summarize_qa_history_tool.

    Returns
    -------
    dict
        AgentExecutor output dict with at least an output key containing
        the agent's final response.
    """
    agent = build_summary_agent()

    # Append session context so the agent can pass it to history tool
    augmented_input = (
        f"{user_request}\n\n[session_id for history lookup: {session_id}]"
    )

    result = await agent.ainvoke({"input": augmented_input})
    logger.info("Agent completed for session '%s'.", session_id)
    return result