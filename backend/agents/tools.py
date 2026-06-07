"""
Each tool is defined with @tool (LangChain's StructuredTool factory)
so the agent can discover its name, description, and typed arguments via the
OpenAI function-calling interface.
"""

from __future__ import annotations

import logging
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from langchain_core.tools import tool

from backend.config import settings
from backend.memory.fifo_memory import get_session_memory
from backend.vectorstore.store import get_vector_store_manager

logger = logging.getLogger(__name__)


@tool
def summarize_documents_tool(max_chunks: int = 20) -> str:
    """
    Retrieve and concatenate the first max_chunks document chunks from the
    vector store so the agent can summarise the uploaded content.

    Parameters
    ----------
    max_chunks : int
        How many raw chunks to include.  Keep small to stay within context
        limits.

    Returns
    -------
    str
        Raw document text (truncated to max_chunks chunks), or an
        informative message if no documents are indexed.
    """
    mgr = get_vector_store_manager()
    results = mgr.store.get()
    documents_text = results.get("documents", [])

    if not documents_text:
        return "No documents are currently indexed in the vector store."

    sampled = documents_text[:max_chunks]
    combined = "\n\n---\n\n".join(sampled)
    logger.debug("summarize_documents_tool: returning %d chunks.", len(sampled))
    return combined


@tool
def summarize_qa_history_tool(session_id: str) -> str:
    """
    Retrieve and format the Q&A history for session_id so the agent can
    produce a concise summary of the conversation.

    Parameters
    ----------
    session_id : str
        The user's session identifier used to look up FIFO memory.

    Returns
    -------
    str
        A formatted, numbered list of Q&A pairs, or a placeholder string if
        no history exists.
    """
    memory = get_session_memory(session_id)
    history_text = memory.to_text()
    logger.debug("summarize_qa_history_tool: session='%s'.", session_id)
    return history_text


@tool
def send_email_tool(
    recipient_email: str,
    subject: str,
    body: str,
) -> str:
    """
    Send a plain-text email via SMTP to recipient_email.

    Uses the SMTP credentials configured in settings (smtp_host,
    smtp_port, smtp_user, smtp_password).

    Parameters
    ----------
    recipient_email : str Destination email address.
    subject : str Email subject line.
    body : str Plain-text email body (typically a generated summary).

    Returns
    -------
    str
        Success or error message confirming the outcome.
    """
    if not settings.smtp_user or not settings.smtp_password:
        return (
            "Email not sent: SMTP credentials are not configured. "
            "Set SMTP_USER and SMTP_PASSWORD in your .env file."
        )

    msg = MIMEMultipart("alternative")
    msg["From"] = settings.smtp_user
    msg["To"] = recipient_email
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    try:
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port) as server:
            server.ehlo()
            server.starttls()
            server.login(settings.smtp_user, settings.smtp_password)
            server.sendmail(settings.smtp_user, recipient_email, msg.as_string())
        logger.info("Email sent to '%s' (subject='%s').", recipient_email, subject)
        return f"Email successfully sent to {recipient_email}."
    except smtplib.SMTPException as exc:
        logger.error("SMTP error: %s", exc)
        return f"Failed to send email: {exc}"


# Tool registry
ALL_TOOLS = [
    summarize_documents_tool,
    summarize_qa_history_tool,
    send_email_tool,
]
"""All tools exported for use by the summarisation agent."""