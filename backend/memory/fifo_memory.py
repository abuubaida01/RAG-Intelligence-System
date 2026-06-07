from __future__ import annotations

import json
import logging
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables.history import RunnableWithMessageHistory

from backend.config import settings

logger = logging.getLogger(__name__)

# Directory where per-session JSON files are stored
_MEMORY_DIR = Path("./memory_store")
_MEMORY_DIR.mkdir(exist_ok=True)


# Data model
class QAPair:
    """A single question-answer pair with a UTC timestamp."""

    def __init__(self, question: str, answer: str, ts: Optional[str] = None) -> None:
        self.question = question
        self.answer = answer
        self.timestamp: str = ts or datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "QAPair":
        return cls(d["question"], d["answer"], d.get("timestamp"))


# FIFOMemory
class FIFOMemory(BaseChatMessageHistory):
    """
    FIFO long-term memory limited to max_items Q&A pairs per session.

    Oldest entries are evicted automatically when the deque is full.  The
    entire store is persisted as JSON so it survives server restarts.

    Parameters
    ----------
    session_id : str
        Unique identifier for the user session (e.g. an email or UUID).
    max_items : int
        Maximum number of Q&A pairs to retain.  Defaults to the value in
        settings.max_memory_items.

    Examples
    --------
    >>> mem = FIFOMemory(session_id="user_123")
    >>> mem.add_qa("What is ML?", "Machine Learning is …")
    >>> mem.get_all_pairs()
    [QAPair(question='What is ML?', answer='Machine Learning is …')]
    """

    def __init__(
        self,
        session_id: str,
        max_items: int = settings.max_memory_items,
    ) -> None:
        self.session_id = session_id
        self.max_items = max_items
        self._lock = threading.Lock()
        self._pairs: deque[QAPair] = deque(maxlen=max_items)
        self._file = _MEMORY_DIR / f"{session_id}.json"
        self._load()

    # BaseChatMessageHistory interface
    @property
    def messages(self) -> List[BaseMessage]:
        """
        Return stored Q&A pairs as a flat list of LangChain messages.

        Interleaves HumanMessage (question) and AIMessage (answer)
        so the list can be prepended to any chat prompt as conversation
        history.
        """
        with self._lock:
            result: List[BaseMessage] = []
            for pair in self._pairs:
                result.append(HumanMessage(content=pair.question))
                result.append(AIMessage(content=pair.answer))
            return result

    def add_message(self, message: BaseMessage) -> None:
        """
        Required by BaseChatMessageHistory.

        Pairs are added via :meth:`add_qa`; this method is a no-op stub so
        LangChain's RunnableWithMessageHistory doesn't raise.
        """

    def clear(self) -> None:
        """Remove all stored Q&A pairs and delete the backing JSON file."""
        with self._lock:
            self._pairs.clear()
            if self._file.exists():
                self._file.unlink()
        logger.info("Memory cleared for session '%s'.", self.session_id)

    #  Public helpers ─
    def add_qa(self, question: str, answer: str) -> None:
        """
        Append a Q&A pair.

        When the deque is full (maxlen reached) the oldest entry is
        automatically dropped (FIFO semantics provided by collections.deque).

        Parameters
        ----------
        question : str
            The user's question text.
        answer : str
            The model's answer text.
        """
        with self._lock:
            self._pairs.append(QAPair(question, answer))
            self._persist()
        logger.debug(
            "Memory[%s]: stored Q&A (%d/%d items).",
            self.session_id,
            len(self._pairs),
            self.max_items,
        )

    def get_all_pairs(self) -> List[QAPair]:
        """Return a snapshot of all stored Q&A pairs (oldest first)."""
        with self._lock:
            return list(self._pairs)

    def to_text(self) -> str:
        """
        Format the entire history as a human-readable string.

        Useful when feeding the memory to a summarisation prompt.

        Returns
        -------
        str
            Numbered Q&A history block.
        """
        pairs = self.get_all_pairs()
        if not pairs:
            return "No conversation history yet."
        lines = []
        for i, p in enumerate(pairs, 1):
            lines.append(f"[{i}] Q: {p.question}\n    A: {p.answer}")
        return "\n\n".join(lines)

    #  Persistence helpers 
    def _persist(self) -> None:
        """Serialise the deque to disk as JSON (called while lock is held)."""
        data = [p.to_dict() for p in self._pairs]
        self._file.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _load(self) -> None:
        """Deserialise from disk on initialisation (lock not required yet)."""
        if not self._file.exists():
            return
        try:
            data = json.loads(self._file.read_text(encoding="utf-8"))
            for item in data[-self.max_items :]:
                self._pairs.append(QAPair.from_dict(item))
            logger.debug(
                "Memory[%s]: loaded %d items from disk.",
                self.session_id,
                len(self._pairs),
            )
        except (json.JSONDecodeError, KeyError) as exc:
            logger.warning("Could not load memory for '%s': %s", self.session_id, exc)


# Session store (in-process cache)
_sessions: dict[str, FIFOMemory] = {}
_sessions_lock = threading.Lock()


def get_session_memory(session_id: str) -> FIFOMemory:
    """
    Return the :class:`FIFOMemory` for *session_id*, creating it on first
    access.

    Parameters
    ----------
    session_id : str
        Arbitrary session identifier supplied by the API caller.

    Returns
    -------
    FIFOMemory
        Cached memory object for the session.
    """
    with _sessions_lock:
        if session_id not in _sessions:
            _sessions[session_id] = FIFOMemory(session_id=session_id)
        return _sessions[session_id]


# RunnableWithMessageHistory factory
def wrap_chain_with_memory(chain, session_id: str):
    """
    Wrap a LangChain Runnable with :class:`FIFOMemory`-backed history.

    The returned chain expects {"question": "..."} as input and
    automatically prepends the stored conversation history to every call.

    Parameters
    ----------
    chain : Runnable
        Any LCEL chain that accepts {"question": str} input.
    session_id : str
        Used to look up / create the correct FIFOMemory instance.

    Returns
    -------
    RunnableWithMessageHistory
        Drop-in replacement for *chain* with memory injection.

    Examples
    --------
    >>> chain_with_mem = wrap_chain_with_memory(rag_chain, session_id="alice")
    >>> answer = chain_with_mem.invoke(
    ...     {"question": "What did we discuss?"},
    ...     config={"configurable": {"session_id": "alice"}},
    ... )
    """
    return RunnableWithMessageHistory(
        chain,
        lambda sid: get_session_memory(sid),
        input_messages_key="question",
        history_messages_key="history",
    )