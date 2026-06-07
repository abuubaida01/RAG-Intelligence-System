"""routers – FastAPI route handlers."""
from .documents import router as documents_router
from .qa import router as qa_router
from .agent import router as agent_router

__all__ = ["documents_router", "qa_router", "agent_router"]