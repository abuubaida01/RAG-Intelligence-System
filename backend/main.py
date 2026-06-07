from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.routers import agent_router, documents_router, qa_router

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# App
app = FastAPI(
    title="RAG Q&A System",
    description=(
        "Document Q&A powered by LangChain, OpenAI, ChromaDB, and a "
        "LLM setup with FIFO long-term memory and a "
        "LangChain summarisation agent."
    ),
    version="1.0.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers 
app.include_router(documents_router)
app.include_router(qa_router)
app.include_router(agent_router)

# Static frontend 
_FRONTEND = Path(__file__).parent.parent / "frontend"

if _FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=str(_FRONTEND)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_frontend():
        """Serve the single-page HTML frontend."""
        return FileResponse(str(_FRONTEND / "index.html"))


# Health 
@app.get("/health", tags=["System"])
async def health():
    """Simple health-check endpoint."""
    return {"status": "ok"}