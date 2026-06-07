from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import List

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from backend.vectorstore.store import get_vector_store_manager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["Documents"])

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".docx"}


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------
class UploadResponse(BaseModel):
    """Response returned after a successful document upload."""
    filename: str
    chunks_ingested: int
    message: str


class ListResponse(BaseModel):
    """Response listing indexed document sources."""
    sources: List[str]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@router.post("/upload", response_model=List[UploadResponse])
async def upload_documents(files: List[UploadFile] = File(...)):
    """
    Upload and ingest one or more documents into the vector store.

    Accepts `.pdf`, `.txt`, and `.docx` files.  Each file is written to a
    temporary directory, loaded by the appropriate LangChain loader, split
    into chunks, embedded, and stored in Chroma.

    Parameters
    ----------
    files : list[UploadFile]
        Multipart file uploads from the request.

    Returns
    -------
    list[UploadResponse]
        One entry per uploaded file with chunk count.

    Raises
    ------
    HTTPException 400
        If a file has an unsupported extension.
    HTTPException 500
        If ingestion fails for any reason.
    """
    mgr = get_vector_store_manager()
    responses: List[UploadResponse] = []

    for upload in files:
        suffix = Path(upload.filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{suffix}'. Allowed: {ALLOWED_EXTENSIONS}",
            )

        # Write to a temp file so LangChain loaders can open it by path
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            content = await upload.read()
            tmp.write(content)
            tmp_path = tmp.name

        try:
            chunks = mgr.ingest_file(tmp_path)
        except Exception as exc:
            logger.exception("Ingestion failed for '%s'.", upload.filename)
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        responses.append(
            UploadResponse(
                filename=upload.filename,
                chunks_ingested=chunks,
                message="Ingested successfully.",
            )
        )
        logger.info("Uploaded & ingested '%s' (%d chunks).", upload.filename, chunks)

    return responses


@router.get("/list", response_model=ListResponse)
async def list_documents():
    """
    Return a list of all document source names currently in the vector store.

    Returns
    -------
    ListResponse
        Object with a ``sources`` list of filename strings.
    """
    mgr = get_vector_store_manager()
    return ListResponse(sources=mgr.list_sources())


@router.delete("/{source}")
async def delete_document(source: str):
    """
    Remove all indexed chunks for the document named *source*.

    Parameters
    ----------
    source : str
        The filename (e.g. ``"report.pdf"``) used as the ``source`` metadata
        key during ingestion.

    Returns
    -------
    dict
        Confirmation message.
    """
    mgr = get_vector_store_manager()
    mgr.delete_by_source(source)
    return {"message": f"All chunks for '{source}' have been deleted."}