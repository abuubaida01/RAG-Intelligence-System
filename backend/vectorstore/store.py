from __future__ import annotations

import logging
from typing import List, Optional

from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import settings

logger = logging.getLogger(__name__)


# VectorStoreManager
class VectorStoreManager:
    """
    Singleton-style manager for the application's Chroma vector store.

    The store persists to settings.chroma_persist_dir so documents
    survive server restarts.

    Parameters
    ----------
    collection_name : str, optional
        Chroma collection to use.  Defaults to settings.chroma_collection.

    Examples
    --------
    >>> mgr = VectorStoreManager()
    >>> mgr.ingest_documents(docs, source="report.pdf")
    >>> retriever = mgr.get_retriever(k=4)
    """

    def __init__(self, collection_name: Optional[str] = None) -> None:
        self._embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
        )
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self._store = Chroma(
            collection_name=collection_name or settings.chroma_collection,
            embedding_function=self._embeddings,
            persist_directory=settings.chroma_persist_dir,
        )
        logger.info(
            "VectorStoreManager initialised (collection='%s', persist='%s').",
            collection_name or settings.chroma_collection,
            settings.chroma_persist_dir,
        )

    # Ingestion 
    def ingest_documents(
        self, documents: List[Document], source: str = "unknown"
    ) -> int:
        """
        Split *documents* into chunks and add them to the vector store.

        Parameters
        ----------
        documents : list[Document]
            Raw Document objects loaded from a file.
        source : str
            Human-readable label stored in each chunk's metadata source
            field.  Typically the original filename.

        Returns
        -------
        int
            Number of chunks ingested.
        """
        # Tag every document with the source filename
        for doc in documents:
            doc.metadata.setdefault("source", source)

        chunks = self._splitter.split_documents(documents)
        self._store.add_documents(chunks)
        logger.info("Ingested %d chunks from '%s'.", len(chunks), source)
        return len(chunks)

    def ingest_file(self, file_path: str) -> int:
        """
        Load a file from disk, split it, and add to the vector store.

        Supported formats: .pdf, .txt, .docx.

        Parameters
        ----------
        file_path : str
            Absolute or relative path to the file.

        Returns
        -------
        int
            Number of chunks added.

        Raises
        ------
        ValueError
            If the file extension is not supported.
        """
        path = file_path.lower()
        if path.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        elif path.endswith(".txt"):
            loader = TextLoader(file_path, encoding="utf-8")
        elif path.endswith(".docx"):
            loader = Docx2txtLoader(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_path}")

        docs = loader.load()
        return self.ingest_documents(docs, source=file_path.split("/")[-1])

    #  Retrieval 
    def get_retriever(self, k: Optional[int] = None) -> VectorStoreRetriever:
        """
        Return a VectorStoreRetriever configured for similarity search.

        Parameters
        ----------
        k : int, optional
            Number of chunks to retrieve per query.  Defaults to
            settings.retriever_k.

        Returns
        -------
        VectorStoreRetriever
            Drop-in retriever for LCEL chains.
        """
        return self._store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k or settings.retriever_k},
        )

    #  Management 
    def delete_by_source(self, source: str) -> None:
        """
        Remove all chunks whose source metadata matches *source*.

        Parameters
        ----------
        source : str
            The filename / label used during ingestion.
        """
        results = self._store.get(where={"source": source})
        ids = results.get("ids", [])
        if ids:
            self._store.delete(ids=ids)
            logger.info("Deleted %d chunks for source '%s'.", len(ids), source)

    def list_sources(self) -> List[str]:
        """
        Return a deduplicated list of all indexed source filenames.

        Returns
        -------
        list[str]
            Unique source labels in the collection.
        """
        all_meta = self._store.get()["metadatas"] or []
        return list({m.get("source", "unknown") for m in all_meta})

    @property
    def store(self) -> Chroma:
        """Direct access to the underlying Chroma instance."""
        return self._store


# Module-level singleton
_manager: Optional[VectorStoreManager] = None


def get_vector_store_manager() -> VectorStoreManager:
    """
    Return the application-wide :class:`VectorStoreManager` singleton.

    Creates it on first call.

    Returns
    -------
    VectorStoreManager
    """
    global _manager
    if _manager is None:
        _manager = VectorStoreManager()
    return _manager