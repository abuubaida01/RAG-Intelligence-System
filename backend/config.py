from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    """
    Application-wide configuration.

    All fields can be overridden by the matching environment variable or a
    .env file placed at the project root.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    #  LLM keys 
    openai_api_key: str = Field(..., description="OpenAI secret key (primary LLM)")
    anthropic_api_key: str = Field(..., description="Anthropic key (fallback LLM)")

    #  Primary model IDs 
    openai_model: str = Field("gpt-4o-mini", description="OpenAI chat model name")
    anthropic_model: str = Field(
        "claude-opus-4-5", description="Anthropic model used as fallback"
    )

    #  Embedding 
    embedding_model: str = Field(
        "text-embedding-3-small", description="OpenAI embedding model"
    )

    #  Vector store 
    chroma_persist_dir: str = Field(
        "./chroma_db", description="Directory where Chroma persists its data"
    )
    chroma_collection: str = Field(
        "rag_docs", description="Chroma collection name for user documents"
    )

    #  Memory 
    max_memory_items: int = Field(
        10, description="Maximum Q&A pairs kept in long-term FIFO memory"
    )

    #  RAG retrieval 
    retriever_k: int = Field(
        4, description="Number of document chunks returned by the retriever"
    )
    chunk_size: int = Field(1000, description="Character size of each text chunk")
    chunk_overlap: int = Field(200, description="Overlap between consecutive chunks")

    #  Email (SMTP) 
    smtp_host: str = Field("smtp.gmail.com", description="SMTP server hostname")
    smtp_port: int = Field(587, description="SMTP server port")
    smtp_user: str = Field("", description="SMTP login username / sender address")
    smtp_password: str = Field("", description="SMTP login password / app-password")


# Module-level singleton — import this everywhere.
settings = Settings()