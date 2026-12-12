"""
settings.py - every setting for the project, read from .env and CHECKED at startup.

Usage anywhere in the project:
    from settings import get_settings
    settings = get_settings()
    settings.llm_model            # "gpt-4.1-mini"
    settings.chunk_size_tokens    # 400

Why not a plain config.py like the movie project?
    pydantic-settings checks every value the moment the app starts:
    a missing API key, a typo like FAISS_INDEX_TYPE=hsnw, or an overlap
    bigger than the chunk size stops the app immediately with a clear
    message - instead of crashing halfway through a user's request.

Run `uv run python settings.py` to print the current settings.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_DIR = Path(__file__).parent


class Settings(BaseSettings):
    """
    Each line below is one setting:   name: type = default
    Any of them can be overridden in .env by its name in CAPITALS,
    e.g.  LLM_MODEL=gpt-4.1   or   USE_RERANKER=false
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_DIR / ".env",   # read values from .env next to this file
        extra="ignore",                  # ignore unrelated lines in .env
    )

    # ------------------------------------------------------------ secrets
    # No default -> REQUIRED. The app refuses to start without it.
    # SecretStr hides the value when printed or logged: SecretStr('**********')
    openai_api_key: SecretStr
    # Protects the API's /ingest endpoint. Not set -> /ingest is switched off.
    admin_api_key: SecretStr | None = None

    # ------------------------------------------------------------ the LLM (writes answers)
    llm_model: str = "gpt-4.1-mini"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)   # 0 = focused, repeatable answers
    llm_max_tokens: int = Field(default=600, gt=0)                # cap on answer length (and cost)

    # ------------------------------------------------------------ embeddings (find passages)
    embedding_model: str = "text-embedding-3-small"          # OpenAI embedding model

    # ------------------------------------------------------------ chunking
    chunk_size_tokens: int = Field(default=400, ge=50, le=2000)
    chunk_overlap_tokens: int = Field(default=60, ge=0)

    # ------------------------------------------------------------ FAISS vector index
    faiss_index_type: Literal["flat", "hnsw"] = "hnsw"
    hnsw_m: int = Field(default=32, ge=4)                # links per node in the HNSW graph
    hnsw_ef_search: int = Field(default=64, ge=1)        # search effort: higher = better recall, slower

    # ------------------------------------------------------------ retrieval
    candidates_per_retriever: int = Field(default=20, ge=1)   # top N from BM25 AND from FAISS
    rrf_k: int = Field(default=60, ge=1)                     # the constant in Reciprocal Rank Fusion
    final_top_k: int = Field(default=5, ge=1, le=20)         # passages given to the LLM
    max_context_tokens: int = Field(default=3000, ge=500)     # cap on the passages' size in the prompt

    # ------------------------------------------------------------ paths and serving
    docs_dir: Path = PROJECT_DIR / "data" / "docs"
    storage_dir: Path = PROJECT_DIR / "storage"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # ------------------------------------------------------------ cross-field checks
    @model_validator(mode="after")
    def check_values_make_sense(self):
        """Rules that involve MORE THAN ONE setting."""
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError(
                f"CHUNK_OVERLAP_TOKENS ({self.chunk_overlap_tokens}) must be smaller than "
                f"CHUNK_SIZE_TOKENS ({self.chunk_size_tokens})"
            )
        if self.final_top_k > self.candidates_per_retriever:
            raise ValueError("FINAL_TOP_K cannot be larger than CANDIDATES_PER_RETRIEVER")
        return self


@lru_cache
def get_settings() -> Settings:
    """
    Build the settings ONCE and reuse them everywhere.
    lru_cache remembers the result, so .env is read only on the first call.
    """
    return Settings()


if __name__ == "__main__":
    settings = get_settings()
    print("Current settings:\n")
    for name, value in settings.model_dump().items():
        print(f"  {name:<26} {value}")