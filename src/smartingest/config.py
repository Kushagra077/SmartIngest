"""Application configuration.

Settings are loaded from environment variables (and an optional ``.env`` file)
using ``pydantic-settings`` so that every value is typed and validated at
startup rather than failing deep inside a request.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings sourced from the environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Gemini ---
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    # Ordered backup models tried (in order) when the primary is unavailable:
    # retired, rate-limited, overloaded or too slow. Comma-separated.
    gemini_model_fallbacks: str = "gemini-3.8-flash,gemini-3.6-flash"
    # Per-request limit before moving to the next model. The API rejects
    # deadlines shorter than 10 seconds. A 6-page invoice can need about 30.
    gemini_timeout_seconds: float = Field(default=60.0, ge=10.0)
    # Space out calls to the primary model to stay under a per-minute quota, e.g.
    # 15 on the free tier of gemini-3.5-flash-lite; 0 means no pacing.
    gemini_requests_per_minute: int = Field(default=0, ge=0)

    # --- Where the model runs ---
    # "local" sends documents only to the server below, never to Gemini.
    smartingest_llm_backend: Literal["gemini", "local"] = "gemini"
    local_llm_url: str = "http://127.0.0.1:8080"
    local_llm_model: str = "qwen3.5-2b"
    # OCR reads PDFs and images and the model only gets text. Turn it off for a
    # model that reads images itself.
    local_ocr: bool = True
    # A small model on a laptop can need minutes for a long document.
    local_llm_timeout_seconds: float = Field(default=600.0, ge=10.0)

    # --- LangSmith ---
    langsmith_tracing: bool = False
    langsmith_api_key: str | None = None
    langsmith_project: str = "smartingest"

    # --- Application paths ---
    smartingest_db_path: str = "data/jobs.db"
    smartingest_upload_dir: str = "data/uploads"
    smartingest_rules_path: str = "config/rules.yaml"

    # --- Pipeline behaviour ---
    # Default to mock mode so the project runs end-to-end with no API key.
    smartingest_mock_llm: bool = True
    smartingest_min_confidence: float = 0.75
    smartingest_max_retries: int = 2
    # Whether a clean document may skip the person. Unset: yes, except with a
    # local model, which misread too much in the eval to be trusted alone.
    smartingest_auto_approve: bool | None = None

    # --- Guardrails ---
    smartingest_enable_guardrails: bool = True
    smartingest_max_file_size_mb: float = 25.0

    # --- Rate limiting (protects the LLM free tier on a public demo) ---
    smartingest_rate_limit_enabled: bool = True
    smartingest_rate_limit_per_minute: int = 10  # per client IP
    smartingest_rate_limit_per_day: int = 200  # global cap across all clients

    # --- Public deployment ---
    # When set, every endpoint except /healthz needs it in the X-API-Key header.
    smartingest_api_key: str | None = None
    # Delete finished jobs and their files after this many minutes; 0 keeps them.
    smartingest_retention_minutes: int = Field(default=0, ge=0)

    # --- Frontend ---
    smartingest_api_url: str = "http://localhost:8000"

    @property
    def gemini_model_chain(self) -> list[str]:
        """Ordered, de-duplicated list of models to try: primary then fallbacks."""
        chain = [self.gemini_model]
        chain += [m.strip() for m in self.gemini_model_fallbacks.split(",") if m.strip()]
        seen: set[str] = set()
        return [m for m in chain if not (m in seen or seen.add(m))]

    @property
    def use_mock_llm(self) -> bool:
        """Whether to use deterministic stub responses instead of a model.

        Mock mode is forced on when Gemini is chosen and no API key is configured,
        so the pipeline never hard-fails purely for lack of credentials.
        """
        no_key = self.smartingest_llm_backend == "gemini" and not self.gemini_api_key
        return self.smartingest_mock_llm or no_key

    @property
    def auto_approve(self) -> bool:
        """Whether the Router may approve a document without a person."""
        if self.smartingest_auto_approve is not None:
            return self.smartingest_auto_approve
        return self.use_mock_llm or self.smartingest_llm_backend != "local"

    @property
    def model_name(self) -> str:
        """The model that reads documents, for reports."""
        if self.use_mock_llm:
            return "mock"
        local = self.smartingest_llm_backend == "local"
        return self.local_llm_model if local else self.gemini_model


@lru_cache
def get_settings() -> Settings:
    """Return a cached :class:`Settings` instance."""
    return Settings()
