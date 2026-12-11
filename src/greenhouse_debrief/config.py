"""Runtime configuration for the Greenhouse Structured Interview Debrief Agent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseSettings):
    """Application settings loaded from environment variables or defaults."""

    model_config = SettingsConfigDict(env_prefix="DEBRIEF_", extra="ignore")

    llm_provider: Literal["auto", "mock", "gemini", "openai", "ollama"] = "auto"
    gemini_model: str = "gemini-2.5-flash"
    openai_model: str = "gpt-4o-mini"
    ollama_model: str = "llama3.2"
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    data_dir: Path = PROJECT_ROOT / "data"
    rubrics_path: Path = PROJECT_ROOT / "data" / "rubrics.json"
    dataset_path: Path = PROJECT_ROOT / "data" / "eval_dataset.json"
    memory_db_path: Path = PROJECT_ROOT / "data" / "debrief_memory.db"

    def resolve_provider(self, override: str | None = None) -> Literal["mock", "gemini", "openai", "ollama"]:
        """Resolve which LLM backend to use based on override, env, and available keys."""
        choice = (override or self.llm_provider or "auto").lower()
        if choice in ("mock", "gemini", "openai", "ollama"):
            if choice == "gemini" and not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
                return "mock"
            if choice == "openai" and not os.getenv("OPENAI_API_KEY"):
                return "mock"
            return choice  # type: ignore[return-value]

        # Auto-detection order: Gemini -> OpenAI -> Mock deterministic fallback
        if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            return "gemini"
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        return "mock"


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
