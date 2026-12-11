"""Multi-provider LLM factory for LangChain and Pydantic AI (Gemini, OpenAI, Ollama, Mock)."""

from __future__ import annotations

import os
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.ollama import OllamaProvider
from pydantic_ai.providers.openai import OpenAIProvider

from greenhouse_debrief.config import Settings, get_settings


def get_provider_status(settings: Settings | None = None) -> dict[str, Any]:
    """Inspect configured credentials and active default provider."""
    cfg = settings or get_settings()
    has_gemini = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    has_openai = bool(os.getenv("OPENAI_API_KEY"))
    resolved = cfg.resolve_provider()
    return {
        "configured_mode": cfg.llm_provider,
        "resolved_provider": resolved,
        "has_gemini_key": has_gemini,
        "has_openai_key": has_openai,
        "ollama_base_url": cfg.ollama_base_url,
        "models": {
            "gemini": cfg.gemini_model,
            "openai": cfg.openai_model,
            "ollama": cfg.ollama_model,
        },
    }


def create_langchain_chat_model(
    provider: str | None = None,
    model_name: str | None = None,
    settings: Settings | None = None,
) -> BaseChatModel | None:
    """Create a LangChain BaseChatModel for live providers, or None in mock mode."""
    cfg = settings or get_settings()
    resolved = cfg.resolve_provider(provider)
    if resolved == "mock":
        return None
    if resolved == "gemini":
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        return ChatGoogleGenerativeAI(
            model=model_name or cfg.gemini_model,
            google_api_key=api_key,
            temperature=0.0,
        )
    if resolved == "openai":
        return ChatOpenAI(
            model=model_name or cfg.openai_model,
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            temperature=0.0,
        )
    if resolved == "ollama":
        return ChatOllama(
            model=model_name or cfg.ollama_model,
            base_url=cfg.ollama_base_url,
            temperature=0.0,
        )
    return None


def create_pydantic_ai_model(
    provider: str | None = None,
    model_name: str | None = None,
    settings: Settings | None = None,
) -> GoogleModel | OpenAIChatModel | OllamaModel | None:
    """Create a Pydantic AI Model for live providers, or None when using deterministic FunctionModel."""
    cfg = settings or get_settings()
    resolved = cfg.resolve_provider(provider)
    if resolved == "mock":
        return None
    if resolved == "gemini":
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        return GoogleModel(
            model_name or cfg.gemini_model,
            provider=GoogleProvider(api_key=api_key),
        )
    if resolved == "openai":
        return OpenAIChatModel(
            model_name or cfg.openai_model,
            provider=OpenAIProvider(api_key=os.getenv("OPENAI_API_KEY")),
        )
    if resolved == "ollama":
        base = f"{cfg.ollama_base_url.rstrip('/')}/v1"
        return OllamaModel(
            model_name or cfg.ollama_model,
            provider=OllamaProvider(base_url=base),
        )
    return None
