from __future__ import annotations

from .base import LLMConfig
from .clients import GroqClient, OllamaClient


def build_groq_client(model: str, api_key: str) -> GroqClient:
    return GroqClient(LLMConfig(model=model, api_key=api_key))


def build_ollama_client(model: str, api_key: str = "") -> OllamaClient:
    return OllamaClient(LLMConfig(model=model, api_key=api_key))
