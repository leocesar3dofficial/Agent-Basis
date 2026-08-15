from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: Optional[str] = None
    raw: Optional[dict] = None


@dataclass
class LLMConfig:
    model: str
    api_key: str
    max_tokens: int = 1000
    temperature: float = 1.0
    think: bool = False  # whether to use "think" mode (if supported by the LLM)
    extra_params: dict = field(default_factory=dict)


class BaseLLMClient(ABC):
    """Abstract base class for LLM API clients."""

    def __init__(self, config: LLMConfig):
        self.config = config

    @abstractmethod
    def complete(self, prompt: str, **kwargs) -> LLMResponse:
        """Send a single-turn prompt and return a response."""

    @abstractmethod
    def chat(self, messages: list[dict], **kwargs) -> LLMResponse:
        """Send a multi-turn conversation and return a response."""

    @abstractmethod
    def stream(self, messages: list[dict], **kwargs):
        """Yield response chunks as they arrive."""

    def _merge_params(self, **kwargs) -> dict:
        """Helper to merge instance config with call-specific overrides."""
        params = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "think": self.config.think,
            **self.config.extra_params,
        }
        params.update(kwargs)
        return params
