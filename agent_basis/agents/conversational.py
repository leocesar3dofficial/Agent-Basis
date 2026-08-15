from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..llm.base import BaseLLMClient, LLMResponse
from .base import ComputationalAgent, Message


class ConversationalAgent(ComputationalAgent):
    """Agent-to-agent conversational agent backed by a non-streaming LLM client.

    Each `step()` call:
      - perceive(observation) -> update_state() appends the incoming utterance
        to the conversation as a 'user' turn
      - decide() -> calls llm_client.chat(...) (non-streaming) for the reply
      - act(action) -> appends the reply as an 'assistant' turn and returns it
    """

    def __init__(
        self,
        name: str,
        llm_client: BaseLLMClient,
        system_prompt: str = "",
        **llm_kwargs: Any,
    ):
        super().__init__(name)
        self.llm_client = llm_client
        self.system_prompt = system_prompt
        self.llm_kwargs = llm_kwargs  # e.g. model="ministral-3:8b", temperature=0.7

        self.conversation: List[Dict[str, str]] = []
        if system_prompt:
            self.conversation.append({"role": "system", "content": system_prompt})

        self._pending_action: Optional[str] = None

    def update_state(self, observation: Any) -> None:
        """Record the incoming utterance (from the other agent) as a user turn."""
        text = self._extract_text(observation)
        self.beliefs["last_input"] = text
        self.conversation.append({"role": "user", "content": text})

    def decide(self) -> Any:
        """Ask the LLM (blocking, non-streaming) for the next utterance."""
        response: LLMResponse = self.llm_client.chat(
            self.conversation,
            **self.llm_kwargs,
        )
        self._pending_action = response.text
        return response.text

    def act(self, action: Any) -> Any:
        """Record our own utterance in the conversation history and return it."""
        self.conversation.append({"role": "assistant", "content": action})
        return action

    def learn(self, feedback: Any) -> None:
        """No-op adaptation hook; override if you want critique/self-correction."""

    @staticmethod
    def _extract_text(observation: Any) -> str:
        if isinstance(observation, Message):
            return str(observation.content)
        return str(observation)