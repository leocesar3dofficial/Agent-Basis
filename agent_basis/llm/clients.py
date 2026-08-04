import json
import requests

from .base import BaseLLMClient, LLMConfig, LLMResponse


class GroqClient(BaseLLMClient):
    """Concrete LLM client for Groq's hosted inference API."""

    BASE_URL = "https://api.groq.com/openai/v1"

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {config.api_key}",
                "Content-Type": "application/json",
            }
        )

    def complete(self, prompt: str, **kwargs) -> LLMResponse:
        return self.chat([{"role": "user", "content": prompt}], **kwargs)

    def chat(self, messages: list[dict], **kwargs) -> LLMResponse:
        params = self._merge_params(**kwargs)
        payload = {
            "model": params.pop("model"),
            "messages": messages,
            "max_tokens": params.pop("max_tokens", 1000),
            "temperature": params.pop("temperature", 1.0),
            "stream": False,
            **params,
        }

        url: str = f"{self.BASE_URL}/chat/completions"
        resp = self.session.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()

        choice = data["choices"][0]["message"]
        usage = data.get("usage", {})

        return LLMResponse(
            text=choice["content"],
            model=data.get("model", self.config.model),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            finish_reason=data["choices"][0].get("finish_reason"),
            raw=data,
        )

    def stream(self, messages: list[dict], **kwargs):
        params = self._merge_params(**kwargs)
        payload = {
            "model": params.pop("model"),
            "messages": messages,
            "max_tokens": params.pop("max_tokens", 1000),
            "temperature": params.pop("temperature", 1.0),
            "stream": True,
            **params,
        }

        with self.session.post(f"{self.BASE_URL}/chat/completions", json=payload, stream=True) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                line = line.decode("utf-8")
                if not line.startswith("data: "):
                    continue
                data_str = line[len("data: "):]
                if data_str.strip() == "[DONE]":
                    break
                chunk = json.loads(data_str)
                delta = chunk["choices"][0]["delta"]
                if "content" in delta:
                    yield delta["content"]


class OllamaClient(BaseLLMClient):
    """Concrete LLM client for local Ollama models."""

    def __init__(self, config: LLMConfig, base_url: str = "http://localhost:11434"):
        super().__init__(config)
        self.base_url = base_url.rstrip("/")

    def complete(self, prompt: str, **kwargs) -> LLMResponse:
        return self.chat([{"role": "user", "content": prompt}], **kwargs)

    def chat(self, messages: list[dict], **kwargs) -> LLMResponse:
        params = self._merge_params(**kwargs)
        payload = {
            "model": params.pop("model"),
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": params.pop("temperature", 1.0),
                "num_predict": params.pop("max_tokens", 1000),
            },
        }
        payload["options"].update(params)

        resp = requests.post(f"{self.base_url}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()

        return LLMResponse(
            text=data["message"]["content"],
            model=data.get("model", self.config.model),
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            finish_reason=data.get("done_reason"),
            raw=data,
        )

    def stream(self, messages: list[dict], **kwargs):
        params = self._merge_params(**kwargs)
        payload = {
            "model": params.pop("model"),
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": params.pop("temperature", 1.0),
                "num_predict": params.pop("max_tokens", 1000),
            },
        }
        payload["options"].update(params)

        with requests.post(f"{self.base_url}/api/chat", json=payload, stream=True) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if chunk.get("done"):
                    break
                yield chunk["message"]["content"]
