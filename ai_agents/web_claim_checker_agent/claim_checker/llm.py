"""Chat model client for Ollama or any other OpenAI-compatible server."""

from __future__ import annotations

import os
from typing import Any

from openai import OpenAI

DEFAULT_BASE_URL = "http://localhost:11434/v1"  # Ollama
DEFAULT_MODEL = "qwen3.5:9b"


class OpenAICompatibleModel:
    """Talks to Ollama by default. Set LLM_BASE_URL, LLM_MODEL and LLM_API_KEY for another server."""

    def __init__(
        self, base_url: str | None = None, model: str | None = None, api_key: str | None = None
    ) -> None:
        self.base_url = base_url or os.getenv("LLM_BASE_URL") or DEFAULT_BASE_URL
        self.model = model or os.getenv("LLM_MODEL") or DEFAULT_MODEL
        # Ollama ignores the key, but the SDK needs a non-empty value.
        self.client = OpenAI(base_url=self.base_url, api_key=api_key or os.getenv("LLM_API_KEY") or "ollama")

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0}
        if tools:
            kwargs["tools"] = tools
        message = self.client.chat.completions.create(**kwargs).choices[0].message
        calls = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            }
            for call in message.tool_calls or []
        ]
        return {"content": message.content or "", "tool_calls": calls}
