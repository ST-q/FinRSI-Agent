"""Lightweight OpenAI / ModelScope Qwen API-Inference compatible LLM client using httpx."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx


class OpenAICompatibleLLMClient:
    """Connects to ModelScope API-Inference (`Qwen/*`), DashScope, vLLM, or SGLang endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv("FINRSI_LLM_BASE_URL")
            or "https://api-inference.modelscope.cn/v1"
        ).rstrip("/")
        self.api_key = (
            api_key
            or os.getenv("MODELSCOPE_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or ""
        )
        self.model = model or os.getenv("FINRSI_LLM_MODEL") or "Qwen/Qwen2.5-72B-Instruct"
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 600,
    ) -> tuple[dict[str, Any], int, float]:
        """Executes a structured JSON chat completion and returns (parsed_json, total_tokens, latency_ms)."""
        if not self.is_configured:
            raise RuntimeError(
                "No LLM API key configured. Set MODELSCOPE_API_KEY or OPENAI_API_KEY for live Qwen calls."
            )
        t0 = time.perf_counter()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        content = data["choices"][0]["message"]["content"]
        tokens = int(data.get("usage", {}).get("total_tokens", 0))
        return json.loads(content), tokens, latency_ms
