"""Lightweight OpenAI / ModelScope API-Inference compatible LLM client using httpx."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import httpx


def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    """Robustly extracts a JSON object from plain JSON or markdown-fenced LLM output."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response content")
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if fence_match:
        return json.loads(fence_match.group(1))
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])
    return json.loads(text)


class OpenAICompatibleLLMClient:
    """Connects to ModelScope API-Inference (`Qwen/Qwen4-35B-A3B`, `Qwen/Qwen3.8-Flash-Next`), DashScope, or vLLM."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 40.0,
        max_retries: int = 3,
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
        self.model = model or os.getenv("FINRSI_LLM_MODEL") or "Qwen/Qwen4-35B-A3B"
        self.timeout = timeout
        self.max_retries = max_retries

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.15,
        max_tokens: int = 500,
    ) -> tuple[dict[str, Any], int, float]:
        """Executes a structured JSON chat completion and returns (parsed_json, total_tokens, latency_ms)."""
        if not self.is_configured:
            raise RuntimeError(
                "No LLM API key configured. Set MODELSCOPE_API_KEY or OPENAI_API_KEY for live Qwen calls."
            )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "enable_thinking": False,
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                    if resp.status_code in (429, 502, 503, 504) and attempt < self.max_retries - 1:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    data = resp.json()

                latency_ms = (time.perf_counter() - t0) * 1000.0
                content = data["choices"][0]["message"].get("content") or ""
                parsed = _extract_json_dict(content)
                tokens = int(data.get("usage", {}).get("total_tokens", 0))
                return parsed, tokens, latency_ms
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries - 1:
                    time.sleep(1.0 * (attempt + 1))

        raise RuntimeError(f"LLM chat_json failed after {self.max_retries} attempts: {last_err}") from last_err
