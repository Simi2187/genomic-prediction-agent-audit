"""Minimal OpenAI-compatible chat client (works with Ollama, vLLM, SGLang or a hosted API)."""

from __future__ import annotations

import os
import re
import time
from urllib.parse import urlparse

import httpx


class ChatClient:
    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 temperature: float = 0.8, max_tokens: int = 4096, timeout_s: float = 600.0,
                 extra_body: dict | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("BVG_API_KEY", "none")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.extra_body = extra_body or {}

    def chat(self, system: str, user: str, retries: int = 6) -> dict:
        payload = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                   **self.extra_body}
        # A local server must never be reached through the system HTTP(S)_PROXY: a desktop proxy
        # intermittently answered 503 for 127.0.0.1 and aborted three P1 runs (CHANGELOG v0.2.2).
        local = urlparse(self.base_url).hostname in ("127.0.0.1", "localhost", "::1")
        last = None
        for attempt in range(retries):
            try:
                t0 = time.time()
                with httpx.Client(trust_env=not local, timeout=self.timeout_s) as client:
                    r = client.post(f"{self.base_url}/chat/completions", json=payload,
                                    headers={"Authorization": f"Bearer {self.api_key}"})
                r.raise_for_status()
                body = r.json()
                text = body["choices"][0]["message"]["content"] or ""
                return {"text": strip_thinking(text), "usage": body.get("usage", {}),
                        "latency_s": time.time() - t0}
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                last = exc
                time.sleep(min(60, 5 * 2 ** attempt))
        raise RuntimeError(f"LLM call failed after {retries} attempts: {last}")


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def extract_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    blocks = [b for b in blocks if "def fit_predict" in b]
    return blocks[-1].strip() + "\n" if blocks else None
