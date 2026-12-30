"""Track 7 (T063-T065, T067): Hybrid API + local Ollama/GGUF brain router + low-RAM guard."""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Callable, Optional

from v151.agency import system_health


def check_ram_headroom(min_free_mb: int = 400) -> dict[str, Any]:
    """T067: Guardrail preventing heavy local model loads when laptop RAM is critically low."""
    h = system_health(".")
    ram = h.get("ram")
    if not ram:
        return {"ok": True, "available_mb": None}
    avail = int(ram["available_mb"])
    return {"ok": avail >= min_free_mb, "available_mb": avail, "min_free_mb": min_free_mb}


class OllamaLocalBrain:
    """T063: Zero-dependency HTTP client for local Ollama / GGUF quantized models."""

    def __init__(self, model: str = "qwen2.5:1.5b", base_url: str = "http://127.0.0.1:11434") -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")

    def available(self, timeout: float = 1.5) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=timeout) as resp:
                return resp.status == 200
        except Exception:
            return False

    def generate(self, system: str, user: str, timeout: float = 30.0) -> str:
        payload = json.dumps({"model": self.model, "prompt": f"{system}\n\n{user}", "stream": False}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        return (data.get("response") or "").strip()


class HybridAPIBrain:
    """T064: Ultra-lightweight (< 5 MB RAM) OpenAI-compatible REST client using env API key."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_url: str = "https://api.openai.com/v1/chat/completions",
        api_key_env: str = "OPENAI_API_KEY",
    ) -> None:
        self.model = model
        self.api_url = api_url
        self.api_key_env = api_key_env

    def available(self) -> bool:
        return bool(os.environ.get(self.api_key_env, "").strip())

    def generate(self, system: str, user: str, timeout: float = 20.0) -> str:
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise RuntimeError(f"Missing environment variable: {self.api_key_env}")
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": 0.2,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.api_url,
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        return data["choices"][0]["message"]["content"].strip()


def select_best_brain(prefer_offline: bool = False) -> tuple[str, Optional[Callable[[str, str], str]]]:
    """T065: Automatically route between Hybrid API, local Ollama GGUF, or offline deterministic."""
    api = HybridAPIBrain()
    ollama = OllamaLocalBrain()
    if not prefer_offline and api.available():
        return "hybrid_api", api.generate
    if ollama.available():
        return "ollama_local", ollama.generate
    if api.available():
        return "hybrid_api", api.generate
    return "deterministic_offline", None
