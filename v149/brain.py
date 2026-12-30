"""Colab-first 1B/1.5B neural brain adapter for JARVIS V149.

Loads an ungated HuggingFace causal LM (default: Qwen/Qwen2.5-1.5B-Instruct)
lazily on GPU/Colab so JARVIS can:
  1. Draft new verified Python domain specialists from plain English (with retry).
  2. Synthesize grounded research findings from local docs / Wikipedia / arXiv.
  3. Answer general questions cleanly when no specialist or math solver matches.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional

from .factory import build_and_register
from .registry import SpecialistRegistry, DEFAULT_REGISTRY_PATH
from .research import conduct_research, DEFAULT_NOTES_PATH


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


class HFLocalBrain:
    """Lazy wrapper around a small HuggingFace Instruct model for Colab/GPU."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device_map: str = "auto") -> None:
        self.model_id = model_id
        self.device_map = device_map
        self._tok: Any = None
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self._tok = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            device_map=self.device_map if torch.cuda.is_available() else None,
        )
        self._model.eval()

    def generate(self, system: str, user: str, max_new_tokens: int = 512, temperature: float = 0.2) -> str:
        import torch

        self.load()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        if hasattr(self._tok, "apply_chat_template"):
            prompt = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = f"System: {system}\nUser: {user}\nAssistant:"
        inputs = self._tok(prompt, return_tensors="pt").to(self._model.device)
        with torch.inference_mode():
            out = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                pad_token_id=self._tok.eos_token_id,
            )
        gen = out[0][inputs["input_ids"].shape[1]:]
        return self._tok.decode(gen, skip_special_tokens=True).strip()


def extract_json_payload(text: str) -> Optional[dict[str, Any]]:
    """Extract a JSON object from model output (handles ```json fences cleanly)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    raw = fenced.group(1) if fenced else text.strip()
    if not raw.startswith("{"):
        brace = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not brace:
            return None
        raw = brace.group(0)
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


_EVOLVE_SYSTEM = (
    "You are JARVIS's Specialist Factory. Return ONLY a single valid JSON object with keys:\n"
    '  "name": snake_case alphanumeric identifier,\n'
    '  "domain": short domain label,\n'
    '  "patterns": list of 1-3 regex strings matching user queries,\n'
    '  "description": one-sentence description,\n'
    '  "source": Python code defining solve(query: str) -> str | None using ONLY stdlib math/re/decimal/fractions/sympy,\n'
    '  "tests": list of at least 2 objects {"input": "...", "expected": "..."}.\n'
    "Never import os, sys, subprocess, socket, pathlib, or call eval/exec/open."
)


def evolve_specialist(
    task: str,
    generate_fn: Callable[[str, str], str],
    registry: Optional[SpecialistRegistry] = None,
    registry_path: str = str(DEFAULT_REGISTRY_PATH),
    max_attempts: int = 2,
) -> dict[str, Any]:
    """Ask the 1B brain to write a Python specialist, audit & test it, retry on failure."""
    reg = registry if registry is not None else SpecialistRegistry(registry_path)
    feedback = ""
    last_error: dict[str, Any] = {}

    for attempt in range(1, max_attempts + 1):
        prompt = f"Build a reusable deterministic specialist for:\n{task}"
        if feedback:
            prompt += f"\n\nPrevious attempt failed with:\n{feedback}\nFix it and return valid JSON only."
        raw = generate_fn(_EVOLVE_SYSTEM, prompt)
        payload = extract_json_payload(raw)
        if not payload:
            feedback = "Output was not a valid JSON object matching the required schema."
            last_error = {"registered": False, "attempt": attempt, "reason": feedback}
            continue
        required = ("name", "domain", "patterns", "source", "tests")
        missing = [k for k in required if k not in payload]
        if missing:
            feedback = f"Missing required keys: {missing}"
            last_error = {"registered": False, "attempt": attempt, "reason": feedback}
            continue

        result = build_and_register(
            name=str(payload["name"]),
            domain=str(payload["domain"]),
            patterns=list(payload["patterns"]),
            source=str(payload["source"]),
            tests=list(payload["tests"]),
            registry=reg,
            description=str(payload.get("description", task)),
        )
        result["attempt"] = attempt
        if result.get("registered"):
            return result
        feedback = json.dumps({k: v for k, v in result.items() if k in ("reason", "failures")})
        last_error = result

    return last_error


_RESEARCH_SYSTEM = (
    "You are JARVIS's grounded research synthesizer. Summarize the provided sources "
    "clearly in 3-5 concise bullets. Cite only the supplied sources; do not invent facts."
)


def research_and_synthesize(
    topic: str,
    generate_fn: Optional[Callable[[str, str], str]] = None,
    offline: bool = False,
    max_sources: int = 3,
    notes_path: str = str(DEFAULT_NOTES_PATH),
) -> dict[str, Any]:
    """Gather grounded sources, persist them, and optionally synthesize with the 1B brain."""
    brief = conduct_research(topic, offline=offline, max_sources=max_sources, notes_path=notes_path)
    out = brief.to_dict()
    if generate_fn is not None and brief.findings:
        context = "\n\n".join(
            f"[{i+1}] ({f['grounding']}) {f['title']} — {f['source']}\n{f['summary']}"
            for i, f in enumerate(brief.findings)
        )
        out["synthesis"] = generate_fn(_RESEARCH_SYSTEM, f"Topic: {topic}\n\nSources:\n{context}")
    else:
        out["synthesis"] = None
    return out
