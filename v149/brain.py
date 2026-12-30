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

from .factory import build_and_register, DEFAULT_SPECIALISTS_DIR
from .registry import SpecialistRegistry, DEFAULT_REGISTRY_PATH
from .research import conduct_research, DEFAULT_NOTES_PATH


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


class HFLocalBrain:
    """Lazy wrapper around a small HuggingFace Instruct model for Colab/GPU."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device_map: str = "auto",
        adapter_dir: str = "v149_data/lora_adapter",
    ) -> None:
        self.model_id = model_id
        self.device_map = device_map
        self.adapter_dir = adapter_dir
        self._tok: Any = None
        self._model: Any = None
        self.adapter_loaded: bool = False

    def load(self) -> None:
        if self._model is not None:
            return
        from pathlib import Path
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self._tok = AutoTokenizer.from_pretrained(self.model_id)
        base = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            device_map=self.device_map if torch.cuda.is_available() else None,
        )
        adapter_cfg = Path(self.adapter_dir) / "adapter_config.json"
        if adapter_cfg.is_file():
            try:
                from peft import PeftModel

                base = PeftModel.from_pretrained(base, self.adapter_dir)
                self.adapter_loaded = True
            except Exception:
                self.adapter_loaded = False
        self._model = base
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


def extract_python_code(text: str) -> Optional[str]:
    """Extract Python source defining `solve` from fenced blocks or raw text."""
    fenced = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = fenced.group(1).strip() if fenced else text.strip()
    if "def solve" not in code:
        return None
    # Guard against common 1.5B omission of `import re` / `import math`
    header: list[str] = []
    if re.search(r"\bre\.", code) and not re.search(r"(?m)^\s*(import\s+re\b|from\s+re\s+import)", code):
        header.append("import re")
    if re.search(r"\bmath\.", code) and not re.search(r"(?m)^\s*(import\s+math\b|from\s+math\s+import)", code):
        header.append("import math")
    if header:
        code = "\n".join(header) + "\n" + code
    return code


def extract_specialist_spec(text: str) -> Optional[dict[str, Any]]:
    """Parse a specialist spec from either tagged blocks (1.5B-friendly) or JSON."""
    data = extract_json_payload(text)
    if data and all(k in data for k in ("name", "domain", "patterns", "source", "tests")):
        return data

    code_match = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if not code_match:
        return None
    source = code_match.group(1).strip()

    def _field(label: str) -> str:
        m = re.search(rf"(?im)^(?:\*\*|__)?{label}(?:\*\*|__)?\s*:\s*(.+)$", text)
        return m.group(1).strip().strip("`'\"*") if m else ""

    name = _field("NAME")
    domain = _field("DOMAIN") or "general"
    description = _field("DESCRIPTION")

    patterns: list[str] = []
    pat_block = re.search(
        r"(?is)^(?:\*\*|__)?PATTERNS?(?:\*\*|__)?\s*:\s*(.+?)(?=^(?:\*\*|__)?(?:DESCRIPTION|TESTS?|```)|\Z)",
        text,
        flags=re.MULTILINE,
    )
    if pat_block:
        for line in pat_block.group(1).splitlines():
            line = line.strip().lstrip("-*•").strip().strip("`'\"")
            if line:
                patterns.append(line)

    tests: list[dict[str, str]] = []
    test_block = re.search(
        r"(?is)^(?:\*\*|__)?TESTS?(?:\*\*|__)?\s*:\s*(.+?)(?=^(?:\*\*|__)?[A-Z_]+:|```|\Z)",
        text,
        flags=re.MULTILINE,
    )
    if test_block:
        for line in test_block.group(1).splitlines():
            line = line.strip().lstrip("-*•").strip()
            sep = "=>" if "=>" in line else ("->" if "->" in line else None)
            if sep:
                inp, exp = line.split(sep, 1)
                inp = inp.strip().strip("`'\"")
                exp = exp.strip().strip("`'\"")
                if inp:
                    tests.append({"input": inp, "expected": exp})

    if not name or not patterns or not tests or "def solve" not in source:
        return None
    return {
        "name": name,
        "domain": domain,
        "patterns": patterns,
        "description": description,
        "source": source,
        "tests": tests,
    }


_EVOLVE_SYSTEM = (
    "You are JARVIS's Specialist Factory. Write a tiny, exact Python specialist.\n"
    "Use ONLY this exact plain-text template (no extra prose):\n\n"
    "NAME: double_number\n"
    "DOMAIN: arithmetic\n"
    "DESCRIPTION: Doubles a given number.\n"
    "PATTERNS:\n"
    "- double\\s+\\d+\n"
    "TESTS:\n"
    "- double 5 => 10\n"
    "- double 12 => 24\n"
    "```python\n"
    "import re\n\n"
    "def solve(query: str):\n"
    "    m = re.search(r'double\\s+(\\d+)', query, re.I)\n"
    "    return str(int(m.group(1)) * 2) if m else None\n"
    "```\n\n"
    "Rules:\n"
    "1. Use ONLY stdlib math/re/decimal/fractions/sympy (NEVER import os/sys/subprocess/socket or call eval/exec/open).\n"
    "2. `solve(query: str)` MUST return a string matching the exact expected output in TESTS.\n"
    "3. Keep regexes flexible enough to match variations like 'convert 100 C to F' or 'circle area r=5'."
)


_CODE_ONLY_SYSTEM = (
    "Write ONLY a single ```python``` block defining `def solve(query: str):`.\n"
    "No explanations, no extra text.\n\n"
    "Example:\n"
    "```python\n"
    "import re\n\n"
    "def solve(query: str):\n"
    "    m = re.search(r'double\\s+(\\d+(?:\\.\\d+)?)', query, re.I)\n"
    "    if not m:\n"
    "        return None\n"
    "    val = float(m.group(1)) * 2\n"
    "    return str(int(val)) if val.is_integer() else str(val)\n"
    "```\n\n"
    "Rules:\n"
    "1. Always `import re` and `import math` if used.\n"
    "2. Use ONLY stdlib math/re/decimal/fractions/sympy (NEVER import os/sys/subprocess/socket or call eval/exec/open).\n"
    "3. Return ONLY the clean numeric/string answer (e.g. '212', not '212 F'), or None if no match."
)


def _derive_meta(task: str) -> tuple[str, list[str]]:
    words = [w for w in re.findall(r"[a-zA-Z]+", task.lower()) if len(w) > 1 and w not in {"convert", "compute", "calculate", "for", "the", "and", "to", "queries", "like"}]
    slug = "_".join(words[:4]) or "custom_tool"
    pat = r"\b" + r"\b.*\b".join(re.escape(w) for w in words[:2]) + r"\b" if len(words) >= 2 else re.escape(words[0] if words else task[:12])
    return slug[:32], [pat]


def evolve_specialist(
    task: str,
    generate_fn: Callable[[str, str], str],
    registry: Optional[SpecialistRegistry] = None,
    registry_path: str = str(DEFAULT_REGISTRY_PATH),
    specialists_dir: Any = DEFAULT_SPECIALISTS_DIR,
    name: Optional[str] = None,
    domain: str = "general",
    patterns: Optional[list[str]] = None,
    tests: Optional[list[dict[str, str]]] = None,
    max_attempts: int = 3,
) -> dict[str, Any]:
    """Ask the 1B brain to write a Python specialist, audit & test it, retry on failure."""
    reg = registry if registry is not None else SpecialistRegistry(registry_path)
    feedback = ""
    last_error: dict[str, Any] = {}
    code_only = tests is not None and patterns is not None

    for attempt in range(1, max_attempts + 1):
        if code_only:
            examples_text = "\n".join(f"- {t['input']} => {t['expected']}" for t in tests)
            prompt = (
                f"Task: {task}\n"
                f"Examples (input => exact return string):\n{examples_text}\n"
                "Note: handle both integers and decimals (e.g. `\\d+(?:\\.\\d+)?`).\n"
                "Write ONLY the ```python``` block defining `solve(query: str)`."
            )
            sys_prompt = _CODE_ONLY_SYSTEM
        else:
            prompt = f"Build a reusable deterministic specialist for:\n{task}"
            sys_prompt = _EVOLVE_SYSTEM

        if feedback:
            prompt += f"\n\nPrevious attempt failed:\n{feedback}\nFix `solve(query: str)` and return ONLY the ```python``` block."

        raw = generate_fn(sys_prompt, prompt)

        if code_only:
            src = extract_python_code(raw)
            if not src:
                feedback = "Did not find a ```python``` block defining `def solve(query: str):`."
                last_error = {"registered": False, "attempt": attempt, "reason": feedback, "raw_preview": raw[:300]}
                continue
            auto_name, auto_pats = _derive_meta(task)
            payload = {
                "name": name or auto_name,
                "domain": domain,
                "patterns": patterns or auto_pats,
                "description": task,
                "source": src,
                "tests": tests,
            }
        else:
            payload = extract_specialist_spec(raw)
            if not payload:
                src = extract_python_code(raw)
                if src:
                    auto_name, auto_pats = _derive_meta(task)
                    payload = {
                        "name": name or auto_name,
                        "domain": domain,
                        "patterns": patterns or auto_pats,
                        "description": task,
                        "source": src,
                        "tests": [{"input": task, "expected": ""}],
                    }
                else:
                    feedback = "Reply did not include NAME, PATTERNS, TESTS, and a ```python``` block with def solve(query)."
                    last_error = {"registered": False, "attempt": attempt, "reason": feedback, "raw_preview": raw[:300]}
                    continue

        result = build_and_register(
            name=str(payload["name"]),
            domain=str(payload["domain"]),
            patterns=list(payload["patterns"]),
            source=str(payload["source"]),
            tests=list(payload["tests"]),
            registry=reg,
            specialists_dir=specialists_dir,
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
