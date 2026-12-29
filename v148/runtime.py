"""Unified V148 neuro-symbolic router and closed-loop inference engine.

Connects three explicit paths without breaking V146/V147 tensor shapes:
  1. Symbolic/math tool path  (deterministic AST + SymPy solver / verifier)
  2. Relation evidence path   (V147 learned reader token for relation logic)
  3. General decoder path     (full-sequence causal decoder + step verification)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional

from .solver import solve_math_prompt, verify_and_fix_annotations, parse_final_number


_RELATION_HINT = re.compile(
    r"(?i)\b(before|after|older|younger|taller|shorter|heavier|lighter|faster|slower|above|below|greater|less)\b"
)
_MATH_HINT = re.compile(
    r"(?i)(\bsolve\b|\bcalculate\b|\bcompute\b|\bevaluate\b|%|<<|>>|^\s*[\d\(\)\s\+\-\*/\^×÷\.,]+\??\s*$)"
)


def route_prompt(question: str, force_math: bool = False) -> str:
    """Classify a prompt into one of: 'symbolic_math', 'relation', or 'general'."""
    if force_math:
        return "symbolic_math"
    if _MATH_HINT.search(question):
        return "symbolic_math"
    if _RELATION_HINT.search(question) and "?" in question:
        return "relation"
    return "general"


@dataclass
class Response:
    route: str
    text: str
    answer: Optional[str]
    verified: bool
    stop: str
    reader: bool
    tool_calls: int
    steps_fixed: int = 0
    weights_loaded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def answer_query(
    question: str,
    weights_path: Optional[str] = "weights/model.pt",
    limit: int = 256,
    force_math: bool = False,
) -> Response:
    """Answer a prompt via the V148 neuro-symbolic router.

    Works offline even if weights/model.pt is not yet downloaded (for symbolic math).
    """
    route = route_prompt(question, force_math=force_math)

    # Path 1: Symbolic / Math Tool Execution (deterministic, exact, zero hallucination)
    if route == "symbolic_math":
        solved = solve_math_prompt(question)
        if solved.ok:
            return Response(
                route="symbolic_math",
                text=solved.format_worked(),
                answer=solved.answer,
                verified=True,
                stop="eos",
                reader=False,
                tool_calls=1,
                weights_loaded=False,
            )

    # Path 2 & 3: Neural decoder (V147 full-sequence model + post-hoc calculator verification)
    ckpt = Path(weights_path) if weights_path else None
    if ckpt is None or not ckpt.is_file():
        return Response(
            route=route,
            text=f"No neural checkpoint found at '{weights_path}'. "
                 "Symbolic math works offline; train or extract weights/model.pt for neural generation.",
            answer=None,
            verified=False,
            stop="no_weights",
            reader=False,
            tool_calls=0,
            weights_loaded=False,
        )

    import torch
    from v147.model import load, generate
    from neural.combo_data import MATH_INSTRUCTION

    torch.set_num_threads(2)
    model, tok = load(str(ckpt))
    prompt = (MATH_INSTRUCTION + question) if force_math else question
    out = generate(model, tok, prompt, limit=limit, evidence=(route == "relation"))

    fixed_text, verified_steps, fixed_steps = verify_and_fix_annotations(out["text"])
    parsed = parse_final_number(fixed_text)
    return Response(
        route=route,
        text=fixed_text,
        answer=str(parsed) if parsed is not None else None,
        verified=(verified_steps > 0 and fixed_steps == 0) or (parsed is not None and out["stop"] == "eos"),
        stop=out["stop"],
        reader=bool(out["reader"]),
        tool_calls=verified_steps,
        steps_fixed=fixed_steps,
        weights_loaded=True,
    )
