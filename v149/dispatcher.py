"""Fast reflex dispatcher combining V149 specialists, V148 math/neural, and open-domain research."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from v148.runtime import answer_query
from .registry import SpecialistRegistry, DEFAULT_REGISTRY_PATH
from .factory import run_specialist_fast
from .research import conduct_research, DEFAULT_NOTES_PATH
from .consolidate import log_verified_trace, DEFAULT_TRACES_PATH


def dispatch(
    prompt: str,
    weights_path: Optional[str] = "weights/model.pt",
    limit: int = 256,
    force_math: bool = False,
    auto_research: bool = False,
    offline: bool = False,
    log_traces: bool = True,
    registry_path: Path | str = DEFAULT_REGISTRY_PATH,
    notes_path: Path | str = DEFAULT_NOTES_PATH,
    traces_path: Path | str = DEFAULT_TRACES_PATH,
    local_root: Path | str = ".",
) -> dict[str, Any]:
    """Route a prompt to the fastest verified handler available."""
    t0 = time.perf_counter()

    # 1. Registered verified specialist (sub-ms reflex path)
    if not force_math:
        reg = SpecialistRegistry(registry_path)
        entry = reg.find_match(prompt)
        if entry is not None and Path(entry.file_path).is_file():
            ok, out, spec_ms = run_specialist_fast(Path(entry.file_path), prompt)
            if ok:
                reg.record_hit(entry.name, spec_ms)
                if log_traces:
                    log_verified_trace(prompt, out, f"specialist:{entry.name}", traces_path=traces_path)
                return {
                    "route": f"specialist:{entry.name}",
                    "domain": entry.domain,
                    "text": out,
                    "answer": out,
                    "verified": True,
                    "stop": "eos",
                    "tool_calls": 1,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

    # 2. V148 symbolic math / relation / neural decoder
    res = answer_query(prompt, weights_path=weights_path, limit=limit, force_math=force_math)
    if res.verified and res.answer is not None and log_traces:
        log_verified_trace(prompt, res.text, res.route, traces_path=traces_path)

    if res.stop != "no_weights" or not auto_research:
        data = res.to_dict()
        data["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return data

    # 3. Open-domain research fallback for unseen/unspecific topics
    brief = conduct_research(
        prompt,
        offline=offline,
        local_root=local_root,
        notes_path=notes_path,
    )
    return {
        "route": "research",
        "text": f"Researched '{brief.topic}' ({len(brief.findings)} grounded finding(s)).",
        "answer": None,
        "verified": len(brief.findings) > 0,
        "stop": "researched",
        "tool_calls": len(brief.findings),
        "findings": brief.findings,
        "subqueries": brief.subqueries,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
