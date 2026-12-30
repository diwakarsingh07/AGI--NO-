"""Track 4 (T036, T037, T039): Data sandbox, task decomposer, and Code-Act skill promotion."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from v149.factory import build_and_register
from v149.registry import SpecialistRegistry


def analyze_file_sandbox(file_path: str | Path, max_rows: int = 20) -> dict[str, Any]:
    """T036: Safe read-only CSV / JSON / text file summary for Code-Act reasoning."""
    p = Path(file_path).expanduser().resolve()
    if not p.is_file():
        return {"ok": False, "error": f"File not found: {p}"}
    if p.stat().st_size > 2_000_000:
        return {"ok": False, "error": "File exceeds 2 MB safe inspection limit."}

    suffix = p.suffix.lower()
    if suffix == ".csv":
        with p.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            reader = list(csv.reader(fh))
        headers = reader[0] if reader else []
        return {
            "ok": True,
            "kind": "csv",
            "rows": max(0, len(reader) - 1),
            "columns": headers,
            "sample": reader[1 : 1 + min(max_rows, 5)],
        }
    if suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        summary = f"dict keys={list(data.keys())[:10]}" if isinstance(data, dict) else f"list len={len(data)}" if isinstance(data, list) else type(data).__name__
        return {"ok": True, "kind": "json", "summary": summary}

    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    return {"ok": True, "kind": "text", "lines": len(lines), "preview": "\n".join(lines[:max_rows])}


def decompose_problem(problem: str) -> list[str]:
    """T037: Split a multi-clause problem into ordered verifiable sub-steps."""
    parts = [s.strip(" .") for s in re.split(r"(?i)\s*(?:,\s*then\s+|;\s*|\band\s+then\s+|\bthen\s+)\s*", problem.strip()) if s.strip()]
    return parts if len(parts) > 1 else [problem.strip()]


def promote_codeact_skill(
    name: str,
    domain: str,
    patterns: list[str],
    code_body: str,
    tests: list[dict[str, str]],
    registry: SpecialistRegistry,
) -> dict[str, Any]:
    """T039: Promote a verified Code-Act solution into a permanent fast specialist."""
    return build_and_register(
        name=name,
        domain=domain,
        patterns=patterns,
        source=code_body,
        tests=tests,
        registry=registry,
        description=f"Promoted from verified Code-Act skill ({domain}).",
    )
