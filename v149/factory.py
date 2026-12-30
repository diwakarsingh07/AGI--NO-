"""AST-audited specialist factory: safely tests and registers new Python specialists."""
from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from v148.eval import wilson_ci
from .registry import SpecialistEntry, SpecialistRegistry


ALLOWED_IMPORTS = {
    "math",
    "re",
    "fractions",
    "decimal",
    "statistics",
    "itertools",
    "functools",
    "collections",
    "dataclasses",
    "typing",
    "sympy",
    "datetime",
    "json",
}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint"}
DEFAULT_SPECIALISTS_DIR = Path("v149_data/specialists")


@dataclass
class AuditResult:
    safe: bool
    reason: str = ""


def audit_code(source: str) -> AuditResult:
    """Verify candidate specialist code uses only safe stdlib/math imports and calls."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return AuditResult(False, f"Syntax error: {exc}")

    has_solve = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "solve":
            has_solve = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    return AuditResult(False, f"Disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_IMPORTS:
                return AuditResult(False, f"Disallowed import from: {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return AuditResult(False, f"Forbidden call: {node.func.id}()")
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"system", "popen", "remove", "unlink", "rmdir"}:
                return AuditResult(False, f"Forbidden attribute call: .{node.func.attr}()")

    if not has_solve:
        return AuditResult(False, "Specialist must define a `solve(query: str)` function.")
    return AuditResult(True, "ok")


def run_specialist_subprocess(file_path: Path, query: str, timeout_s: float = 3.0) -> tuple[bool, str, float]:
    """Execute a verified specialist file's `solve(query)` in an isolated subprocess."""
    runner = (
        "import importlib.util, json, sys\n"
        "spec = importlib.util.spec_from_file_location('spec_mod', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "out = mod.solve(sys.argv[2])\n"
        "print(json.dumps({'ok': True, 'result': '' if out is None else str(out)}))\n"
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", runner, str(file_path), query],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"Timeout after {timeout_s}s", (time.perf_counter() - t0) * 1000.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (err[-1] if err else "Execution failed"), elapsed_ms
    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        return True, payload["result"], elapsed_ms
    except Exception:
        return False, proc.stdout.strip(), elapsed_ms


def run_specialist_fast(file_path: Path, query: str) -> tuple[bool, str, float]:
    """In-process fast execution for already-audited, already-registered specialists."""
    t0 = time.perf_counter()
    try:
        spec = importlib.util.spec_from_file_location(f"v149_spec_{file_path.stem}", str(file_path))
        if spec is None or spec.loader is None:
            return False, "Could not load specialist module", 0.0
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out = mod.solve(query)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if out is None:
            return False, "", elapsed_ms
        return True, str(out), elapsed_ms
    except Exception as exc:
        return False, str(exc), (time.perf_counter() - t0) * 1000.0


def _normalize_output(text: str) -> str:
    """Normalize trailing .0 on integer-valued floats so '1500.0' matches '1500'."""
    s = text.strip()
    if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        return s[:-2]
    return s


def build_and_register(
    name: str,
    domain: str,
    patterns: list[str],
    source: str,
    tests: list[dict[str, str]],
    registry: SpecialistRegistry,
    specialists_dir: Path | str = DEFAULT_SPECIALISTS_DIR,
    description: str = "",
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Audit, test in a subprocess, and register a new domain specialist if 100% pass."""
    if not name.replace("_", "").isalnum():
        return {"registered": False, "reason": "Specialist name must be alphanumeric/underscore."}
    if not patterns:
        return {"registered": False, "reason": "At least one routing pattern is required."}
    if not tests:
        return {"registered": False, "reason": "At least one verification test case is required."}

    audit = audit_code(source)
    if not audit.safe:
        return {"registered": False, "reason": audit.reason}

    passed = 0
    times: list[float] = []
    failures: list[dict[str, str]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        candidate = Path(tmpdir) / f"{name}.py"
        candidate.write_text(source, encoding="utf-8")
        for case in tests:
            q = case["input"]
            expected = str(case["expected"]).strip()
            ok, got, ms = run_specialist_subprocess(candidate, q, timeout_s=timeout_s)
            times.append(ms)
            if ok and _normalize_output(got) == _normalize_output(expected):
                passed += 1
            else:
                failures.append({"input": q, "expected": expected, "got": got})

    total = len(tests)
    if passed != total:
        return {
            "registered": False,
            "reason": f"Failed verification ({passed}/{total} passed).",
            "tests_passed": passed,
            "tests_total": total,
            "failures": failures,
        }

    dest_dir = Path(specialists_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{name}.py"
    dest.write_text(source, encoding="utf-8")

    lo, hi = wilson_ci(passed, total)
    entry = SpecialistEntry(
        name=name,
        domain=domain,
        patterns=patterns,
        file_path=str(dest),
        tests_passed=passed,
        tests_total=total,
        wilson_95=[round(lo, 4), round(hi, 4)],
        avg_ms=round(sum(times) / max(1, len(times)), 3),
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        description=description,
    )
    registry.register(entry)
    return {"registered": True, "entry": entry.to_dict()}
