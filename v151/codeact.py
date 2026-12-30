"""Pillar 2: Universal Code-Act Sandbox (write -> execute -> read error -> self-repair)."""
from __future__ import annotations

import ast
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional


ALLOWED_IMPORTS = {
    "math",
    "re",
    "fractions",
    "decimal",
    "statistics",
    "itertools",
    "functools",
    "collections",
    "datetime",
    "json",
    "random",
    "sympy",
}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint"}


@dataclass
class CodeActResult:
    ok: bool
    answer: str
    code: str
    attempts: int
    elapsed_ms: float
    error: str = ""


def audit_script(source: str) -> tuple[bool, str]:
    """AST safety check before running any generated Python script."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return False, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return False, f"Disallowed import from: {node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"Forbidden call: {node.func.id}()"
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"system", "popen", "remove", "unlink", "rmdir"}:
                return False, f"Forbidden attribute call: .{node.func.attr}()"
    return True, "ok"


def extract_script(text: str) -> Optional[str]:
    """Extract a Python script from ```python``` blocks or raw code."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = m.group(1).strip() if m else text.strip()
    if not code:
        return None
    header = []
    if re.search(r"\bre\.", code) and "import re" not in code:
        header.append("import re")
    if re.search(r"\bmath\.", code) and "import math" not in code:
        header.append("import math")
    if header:
        code = "\n".join(header) + "\n" + code
    return code


def run_script_sandboxed(source: str, timeout_s: float = 4.0) -> tuple[bool, str, str]:
    """Run an audited Python script in a fresh subprocess and return (ok, stdout, stderr)."""
    safe, reason = audit_script(source)
    if not safe:
        return False, "", reason
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "task.py"
        script.write_text(source, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "", f"TimeoutExpired after {timeout_s}s"
    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()
    if proc.returncode != 0:
        return False, stdout, stderr or f"Exited with code {proc.returncode}"
    if not stdout:
        return False, "", "Script exited 0 but printed nothing to stdout."
    return True, stdout, ""


_CODEACT_SYSTEM = (
    "You are JARVIS's Universal Code-Act Engine.\n"
    "Solve the user's problem by writing a complete standalone Python script inside ```python```.\n"
    "The script MUST print the final answer clearly to stdout using print(...).\n"
    "Use ONLY safe stdlib math/re/sympy/datetime/statistics/itertools/collections/json.\n"
    "Never import os, sys, subprocess, socket, or call eval/exec/open."
)


def solve_codeact(
    problem: str,
    generate_fn: Callable[[str, str], str],
    max_attempts: int = 3,
    timeout_s: float = 4.0,
) -> CodeActResult:
    """Iteratively write, execute, read stderr, and self-repair Python for any problem."""
    t0 = time.perf_counter()
    feedback = ""
    last_code = ""
    last_err = ""

    for attempt in range(1, max_attempts + 1):
        prompt = f"Problem:\n{problem}"
        if feedback:
            prompt += f"\n\nPrevious script failed with:\n{feedback}\nFix the script and return ```python```."
        raw = generate_fn(_CODEACT_SYSTEM, prompt)
        code = extract_script(raw)
        if not code:
            last_err = "No Python script found in output."
            feedback = last_err
            continue
        last_code = code
        ok, stdout, stderr = run_script_sandboxed(code, timeout_s=timeout_s)
        if ok:
            return CodeActResult(
                ok=True,
                answer=stdout,
                code=code,
                attempts=attempt,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        last_err = stderr
        feedback = f"Code:\n{code}\nError:\n{stderr}"

    return CodeActResult(
        ok=False,
        answer="",
        code=last_code,
        attempts=max_attempts,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        error=last_err,
    )
