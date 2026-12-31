"""Phase 2 Reality Sandbox: deterministic SymPy, GCC -Wall -Werror & Physics verifiers."""
from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import sympy as sp


def verify_sympy_identity(lhs_expr: str, rhs_expr: str) -> dict[str, Any]:
    """Prove mathematical identity lhs == rhs symbolically using SymPy."""
    try:
        lhs = sp.sympify(lhs_expr)
        rhs = sp.sympify(rhs_expr)
        diff = sp.simplify(sp.expand(lhs - rhs))
        ok = diff == 0
        return {"ok": ok, "diff": str(diff), "lhs": str(lhs), "rhs": str(rhs)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def verify_c_compile_and_run(c_code: str, expected_stdout: str = "", timeout_s: float = 5.0) -> dict[str, Any]:
    """Compile C code with `gcc -O2 -Wall -Werror`, run it, and check exit code + stdout."""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "prog.c"
        exe = Path(tmp) / "prog.exe"
        src.write_text(c_code, encoding="utf-8")
        comp = subprocess.run(
            ["gcc", "-O2", "-std=c11", "-Wall", "-Werror", str(src), "-lm", "-o", str(exe)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if comp.returncode != 0:
            return {
                "ok": False,
                "stage": "compile",
                "returncode": comp.returncode,
                "stderr": comp.stderr.strip(),
            }
        run = subprocess.run(
            [str(exe)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        out = run.stdout.strip()
        if run.returncode != 0:
            return {
                "ok": False,
                "stage": "runtime",
                "returncode": run.returncode,
                "stdout": out,
                "stderr": run.stderr.strip(),
            }
        if expected_stdout and out != expected_stdout.strip():
            return {
                "ok": False,
                "stage": "output_mismatch",
                "stdout": out,
                "expected": expected_stdout.strip(),
            }
        return {"ok": True, "stage": "verified", "stdout": out, "returncode": 0}


def verify_physics_law(law: str, values: dict[str, float], expected: float, tol: float = 1e-4) -> dict[str, Any]:
    """Verify numerical physics invariants (kinematics, energy, Ohm, momentum, gravity)."""
    try:
        if law == "kinetic_energy":
            got = 0.5 * values["m"] * values["v"] ** 2
        elif law == "potential_energy":
            got = values["m"] * values.get("g", 9.81) * values["h"]
        elif law == "ohm":
            got = values["V"] / values["R"]
        elif law == "momentum":
            got = values["m"] * values["v"]
        elif law == "free_fall":
            got = 0.5 * values.get("g", 9.81) * values["t"] ** 2
        elif law == "projectile_range":
            g = values.get("g", 9.81)
            got = (values["v"] ** 2 * math.sin(2.0 * math.radians(values["angle_deg"]))) / g
        else:
            return {"ok": False, "error": f"Unknown law: {law}"}
        ok = abs(got - expected) <= tol * max(1.0, abs(expected))
        return {"ok": ok, "got": round(got, 6), "expected": expected, "law": law}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
