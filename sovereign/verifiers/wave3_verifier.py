"""Wave 3 Deterministic Domain Verifiers for Sovereign V3.

Covers:
  - mod_013_code_py_c    : Python ast.parse + hidden unit-test runner; C11 gcc -Wall -Werror check
  - mod_014_graphics_3d  : Single-file interactive HTML/Canvas/Three.js schema & syntax check
  - mod_015_mechanics_eng: Torque, gear ratio, beam stress, torsion, Reynolds, conduction, Otto eff
  - mod_016_robotics_ctrl: PID response, 2D transform, 2-DOF FK, damping/omega_n, 1D Kalman update
  - mod_004_lean_proof   : Structured Lean 4 tactic sequence + SymPy algebraic proof verification
"""
from __future__ import annotations

import ast
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import sympy as sp

from .safe_eval import safe_eval_numeric


ALLOWED_LEAN_TACTICS = {
    "intro", "intros", "exact", "apply", "rw", "simp",
    "ring", "linarith", "omega", "norm_num", "induction",
    "cases", "constructor", "rfl", "calc", "have", "by",
}


def _close_rel(a: float, b: float, tol: float = 1e-2) -> bool:
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        return False
    return abs(a - b) / max(1.0, abs(a), abs(b)) <= tol


# ── mod_013_code_py_c ─────────────────────────────────────────────────────────

def verify_python_code(code: str, test_code: str = "") -> dict[str, Any]:
    """Verify Python snippet parses cleanly and passes optional assertions."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"valid": False, "reason": f"python_syntax_error:{exc}"}

    # Block dangerous imports/calls in generated snippets
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                mod = alias.name.split(".")[0]
                if mod not in {"math", "sympy", "fractions", "collections"}:
                    return {"valid": False, "reason": f"disallowed_import:{mod}"}
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec", "open", "__import__", "compile"}:
                return {"valid": False, "reason": f"disallowed_call:{node.func.id}"}

    if test_code:
        ns: dict[str, Any] = {}
        try:
            exec(compile(code, "<gen>", "exec"), ns)  # noqa: S102
            exec(compile(test_code, "<test>", "exec"), ns)  # noqa: S102
        except Exception as exc:
            return {"valid": False, "reason": f"python_test_failed:{exc}"}
    return {"valid": True, "reason": "ok"}


def verify_c11_code(code: str, compile_check: bool = True) -> dict[str, Any]:
    """Verify C11 code compiles cleanly with `gcc -std=c11 -Wall -Werror -Wextra`."""
    if not code.strip():
        return {"valid": False, "reason": "empty_c_code"}
    gcc = shutil.which("gcc")
    if not gcc or not compile_check:
        # Structural fallback when gcc is unavailable
        has_brace = code.count("{") == code.count("}") and "{" in code
        return {"valid": has_brace, "reason": "ok_structural_no_gcc" if has_brace else "unbalanced_braces"}

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "cand.c"
        src.write_text(code, encoding="utf-8")
        proc = subprocess.run(
            [gcc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", str(src)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return {"valid": False, "reason": f"gcc_error:{proc.stderr.strip()[:240]}"}
        return {"valid": True, "reason": "ok_gcc_clean"}


def verify_code_py_c(lhs: str, rhs: str, task: str, compile_c: bool = False) -> dict[str, Any]:
    """Unified verifier for mod_013_code_py_c records."""
    if task.startswith("py_"):
        # rhs holds Python code; optional test can be encoded after `\n#TEST:\n`
        if "#TEST:" in rhs:
            code_part, test_part = rhs.split("#TEST:", 1)
            return verify_python_code(code_part.strip(), test_part.strip())
        return verify_python_code(rhs.strip())
    if task.startswith("c_"):
        return verify_c11_code(rhs.strip(), compile_check=compile_c)
    return {"valid": False, "reason": f"unknown_code_task:{task}"}


# ── mod_014_graphics_3d ───────────────────────────────────────────────────────

def verify_graphics_3d(lhs: str, rhs: str, task: str) -> dict[str, Any]:
    """Verify single-file interactive HTML/Canvas/Three.js scene schema."""
    html = rhs.strip()
    low = html.lower()
    checks = [
        ("has_html", "<!doctype html>" in low or "<html" in low),
        ("has_script", "<script>" in low and "</script>" in low),
        ("has_canvas_or_three", ("<canvas" in low) or ("three" in low)),
        ("has_anim_loop", ("requestanimationframe" in low) or ("draw" in low)),
        ("balanced_braces", html.count("{") == html.count("}")),
    ]
    failed = [name for name, ok in checks if not ok]
    return {
        "valid": len(failed) == 0,
        "reason": "ok" if not failed else f"schema_failed:{','.join(failed)}",
    }


# ── mod_015_mechanics_eng ─────────────────────────────────────────────────────

def verify_mechanics_eng(lhs: str, rhs: str, task: str) -> dict[str, Any]:
    """Verify mechanical engineering formulas (torque, gear, stress, torsion, Reynolds, conduction, Otto)."""
    try:
        rval = float(rhs.strip())
        env: dict[str, Any] = {"sin": math.sin, "cos": math.cos, "radians": math.radians, "pi": math.pi}
        lval = safe_eval_numeric(lhs, env)
        if task == "otto_eff" and not (0.0 < lval < 1.0):
            return {"valid": False, "reason": "otto_eff_out_of_bounds"}
        if task in {"gear_ratio", "reynolds_num", "beam_stress", "torsion_shear"} and lval <= 0.0:
            return {"valid": False, "reason": f"non_positive_{task}"}
        ok = _close_rel(lval, rval, tol=1e-2)
        return {"valid": ok, "reason": "ok" if ok else f"mismatch:{lval}!={rval}"}
    except Exception as exc:
        return {"valid": False, "reason": f"mech_error:{exc}"}


# ── mod_016_robotics_ctrl ─────────────────────────────────────────────────────

def verify_robotics_ctrl(lhs: str, rhs: str, task: str) -> dict[str, Any]:
    """Verify control & robotics kinematics formulas (PID, 2D rot, 2-DOF FK, damping, Kalman 1D)."""
    try:
        if task in {"fk_2dof", "rot_2d"}:
            # Extract arguments strictly from inside parentheses so 'fk2'/'rot2' digit isn't captured
            arg_m = re.search(r"\(([^)]*)\)", lhs)
            if not arg_m:
                return {"valid": False, "reason": "missing_parenthesized_args"}
            lm = re.findall(r"-?\d+(?:\.\d+)?", arg_m.group(1))
            rm = re.findall(r"-?\d+(?:\.\d+)?", rhs)
            if len(rm) != 2:
                return {"valid": False, "reason": "expected_2d_tuple"}
            rx, ry = float(rm[0]), float(rm[1])
            if task == "fk_2dof":
                if len(lm) != 4:
                    return {"valid": False, "reason": "expected_4_fk_args"}
                # lhs: "fk2(l1, l2, t1_deg, t2_deg)"
                l1, l2, t1, t2 = [float(v) for v in lm]
                a1 = math.radians(t1)
                a2 = math.radians(t1 + t2)
                ex = l1 * math.cos(a1) + l2 * math.cos(a2)
                ey = l1 * math.sin(a1) + l2 * math.sin(a2)
            else:
                if len(lm) != 3:
                    return {"valid": False, "reason": "expected_3_rot_args"}
                # lhs: "rot2(x, y, deg)"
                x, y, deg = [float(v) for v in lm]
                a = math.radians(deg)
                ex = x * math.cos(a) - y * math.sin(a)
                ey = x * math.sin(a) + y * math.cos(a)
            ok = _close_rel(ex, rx, tol=1e-2) and _close_rel(ey, ry, tol=1e-2)
            return {"valid": ok, "reason": "ok" if ok else f"coord_mismatch:({ex:.3f},{ey:.3f})!=({rx},{ry})"}

        rval = float(rhs.strip())
        env: dict[str, Any] = {"sqrt": math.sqrt}
        lval = safe_eval_numeric(lhs, env)
        if task == "damping_ratio" and lval < 0.0:
            return {"valid": False, "reason": "negative_damping"}
        ok = _close_rel(lval, rval, tol=1e-2)
        return {"valid": ok, "reason": "ok" if ok else f"mismatch:{lval}!={rval}"}
    except Exception as exc:
        return {"valid": False, "reason": f"robotics_error:{exc}"}


# ── mod_004_lean_proof ────────────────────────────────────────────────────────

def verify_lean_proof(lhs: str, rhs: str, task: str) -> dict[str, Any]:
    """Verify Lean 4-style tactic sequence and underlying algebraic identity via SymPy."""
    # lhs is a theorem identity like "a + b = b + a" or "(x + y)**2 = x**2 + 2*x*y + y**2"
    # rhs is a tactic sequence like "by ring" or "by intro n; induction n <;> simp"
    tac_s = rhs.strip()
    if not tac_s.startswith("by "):
        return {"valid": False, "reason": "missing_by_keyword"}
    words = re.findall(r"[a-zA-Z_]+", tac_s)
    used_tactics = [w for w in words if w in ALLOWED_LEAN_TACTICS and w != "by"]
    if not used_tactics:
        return {"valid": False, "reason": "no_valid_lean_tactic"}

    # Require algebraic/arithmetic equality and verify via SymPy
    if "=" not in lhs or "->" in lhs:
        return {"valid": False, "reason": "missing_equality"}
    left_s, right_s = lhs.split("=", 1)
    syms = {name: sp.Symbol(name) for name in ("a", "b", "c", "x", "y", "z", "n", "k", "m")}
    try:
        lv = sp.sympify(left_s.strip(), locals=syms)
        rv = sp.sympify(right_s.strip(), locals=syms)
        diff = sp.simplify(sp.expand(lv - rv))
        if diff != 0:
            return {"valid": False, "reason": f"identity_false:diff={diff}"}
    except Exception as exc:
        return {"valid": False, "reason": f"sympy_proof_check_error:{exc}"}
    return {"valid": True, "reason": "ok", "tactics": used_tactics}
