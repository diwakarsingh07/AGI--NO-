"""Wave 1 Deterministic Domain Verifiers for Sovereign V3.

Covers:
  - mod_002_math_adv     : SymPy Matrix (det3, eig2, inv2), ODE1, partial diff, Bayes, binomial, Taylor
  - mod_003_logic_sat    : SymPy.logic (CNF/DNF, De Morgan, simplify, tautology, SAT)
  - mod_006_physics_modern: Lorentz force, Snell optics, Carnot eff, de Broglie, photon E, Bohr, gamma
  - mod_007_space_astro  : Kepler 3rd law, Tsiolkovsky dV, Hohmann dV, vis-viva, Schwarzschild, Stefan-Boltzmann, Doppler z
"""
from __future__ import annotations

import math
from typing import Any

import sympy as sp
from sympy.logic.boolalg import And, Equivalent, Implies, Not, Or, to_cnf, to_dnf, simplify_logic
from sympy.logic.inference import satisfiable

from .safe_eval import safe_eval_numeric

# Exact CODATA / IAU constants
C_LIGHT = 2.99792458e8
G_CONST = 6.67430e-11
H_PLANCK = 6.62607015e-34
E_CHARGE = 1.602176634e-19
SIGMA_SB = 5.670374419e-8
G0_STD = 9.80665

_X = sp.Symbol("x")
_Y = sp.Symbol("y")
_T = sp.Symbol("t")
_F = sp.Function("f")
_A = sp.Symbol("A")
_B = sp.Symbol("B")
_C = sp.Symbol("C")

_MATH_ADV_LOCALS: dict[str, Any] = {
    "x": _X, "y": _Y, "t": _T, "f": _F,
    "Matrix": sp.Matrix, "Eq": sp.Eq, "Function": sp.Function,
    "diff": sp.diff, "dsolve": sp.dsolve, "series": sp.series,
    "sin": sp.sin, "cos": sp.cos, "exp": sp.exp, "log": sp.log,
    "Rational": sp.Rational, "binomial": sp.binomial, "sqrt": sp.sqrt,
    "pi": sp.pi, "E": sp.E, "det": sp.det, "simplify": sp.simplify,
}

_LOGIC_LOCALS: dict[str, Any] = {
    "A": _A, "B": _B, "C": _C,
    "And": And, "Or": Or, "Not": Not,
    "Implies": Implies, "Equivalent": Equivalent,
    "to_cnf": to_cnf, "to_dnf": to_dnf,
    "simplify_logic": simplify_logic,
    "satisfiable": satisfiable,
    "True": True, "False": False,
}


def _close_rel(a: float, b: float, tol: float = 1e-3) -> bool:
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        return False
    denom = max(1.0, abs(a), abs(b))
    return abs(a - b) / denom <= tol


def _parse_float(s: str) -> float | None:
    try:
        return float(str(s).strip())
    except ValueError:
        return None


# ── mod_002_math_adv ──────────────────────────────────────────────────────────

def verify_math_adv(lhs: str, rhs: str, task: str) -> dict[str, Any]:
    """Verify advanced math symbolic step (lhs -> rhs) via SymPy."""
    try:
        if task in {"det3", "bayes", "binom_prob"}:
            lv = sp.simplify(sp.sympify(lhs, locals=_MATH_ADV_LOCALS))
            rv = sp.simplify(sp.sympify(rhs, locals=_MATH_ADV_LOCALS))
            diff = sp.simplify(lv - rv)
            ok = diff == 0
            if not ok:
                lf, rf = float(lv.evalf()), float(rv.evalf())
                ok = _close_rel(lf, rf, tol=1e-4)
            return {"valid": bool(ok), "reason": "ok" if ok else f"mismatch:{lv}!={rv}"}

        if task == "eig2":
            lv = sp.sympify(lhs, locals=_MATH_ADV_LOCALS)
            rv = sp.sympify(rhs, locals=_MATH_ADV_LOCALS)
            # Both should be sorted list of eigenvalues or dicts
            l_vals = sorted([sp.simplify(v) for v in (lv.keys() if isinstance(lv, dict) else lv)], key=str)
            r_vals = sorted([sp.simplify(v) for v in (rv.keys() if isinstance(rv, dict) else rv)], key=str)
            if len(l_vals) != len(r_vals):
                return {"valid": False, "reason": "eigenvalue_count_mismatch"}
            # Compare numerically after sorting real/imag pairs if symbolic compare differs
            l_num = sorted([(float(complex(v.evalf()).real), float(complex(v.evalf()).imag)) for v in l_vals])
            r_num = sorted([(float(complex(v.evalf()).real), float(complex(v.evalf()).imag)) for v in r_vals])
            ok = all(_close_rel(a[0], b[0], 1e-4) and _close_rel(a[1], b[1], 1e-4) for a, b in zip(l_num, r_num))
            return {"valid": ok, "reason": "ok" if ok else "eigenvalues_mismatch"}

        if task == "inv2":
            lv = sp.sympify(lhs, locals=_MATH_ADV_LOCALS)
            rv = sp.sympify(rhs, locals=_MATH_ADV_LOCALS)
            if not isinstance(lv, sp.MatrixBase) or not isinstance(rv, sp.MatrixBase):
                return {"valid": False, "reason": "not_matrix"}
            if lv.shape != rv.shape:
                return {"valid": False, "reason": "shape_mismatch"}
            ok = all(sp.simplify(lv[i, j] - rv[i, j]) == 0 for i in range(lv.rows) for j in range(lv.cols))
            return {"valid": ok, "reason": "ok" if ok else "matrix_inv_mismatch"}

        if task in {"partial_diff", "taylor"}:
            lv = sp.sympify(lhs, locals=_MATH_ADV_LOCALS)
            rv = sp.sympify(rhs, locals=_MATH_ADV_LOCALS)
            if hasattr(lv, "removeO"):
                lv = lv.removeO()
            if hasattr(rv, "removeO"):
                rv = rv.removeO()
            ok = sp.simplify(sp.expand(lv - rv)) == 0
            return {"valid": bool(ok), "reason": "ok" if ok else f"sym_mismatch:{lv}!={rv}"}

        if task == "ode1":
            # lhs is e.g. "dsolve(Eq(diff(f(x), x) + 3*f(x), 0), f(x))"
            # rhs is e.g. "Eq(f(x), C1*exp(-3*x))"
            lv = sp.sympify(lhs, locals=_MATH_ADV_LOCALS)
            rv = sp.sympify(rhs, locals={**_MATH_ADV_LOCALS, "C1": sp.Symbol("C1")})
            if not isinstance(rv, sp.Equality):
                return {"valid": False, "reason": "ode_rhs_not_equality"}
            if not isinstance(lv, sp.Equality):
                return {"valid": False, "reason": "ode_lhs_not_equality"}
            # Check both LHS function and RHS expression match
            if sp.simplify(lv.lhs - rv.lhs) != 0:
                return {"valid": False, "reason": f"ode_lhs_mismatch:{lv.lhs}!={rv.lhs}"}
            diff = sp.simplify(lv.rhs - rv.rhs)
            ok = diff == 0
            return {"valid": bool(ok), "reason": "ok" if ok else f"ode_mismatch:{lv}!={rv}"}

        return {"valid": False, "reason": f"unknown_math_adv_task:{task}"}
    except Exception as exc:
        return {"valid": False, "reason": f"math_adv_error:{exc}"}


# ── mod_003_logic_sat ─────────────────────────────────────────────────────────

def _truth_table(expr: Any, vars_list: tuple[sp.Symbol, ...] = (_A, _B, _C)) -> list[bool]:
    out: list[bool] = []
    for a in (False, True):
        for b in (False, True):
            for c in (False, True):
                subs = {vars_list[0]: a, vars_list[1]: b, vars_list[2]: c}
                if isinstance(expr, bool):
                    out.append(expr)
                else:
                    out.append(bool(expr.subs(subs)))
    return out


def verify_logic_sat(lhs: str, rhs: str, task: str) -> dict[str, Any]:
    """Verify propositional logic & SAT tasks by exact truth-table / SymPy.logic."""
    try:
        if task in {"to_cnf", "to_dnf", "simplify_bool", "demorgan"}:
            lv = sp.sympify(lhs, locals=_LOGIC_LOCALS)
            rv = sp.sympify(rhs, locals=_LOGIC_LOCALS)
            tl = _truth_table(lv)
            tr = _truth_table(rv)
            if tl != tr:
                return {"valid": False, "reason": "truth_table_mismatch"}
            if task == "to_cnf":
                # Check RHS is actually CNF (bool check via is_cnf)
                if not sp.logic.boolalg.is_cnf(rv):
                    return {"valid": False, "reason": "rhs_not_cnf"}
            if task == "to_dnf":
                if not sp.logic.boolalg.is_dnf(rv):
                    return {"valid": False, "reason": "rhs_not_dnf"}
            return {"valid": True, "reason": "ok"}

        if task == "is_tautology":
            lv = sp.sympify(lhs, locals=_LOGIC_LOCALS)
            expected = all(_truth_table(lv))
            rhs_norm = rhs.strip().lower()
            if rhs_norm not in {"true", "false"}:
                return {"valid": False, "reason": "expected_bool"}
            ok = (rhs_norm == "true") == expected
            return {"valid": ok, "reason": "ok" if ok else f"expected_{expected}"}

        if task == "sat_check":
            lv = sp.sympify(lhs, locals=_LOGIC_LOCALS)
            is_sat = bool(satisfiable(lv))
            rhs_norm = rhs.strip().lower()
            if rhs_norm not in {"sat", "unsat", "true", "false"}:
                return {"valid": False, "reason": "expected_sat_unsat"}
            got = rhs_norm in {"sat", "true"}
            ok = got == is_sat
            return {"valid": ok, "reason": "ok" if ok else f"expected_sat={is_sat}"}

        return {"valid": False, "reason": f"unknown_logic_task:{task}"}
    except Exception as exc:
        return {"valid": False, "reason": f"logic_error:{exc}"}


# ── mod_006_physics_modern ────────────────────────────────────────────────────

def verify_physics_modern(lhs: str, rhs: str, task: str) -> dict[str, Any]:
    """Verify modern physics numeric formula plans (safe eval + relative tolerance)."""
    rval = _parse_float(rhs)
    if rval is None:
        return {"valid": False, "reason": "rhs_not_numeric"}
    try:
        env: dict[str, Any] = {
            "sqrt": math.sqrt,
            "sin": math.sin,
            "cos": math.cos,
            "asin": math.asin,
            "radians": math.radians,
            "degrees": math.degrees,
            "pi": math.pi,
            "c": C_LIGHT,
            "h": H_PLANCK,
            "e": E_CHARGE,
        }
        lval = safe_eval_numeric(lhs, env)
    except Exception as exc:
        return {"valid": False, "reason": f"eval_error:{exc}"}

    # Physical domain sanity bounds
    if task == "carnot_eff" and not (0.0 <= lval <= 1.0):
        return {"valid": False, "reason": "carnot_eff_out_of_bounds"}
    if task == "lorentz_gamma" and lval < 1.0:
        return {"valid": False, "reason": "gamma_lt_1"}
    if task in {"de_broglie", "photon_energy"} and lval <= 0.0:
        return {"valid": False, "reason": "non_positive_quantum_quantity"}
    if task == "bohr_level" and lval >= 0.0:
        return {"valid": False, "reason": "bohr_energy_must_be_negative"}

    ok = _close_rel(lval, rval, tol=1e-2)
    return {"valid": ok, "lhs_val": lval, "rhs_val": rval, "reason": "ok" if ok else f"mismatch:{lval}!={rval}"}


# ── mod_007_space_astro ───────────────────────────────────────────────────────

def verify_space_astro(lhs: str, rhs: str, task: str) -> dict[str, Any]:
    """Verify orbital mechanics & astrophysics formula plans."""
    rval = _parse_float(rhs)
    if rval is None:
        return {"valid": False, "reason": "rhs_not_numeric"}
    try:
        env: dict[str, Any] = {
            "sqrt": math.sqrt,
            "log": math.log,
            "pi": math.pi,
            "G": G_CONST,
            "c": C_LIGHT,
            "sigma": SIGMA_SB,
            "g0": G0_STD,
        }
        lval = safe_eval_numeric(lhs, env)
    except Exception as exc:
        return {"valid": False, "reason": f"eval_error:{exc}"}

    if task in {"kepler_period", "schwarzschild_r", "stefan_boltzmann", "vis_viva"} and lval <= 0.0:
        return {"valid": False, "reason": f"non_positive_{task}"}
    if task == "tsiolkovsky_dv" and lval < 0.0:
        return {"valid": False, "reason": "negative_delta_v"}
    if task == "hohmann_dv" and lval <= 0.0:
        return {"valid": False, "reason": "non_positive_hohmann_dv"}
    if task == "doppler_z" and lval <= -1.0:
        return {"valid": False, "reason": "invalid_redshift"}

    ok = _close_rel(lval, rval, tol=1e-2)
    return {"valid": ok, "lhs_val": lval, "rhs_val": rval, "reason": "ok" if ok else f"mismatch:{lval}!={rval}"}
