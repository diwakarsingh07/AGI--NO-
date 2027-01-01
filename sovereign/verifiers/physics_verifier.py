"""Plug-in Domain Truth Verifier #3: Physics, Astrophysics & Nuclear Checks (V2.4).

Provides deterministic checks for `mod_002_physics.bin`:
  1. Dimensional analysis using SI base exponent vectors (M, L, T, I, K, N)
  2. Nuclear charge (Z) & baryon number (A) conservation checks
  3. Semi-Empirical Mass Formula (SEMF / Liquid Drop) binding energy per nucleon
  4. Safe numeric formula evaluation with exact CODATA constants
"""
from __future__ import annotations

import math
import re
from typing import Any

import sympy as sp


# SI base dimensions: (M, L, T, I, K, N) -> kg, m, s, A, K, mol
Dim = tuple[int, int, int, int, int, int]

QTY_DIMS: dict[str, Dim] = {
    "1": (0, 0, 0, 0, 0, 0),
    "m": (1, 0, 0, 0, 0, 0),       # mass
    "d": (0, 1, 0, 0, 0, 0),       # distance
    "r": (0, 1, 0, 0, 0, 0),       # radius
    "R": (0, 1, 0, 0, 0, 0),       # radius
    "h": (0, 1, 0, 0, 0, 0),       # height
    "lam": (0, 1, 0, 0, 0, 0),     # wavelength
    "t": (0, 0, 1, 0, 0, 0),       # time
    "T_orb": (0, 0, 1, 0, 0, 0),   # orbital period
    "v": (0, 1, -1, 0, 0, 0),      # velocity
    "v_esc": (0, 1, -1, 0, 0, 0),  # escape velocity
    "c": (0, 1, -1, 0, 0, 0),      # speed of light
    "a": (0, 1, -2, 0, 0, 0),      # acceleration
    "g": (0, 1, -2, 0, 0, 0),      # gravity accel
    "F": (1, 1, -2, 0, 0, 0),      # force (N)
    "p": (1, 1, -1, 0, 0, 0),      # momentum
    "E": (1, 2, -2, 0, 0, 0),      # energy (J)
    "KE": (1, 2, -2, 0, 0, 0),
    "PE": (1, 2, -2, 0, 0, 0),
    "W": (1, 2, -2, 0, 0, 0),      # work (J)
    "P_pow": (1, 2, -3, 0, 0, 0),  # power (W)
    "P": (1, -1, -2, 0, 0, 0),     # pressure (Pa)
    "V_vol": (0, 3, 0, 0, 0, 0),   # volume
    "I": (0, 0, 0, 1, 0, 0),       # current (A)
    "V": (1, 2, -3, -1, 0, 0),     # voltage (V)
    "R_ohm": (1, 2, -3, -2, 0, 0), # resistance (ohm)
    "f": (0, 0, -1, 0, 0, 0),      # frequency (Hz)
    "h_planck": (1, 2, -1, 0, 0, 0),
    "G": (-1, 3, -2, 0, 0, 0),     # gravitational constant
    "M": (1, 0, 0, 0, 0, 0),       # central mass
    "T": (0, 0, 0, 0, 1, 0),       # temperature (K)
    "n": (0, 0, 0, 0, 0, 1),       # moles
    "R_gas": (1, 2, -2, 0, -1, -1),
}

CONSTANTS: dict[str, float] = {
    "g": 9.81,
    "c": 2.99792458e8,
    "G": 6.67430e-11,
    "h": 6.62607015e-34,
    "hbar": 1.054571817e-34,
    "R_gas": 8.314462618,
    "pi": math.pi,
}


def _dim_add(a: Dim, b: Dim) -> Dim:
    return tuple(x + y for x, y in zip(a, b))  # type: ignore[return-value]


def _dim_scale(a: Dim, s: int) -> Dim:
    return tuple(x * s for x in a)  # type: ignore[return-value]


def infer_dimension(expr_str: str) -> Dim:
    """Infer SI base dimensions for multiplicative/power physics expressions (exact Rational math)."""
    s = expr_str.strip()
    if s in QTY_DIMS:
        return QTY_DIMS[s]
    try:
        float(s)
        return QTY_DIMS["1"]
    except ValueError:
        pass

    sym_map = {k: sp.Symbol(k, positive=True) for k in QTY_DIMS if k != "1"}
    parsed = sp.sympify(s, locals={**sym_map, "pi": sp.pi, "sqrt": sp.sqrt})

    def _walk(node: sp.Expr) -> tuple[sp.Rational, ...]:
        if node.is_Number or node is sp.pi:
            return tuple(sp.Rational(0) for _ in range(6))
        if node.is_Symbol:
            name = str(node)
            if name not in QTY_DIMS:
                raise ValueError(f"Unknown physical symbol: {name}")
            return tuple(sp.Rational(v) for v in QTY_DIMS[name])
        if isinstance(node, sp.Mul):
            cur = [sp.Rational(0) for _ in range(6)]
            for arg in node.args:
                ad = _walk(arg)
                cur = [c + a for c, a in zip(cur, ad)]
            return tuple(cur)
        if isinstance(node, sp.Pow):
            base, exp = node.args
            if not exp.is_Number:
                raise ValueError(f"Non-numeric exponent in {node}")
            bd = _walk(base)
            er = sp.nsimplify(exp, rational=True)
            return tuple(d * er for d in bd)
        if isinstance(node, sp.Add):
            dims = [_walk(a) for a in node.args]
            if any(d != dims[0] for d in dims[1:]):
                raise ValueError(f"Dimension mismatch in sum: {dims}")
            return dims[0]
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    final = _walk(parsed)
    if any(not d.is_Integer for d in final):
        raise ValueError(f"Non-integer final dimension for {expr_str}: {final}")
    return tuple(int(d) for d in final)  # type: ignore[return-value]


def check_dimensional_equality(lhs: str, rhs: str) -> dict[str, Any]:
    """Verify LHS and RHS share identical SI base dimensions."""
    try:
        dl = infer_dimension(lhs)
        dr = infer_dimension(rhs)
        return {
            "valid": dl == dr,
            "lhs_dim": dl,
            "rhs_dim": dr,
            "reason": "ok" if dl == dr else f"dimension_mismatch:{dl}!={dr}",
        }
    except Exception as exc:
        return {"valid": False, "reason": str(exc)}


def check_nuclear_conservation(
    reactants: list[tuple[int, int]],
    products: list[tuple[int, int]],
) -> dict[str, Any]:
    """Verify charge number Z and mass/baryon number A are conserved in a nuclear reaction."""
    z_in = sum(z for z, _ in reactants)
    a_in = sum(a for _, a in reactants)
    z_out = sum(z for z, _ in products)
    a_out = sum(a for _, a in products)
    ok = (z_in == z_out) and (a_in == a_out)
    return {
        "valid": ok,
        "z_in": z_in, "z_out": z_out,
        "a_in": a_in, "a_out": a_out,
        "reason": "ok" if ok else "conservation_violated",
    }


def semf_binding_energy_per_nucleon(Z: int, A: int) -> float:
    """Semi-Empirical Mass Formula (Liquid Drop Model) B/A in MeV/nucleon."""
    if A <= 0 or Z < 0 or Z > A:
        raise ValueError(f"Invalid nucleus (Z={Z}, A={A})")
    a_v, a_s, a_c, a_a, a_p = 15.75, 17.8, 0.711, 23.7, 11.18
    N = A - Z
    if A % 2 == 1:
        delta = 0.0
    elif Z % 2 == 0 and N % 2 == 0:
        delta = a_p / (A ** 0.5)
    else:
        delta = -a_p / (A ** 0.5)
    B = (
        a_v * A
        - a_s * (A ** (2.0 / 3.0))
        - a_c * (Z * (Z - 1)) / (A ** (1.0 / 3.0))
        - a_a * ((A - 2 * Z) ** 2) / A
        + delta
    )
    return round(B / A, 4)


_SAFE_PHY_RE = re.compile(r"^[0-9a-zA-Z_\+\-\*/\.\(\)\s]+$")


def eval_physics_expr(expr: str, values: dict[str, float]) -> float:
    if not _SAFE_PHY_RE.fullmatch(expr.strip()):
        raise ValueError(f"Unsafe physics expression: {expr}")
    env: dict[str, Any] = {
        "sqrt": math.sqrt,
        "pi": math.pi,
        **CONSTANTS,
        **values,
    }
    return float(eval(expr, {"__builtins__": {}}, env))  # noqa: S307
