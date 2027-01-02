"""Sovereign V3 Unified Wave 1+2+3 Verified Data Generator.

Generates strictly disjoint, deterministically-verified JSONL splits:
  - train.jsonl
  - test_id.jsonl  (zero prompt overlap with train)
  - test_ood.jsonl (shifted larger 2-4 digit / OOD ranges, zero overlap with train & test_id)
  - data_report.json

Reuses the EXACT frozen `UniversalSymbolicTokenizer` (hash `d68431898786f9c7`).
Supports all 14 Wave 1, 2, and 3 modules via `--module <name>` or `--wave 1|2|3|all`.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

import sympy as sp
from sympy.logic.boolalg import And, Equivalent, Implies, Not, Or, to_cnf, to_dnf, simplify_logic
from sympy.logic.inference import satisfiable

from .math_data_gen import write_jsonl
from .symbolic_tokenizer import UniversalSymbolicTokenizer
from .verifiers import VERIFY_DISPATCH, WAVE_MODULES
from .verifiers.physics_verifier import semf_binding_energy_per_nucleon
from .verifiers.wave1_verifier import C_LIGHT, E_CHARGE, G0_STD, G_CONST, H_PLANCK, SIGMA_SB
from .verifiers.wave2_verifier import ATOMIC_MASS, DNA_COMP, DNA_TO_RNA, FARADAY, R_GAS, dijkstra_shortest, translate_mrna

_X = sp.Symbol("x")
_Y = sp.Symbol("y")
_F = sp.Function("f")
_A = sp.Symbol("A")
_B = sp.Symbol("B")
_C = sp.Symbol("C")


def _fmt(v: float) -> str:
    if abs(v) >= 1e6 or (0 < abs(v) < 1e-3):
        return f"{v:.5g}"
    return f"{v:.4f}".rstrip("0").rstrip(".")


def _nz(rng: random.Random, lo: int, hi: int) -> int:
    v = rng.randint(lo, hi)
    while v == 0:
        v = rng.randint(lo, hi)
    return v


# ── WAVE 1 GENERATORS ─────────────────────────────────────────────────────────

def _gen_math_adv(rng: random.Random, ood: bool) -> dict[str, Any]:
    task = rng.choice(["det3", "eig2", "inv2", "ode1", "partial_diff", "bayes", "binom_prob", "taylor"])
    if task == "det3":
        lo, hi = (-20, 20) if ood else (-9, 9)
        vals = [[rng.randint(lo, hi) for _ in range(3)] for _ in range(3)]
        m = sp.Matrix(vals)
        det_val = int(m.det())
        lhs = f"Matrix({vals}).det()"
        return {"domain": "math_adv", "task": task, "expr": str(vals), "lhs": lhs, "rhs": str(det_val), "answer": str(det_val)}

    if task == "eig2":
        # Construct 2x2 matrix with guaranteed integer eigenvalues
        l1 = rng.randint(12, 35) if ood else rng.randint(-10, 10)
        l2 = rng.randint(-35, -12) if ood else rng.randint(-10, 10)
        m = sp.Matrix([[l1, rng.randint(-9, 9)], [0, l2]])
        eigs = sorted([int(k) for k in m.eigenvals().keys()])
        vals = m.tolist()
        lhs = f"Matrix({vals}).eigenvals()"
        rhs = str(eigs)
        return {"domain": "math_adv", "task": task, "expr": str(vals), "lhs": lhs, "rhs": rhs, "answer": rhs}

    if task == "inv2":
        # Construct invertible 2x2 matrix with small nonzero det
        a = _nz(rng, 10, 25) if ood else _nz(rng, -9, 9)
        d = _nz(rng, 10, 25) if ood else _nz(rng, -9, 9)
        b = rng.randint(-12, 12) if ood else rng.randint(-6, 6)
        c = rng.randint(-12, 12) if ood else rng.randint(-6, 6)
        if a * d - b * c == 0:
            d += 1
        m = sp.Matrix([[a, b], [c, d]])
        inv = m.inv()
        vals = m.tolist()
        lhs = f"Matrix({vals}).inv()"
        rhs = f"Matrix({inv.tolist()})"
        return {"domain": "math_adv", "task": task, "expr": str(vals), "lhs": lhs, "rhs": rhs, "answer": rhs}

    if task == "ode1":
        k = _nz(rng, 11, 45) if ood else _nz(rng, -10, 10)
        ode_lhs = f"dsolve(Eq(diff(f(x), x) + ({k})*f(x), 0), f(x))"
        sol = sp.dsolve(sp.Eq(sp.diff(_F(_X), _X) + k * _F(_X), 0), _F(_X))
        rhs = str(sol)
        return {"domain": "math_adv", "task": task, "expr": f"f'(x) + ({k})*f(x) = 0", "lhs": ode_lhs, "rhs": rhs, "answer": rhs}

    if task == "partial_diff":
        a = _nz(rng, 12, 99) if ood else _nz(rng, 1, 15)
        b = _nz(rng, 12, 99) if ood else _nz(rng, 1, 15)
        p = rng.randint(2, 5)
        q = rng.randint(1, 4)
        var = rng.choice(["x", "y"])
        expr = a * _X**p * _Y**q + b * _X * _Y
        dv = sp.diff(expr, _X if var == "x" else _Y)
        return {"domain": "math_adv", "task": task, "expr": f"d/d{var}({expr})", "lhs": f"diff({expr}, {var})", "rhs": str(dv), "answer": str(dv)}

    if task == "bayes":
        p_a = rng.randint(15, 85) if ood else rng.randint(10, 90)
        p_ba = rng.randint(20, 95) if ood else rng.randint(10, 90)
        p_bna = rng.randint(5, 60) if ood else rng.randint(5, 70)
        num = p_ba * p_a
        den = p_ba * p_a + p_bna * (100 - p_a)
        ans = sp.Rational(num, den)
        lhs = f"Rational({p_ba}*{p_a}, {p_ba}*{p_a} + {p_bna}*{100 - p_a})"
        return {"domain": "math_adv", "task": task, "expr": f"P(A)={p_a}%, P(B|A)={p_ba}%, P(B|~A)={p_bna}%", "lhs": lhs, "rhs": str(ans), "answer": str(ans)}

    if task == "binom_prob":
        n = rng.randint(10, 18) if ood else rng.randint(3, 9)
        k = rng.randint(1, n - 1)
        p_num = rng.randint(1, 9)
        p_den = rng.randint(p_num + 1, 12)
        p = sp.Rational(p_num, p_den)
        ans = sp.binomial(n, k) * p**k * (1 - p)**(n - k)
        lhs = f"binomial({n}, {k})*Rational({p_num}, {p_den})**{k}*Rational({p_den - p_num}, {p_den})**{n - k}"
        return {"domain": "math_adv", "task": task, "expr": f"n={n}, k={k}, p={p_num}/{p_den}", "lhs": lhs, "rhs": str(ans), "answer": str(ans)}

    # taylor
    fn_name = rng.choice(["exp", "sin", "cos"])
    k = rng.randint(6, 15) if ood else rng.randint(1, 5)
    order = rng.randint(3, 5)
    fn_expr = {"exp": sp.exp(k * _X), "sin": sp.sin(k * _X), "cos": sp.cos(k * _X)}[fn_name]
    ser = sp.series(fn_expr, _X, 0, order).removeO()
    return {"domain": "math_adv", "task": task, "expr": f"{fn_name}({k}*x) order {order}", "lhs": f"series({fn_name}({k}*x), x, 0, {order})", "rhs": str(ser), "answer": str(ser)}


def _rand_bool_expr(rng: random.Random, ood: bool) -> Any:
    vs = [_A, _B, _C]
    atoms = [v if rng.random() < 0.65 else Not(v) for v in vs]
    depth = rng.randint(4, 5) if ood else rng.randint(2, 3)
    expr = rng.choice(atoms)
    for _ in range(depth):
        other = rng.choice(atoms)
        op = rng.choice(["and", "or", "imp", "eq"])
        if op == "and":
            expr = And(expr, other)
        elif op == "or":
            expr = Or(expr, other)
        elif op == "imp":
            expr = Implies(expr, other)
        else:
            expr = Equivalent(expr, other)
    return expr


def _gen_logic_sat(rng: random.Random, ood: bool) -> dict[str, Any]:
    task = rng.choice(["to_cnf", "to_dnf", "simplify_bool", "demorgan", "is_tautology", "sat_check"])
    if task == "demorgan":
        op = rng.choice(["and", "or"])
        a_s = rng.choice([_A, Not(_A)])
        b_s = rng.choice([_B, Not(_B)])
        c_s = rng.choice([_C, Not(_C)]) if ood else None
        inner = And(a_s, b_s, c_s) if (op == "and" and c_s is not None) else (
            Or(a_s, b_s, c_s) if (op == "or" and c_s is not None) else (And(a_s, b_s) if op == "and" else Or(a_s, b_s))
        )
        expr = Not(inner)
        rhs = simplify_logic(expr)
        return {"domain": "logic_sat", "task": task, "expr": str(expr), "lhs": str(expr), "rhs": str(rhs), "answer": str(rhs)}

    expr = _rand_bool_expr(rng, ood)
    if task == "to_cnf":
        rhs = to_cnf(expr, simplify=True)
        return {"domain": "logic_sat", "task": task, "expr": str(expr), "lhs": str(expr), "rhs": str(rhs), "answer": str(rhs)}
    if task == "to_dnf":
        rhs = to_dnf(expr, simplify=True)
        return {"domain": "logic_sat", "task": task, "expr": str(expr), "lhs": str(expr), "rhs": str(rhs), "answer": str(rhs)}
    if task == "simplify_bool":
        rhs = simplify_logic(expr)
        return {"domain": "logic_sat", "task": task, "expr": str(expr), "lhs": str(expr), "rhs": str(rhs), "answer": str(rhs)}
    if task == "is_tautology":
        taut = all(bool(expr.subs({_A: a, _B: b, _C: c})) for a in (False, True) for b in (False, True) for c in (False, True))
        ans = "True" if taut else "False"
        return {"domain": "logic_sat", "task": task, "expr": str(expr), "lhs": str(expr), "rhs": ans, "answer": ans}
    sat = bool(satisfiable(expr))
    ans = "SAT" if sat else "UNSAT"
    return {"domain": "logic_sat", "task": task, "expr": str(expr), "lhs": str(expr), "rhs": ans, "answer": ans}


def _gen_physics_modern(rng: random.Random, ood: bool) -> dict[str, Any]:
    task = rng.choice(["lorentz_force", "snell_law", "carnot_eff", "de_broglie", "photon_energy", "bohr_level", "lorentz_gamma"])
    if task == "lorentz_force":
        q = rng.randint(15, 250) if ood else rng.randint(1, 14)
        v = rng.randint(120, 990) if ood else rng.randint(5, 100)
        b = rng.randint(11, 60) if ood else rng.randint(1, 10)
        lhs = f"{q}*{v}*{b}"
        ans = _fmt(q * v * b)
        return {"domain": "physics_modern", "task": task, "expr": f"q={q} C, v={v} m/s, B={b} T", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "snell_law":
        n1 = round(rng.uniform(1.5, 2.4) if ood else rng.uniform(1.0, 1.49), 2)
        n2 = round(rng.uniform(n1 + 0.1, 3.0), 2)
        th1 = rng.randint(15, 70)
        val = math.degrees(math.asin((n1 * math.sin(math.radians(th1))) / n2))
        lhs = f"degrees(asin({n1}*sin(radians({th1}))/{n2}))"
        ans = _fmt(val)
        return {"domain": "physics_modern", "task": task, "expr": f"n1={n1}, n2={n2}, theta1={th1} deg", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "carnot_eff":
        t_h = rng.randint(850, 2400) if ood else rng.randint(350, 800)
        t_c = rng.randint(150, t_h - 50)
        lhs = f"1 - {t_c}/{t_h}"
        ans = _fmt(1.0 - t_c / t_h)
        return {"domain": "physics_modern", "task": task, "expr": f"T_c={t_c} K, T_h={t_h} K", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "de_broglie":
        m = round(rng.uniform(10.0, 150.0) if ood else rng.uniform(0.5, 9.9), 2)
        v = rng.randint(200, 950) if ood else rng.randint(10, 180)
        lhs = f"h/({m}*{v})"
        ans = _fmt(H_PLANCK / (m * v))
        return {"domain": "physics_modern", "task": task, "expr": f"m={m} kg, v={v} m/s", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "photon_energy":
        lam_nm = rng.randint(1000, 4500) if ood else rng.randint(120, 950)
        lhs = f"h*c/({lam_nm}e-9)"
        ans = _fmt(H_PLANCK * C_LIGHT / (lam_nm * 1e-9))
        return {"domain": "physics_modern", "task": task, "expr": f"lambda={lam_nm} nm", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "bohr_level":
        z = rng.randint(11, 40) if ood else rng.randint(1, 10)
        n = rng.randint(1, 12)
        lhs = f"-13.6*({z}**2)/({n}**2)"
        ans = _fmt(-13.6 * (z**2) / (n**2))
        return {"domain": "physics_modern", "task": task, "expr": f"Z={z}, n={n}", "lhs": lhs, "rhs": ans, "answer": ans}

    # lorentz_gamma
    beta = round(rng.uniform(0.90, 0.995) if ood else rng.uniform(0.10, 0.89), 3)
    lhs = f"1/sqrt(1 - {beta}**2)"
    ans = _fmt(1.0 / math.sqrt(1.0 - beta**2))
    return {"domain": "physics_modern", "task": task, "expr": f"v={beta}*c", "lhs": lhs, "rhs": ans, "answer": ans}


def _gen_space_astro(rng: random.Random, ood: bool) -> dict[str, Any]:
    task = rng.choice(["kepler_period", "tsiolkovsky_dv", "hohmann_dv", "vis_viva", "schwarzschild_r", "stefan_boltzmann", "doppler_z"])
    if task == "kepler_period":
        a_au = round(rng.uniform(15.0, 95.0) if ood else rng.uniform(0.3, 14.0), 2)
        lhs = f"sqrt({a_au}**3)"
        ans = _fmt(math.sqrt(a_au**3))
        return {"domain": "space_astro", "task": task, "expr": f"a={a_au} AU (period in yr)", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "tsiolkovsky_dv":
        isp = rng.randint(450, 1200) if ood else rng.randint(180, 440)
        mf = rng.randint(10, 50)
        m0 = mf * rng.randint(2, 12)
        val = isp * G0_STD * math.log(m0 / mf)
        lhs = f"{isp}*g0*log({m0}/{mf})"
        ans = _fmt(val)
        return {"domain": "space_astro", "task": task, "expr": f"Isp={isp} s, m0={m0} kg, mf={mf} kg", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "hohmann_dv":
        r1 = rng.randint(7000, 12000) if not ood else rng.randint(15000, 40000)
        r2 = r1 + (rng.randint(2000, 20000) if not ood else rng.randint(25000, 120000))
        mu = 398600.4418  # km^3/s^2 Earth
        r1f, r2f = float(r1), float(r2)
        dv1 = math.sqrt(mu / r1f) * (math.sqrt(2 * r2f / (r1f + r2f)) - 1)
        dv2 = math.sqrt(mu / r2f) * (1 - math.sqrt(2 * r1f / (r1f + r2f)))
        dv = dv1 + dv2
        lhs = f"sqrt(398600.4418/{r1})*(sqrt(2*{r2}/({r1}+{r2}))-1)+sqrt(398600.4418/{r2})*(1-sqrt(2*{r1}/({r1}+{r2})))"
        ans = _fmt(dv)
        return {"domain": "space_astro", "task": task, "expr": f"r1={r1} km, r2={r2} km", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "vis_viva":
        r = rng.randint(6800, 20000) if not ood else rng.randint(21000, 80000)
        a = r + rng.randint(500, 15000)
        val = math.sqrt(398600.4418 * (2.0 / r - 1.0 / a))
        lhs = f"sqrt(398600.4418*(2/{r}-1/{a}))"
        ans = _fmt(val)
        return {"domain": "space_astro", "task": task, "expr": f"r={r} km, a={a} km", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "schwarzschild_r":
        m_solar = rng.randint(15, 500) if ood else rng.randint(1, 14)
        lhs = f"2*G*({m_solar}*1.9885e30)/(c**2)"
        ans = _fmt(2 * G_CONST * m_solar * 1.9885e30 / (C_LIGHT**2))
        return {"domain": "space_astro", "task": task, "expr": f"M={m_solar} M_sun", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "stefan_boltzmann":
        t_k = rng.randint(9000, 28000) if ood else rng.randint(2500, 8500)
        r_m = rng.randint(10, 99) if ood else rng.randint(1, 9)
        lhs = f"4*pi*({r_m}e8)**2*sigma*({t_k}**4)"
        ans = _fmt(4 * math.pi * ((r_m * 1e8) ** 2) * SIGMA_SB * (t_k**4))
        return {"domain": "space_astro", "task": task, "expr": f"R={r_m}e8 m, T={t_k} K", "lhs": lhs, "rhs": ans, "answer": ans}

    # doppler_z
    lam0 = rng.randint(400, 700)
    shift = rng.randint(120, 450) if ood else rng.randint(5, 110)
    lam_obs = lam0 + shift
    lhs = f"({lam_obs}-{lam0})/{lam0}"
    ans = _fmt((lam_obs - lam0) / lam0)
    return {"domain": "space_astro", "task": task, "expr": f"lam_obs={lam_obs} nm, lam0={lam0} nm", "lhs": lhs, "rhs": ans, "answer": ans}


# ── WAVE 2 GENERATORS ─────────────────────────────────────────────────────────

_BALANCED_TEMPLATES = [
    ("H2 + O2 -> H2O", "2 H2 + O2 -> 2 H2O"),
    ("N2 + H2 -> NH3", "N2 + 3 H2 -> 2 NH3"),
    ("CH4 + O2 -> CO2 + H2O", "CH4 + 2 O2 -> CO2 + 2 H2O"),
    ("Fe + O2 -> Fe2O3", "4 Fe + 3 O2 -> 2 Fe2O3"),
    ("H2 + Cl2 -> HCl", "H2 + Cl2 -> 2 HCl"),
    ("Na + Cl2 -> NaCl", "2 Na + Cl2 -> 2 NaCl"),
    ("Mg + O2 -> MgO", "2 Mg + O2 -> 2 MgO"),
    ("Al + O2 -> Al2O3", "4 Al + 3 O2 -> 2 Al2O3"),
    ("C + O2 -> CO2", "C + O2 -> CO2"),
    ("SO2 + O2 -> SO3", "2 SO2 + O2 -> 2 SO3"),
]


def _gen_chem(rng: random.Random, ood: bool) -> dict[str, Any]:
    task = rng.choice(["balance_eq", "molar_mass", "ideal_gas", "pH", "pOH", "gibbs_dg", "nernst", "arrhenius"])
    if task == "balance_eq":
        k = rng.randint(2, 9) if ood else 1
        unbal, bal = rng.choice(_BALANCED_TEMPLATES)
        if k > 1:
            # Multiply balanced coeffs by k for varied unique prompts
            left_s, right_s = bal.split("->")
            def _scale(side: str) -> str:
                out = []
                for t in side.split("+"):
                    parts = t.strip().split()
                    if len(parts) == 2:
                        out.append(f"{int(parts[0]) * k} {parts[1]}")
                    else:
                        out.append(f"{k} {parts[0]}")
                return " + ".join(out)
            bal_k = f"{_scale(left_s)} -> {_scale(right_s)}"
            return {"domain": "chem", "task": task, "expr": f"({k}x) {unbal}", "lhs": f"({k}x) {unbal}", "rhs": bal_k, "answer": bal_k}
        return {"domain": "chem", "task": task, "expr": unbal, "lhs": unbal, "rhs": bal, "answer": bal}

    if task == "molar_mass":
        c = rng.randint(1, 20) if not ood else rng.randint(21, 50)
        h = rng.randint(2, 40) if not ood else rng.randint(42, 100)
        o = rng.randint(0, 10)
        val = c * ATOMIC_MASS["C"] + h * ATOMIC_MASS["H"] + o * ATOMIC_MASS["O"]
        lhs = f"{c}*12.011 + {h}*1.008 + {o}*15.999"
        ans = _fmt(val)
        return {"domain": "chem", "task": task, "expr": f"C{c}H{h}O{o}", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "ideal_gas":
        n = rng.randint(1, 25) if not ood else rng.randint(26, 120)
        t_k = rng.randint(250, 600) if not ood else rng.randint(610, 1500)
        v_l = rng.randint(5, 80) if not ood else rng.randint(85, 400)
        lhs = f"({n}*R*{t_k})/{v_l}"
        ans = _fmt(n * R_GAS * t_k / v_l)
        return {"domain": "chem", "task": task, "expr": f"n={n} mol, T={t_k} K, V={v_l} L", "lhs": lhs, "rhs": ans, "answer": ans}

    if task in {"pH", "pOH"}:
        exp = round(rng.uniform(8.5, 13.5) if ood else rng.uniform(0.5, 8.4), 2)
        conc = 10 ** (-exp)
        lhs = f"-log10({conc:.4e})"
        ans = _fmt(-math.log10(conc))
        return {"domain": "chem", "task": task, "expr": f"conc={conc:.4e} M", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "gibbs_dg":
        dh = rng.randint(-400, 400) if not ood else rng.randint(410, 1200)
        t_k = rng.randint(200, 900) if not ood else rng.randint(910, 2000)
        ds = round(rng.uniform(-0.3, 0.3), 3)
        lhs = f"{dh} - {t_k}*{ds}"
        ans = _fmt(dh - t_k * ds)
        return {"domain": "chem", "task": task, "expr": f"dH={dh} kJ, T={t_k} K, dS={ds} kJ/K", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "nernst":
        e0 = round(rng.uniform(0.2, 2.5), 2)
        n_e = rng.randint(1, 4)
        q_val = rng.randint(10, 500) if ood else rng.randint(1, 9)
        lhs = f"{e0} - (R*298.15/({n_e}*F))*log({q_val})"
        ans = _fmt(e0 - (R_GAS * 298.15 / (n_e * FARADAY)) * math.log(q_val))
        return {"domain": "chem", "task": task, "expr": f"E0={e0} V, n={n_e}, Q={q_val}", "lhs": lhs, "rhs": ans, "answer": ans}

    # arrhenius
    a_f = rng.randint(10, 500) if ood else rng.randint(1, 9)
    ea_kj = rng.randint(20, 120)
    t_k = rng.randint(280, 900)
    lhs = f"{a_f}*exp(-{ea_kj}000/(R*{t_k}))"
    ans = _fmt(a_f * math.exp(-ea_kj * 1000 / (R_GAS * t_k)))
    return {"domain": "chem", "task": task, "expr": f"A={a_f}, Ea={ea_kj} kJ/mol, T={t_k} K", "lhs": lhs, "rhs": ans, "answer": ans}


def _gen_bio(rng: random.Random, ood: bool) -> dict[str, Any]:
    task = rng.choice(["dna_complement", "transcribe_rna", "translate_codon", "hardy_weinberg", "michaelis_menten", "logistic_growth"])
    if task == "dna_complement":
        ln = rng.randint(13, 21) if ood else rng.randint(6, 12)
        seq = "".join(rng.choice("ACGT") for _ in range(ln))
        ans = seq.translate(DNA_COMP)
        return {"domain": "bio", "task": task, "expr": seq, "lhs": seq, "rhs": ans, "answer": ans}

    if task == "transcribe_rna":
        ln = rng.randint(13, 21) if ood else rng.randint(6, 12)
        seq = "".join(rng.choice("ACGT") for _ in range(ln))
        ans = seq.translate(DNA_TO_RNA)
        return {"domain": "bio", "task": task, "expr": seq, "lhs": seq, "rhs": ans, "answer": ans}

    if task == "translate_codon":
        n_codons = rng.randint(5, 8) if ood else rng.randint(2, 4)
        seq = "".join(rng.choice("ACGU") for _ in range(n_codons * 3))
        ans = translate_mrna(seq)
        return {"domain": "bio", "task": task, "expr": seq, "lhs": seq, "rhs": ans, "answer": ans}

    if task == "hardy_weinberg":
        p = round(rng.uniform(0.76, 0.98) if ood else rng.uniform(0.05, 0.75), 3)
        lhs = f"2*{p}*(1-{p})"
        ans = _fmt(2 * p * (1 - p))
        return {"domain": "bio", "task": task, "expr": f"p={p} (2pq heterozygote freq)", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "michaelis_menten":
        vmax = rng.randint(200, 950) if ood else rng.randint(10, 190)
        km = rng.randint(5, 100)
        s = rng.randint(1, 200)
        lhs = f"({vmax}*{s})/({km}+{s})"
        ans = _fmt(vmax * s / (km + s))
        return {"domain": "bio", "task": task, "expr": f"Vmax={vmax}, Km={km}, S={s}", "lhs": lhs, "rhs": ans, "answer": ans}

    # logistic_growth: dN/dt = r*N*(1 - N/K)
    k = rng.randint(1500, 9000) if ood else rng.randint(100, 1400)
    n_pop = rng.randint(10, k - 10)
    r = round(rng.uniform(0.1, 1.5), 2)
    lhs = f"{r}*{n_pop}*(1-{n_pop}/{k})"
    ans = _fmt(r * n_pop * (1 - n_pop / k))
    return {"domain": "bio", "task": task, "expr": f"r={r}, N={n_pop}, K={k}", "lhs": lhs, "rhs": ans, "answer": ans}


def _gen_materials_nuc(rng: random.Random, ood: bool) -> dict[str, Any]:
    task = rng.choice(["semf_superheavy", "half_life", "youngs_modulus", "thermal_exp", "bragg_d", "q_value"])
    if task == "semf_superheavy":
        z = rng.randint(114, 126) if ood else rng.randint(6, 113)
        n = int(round(z * rng.uniform(1.1, 1.6)))
        a = z + n
        val = semf_binding_energy_per_nucleon(z, a)
        ans = _fmt(val)
        return {"domain": "materials_nuc", "task": task, "expr": f"Z={z}, A={a}", "lhs": f"semf({z}, {a})", "rhs": ans, "answer": ans}

    if task == "half_life":
        n0 = rng.randint(1000, 9999) if ood else rng.randint(50, 999)
        t = rng.randint(5, 80)
        th = rng.randint(5, 40)
        lhs = f"{n0}*0.5**({t}/{th})"
        ans = _fmt(n0 * (0.5 ** (t / th)))
        return {"domain": "materials_nuc", "task": task, "expr": f"N0={n0}, t={t}, t_half={th}", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "youngs_modulus":
        f_n = rng.randint(1500, 9500) if ood else rng.randint(100, 1400)
        l0 = round(rng.uniform(1.0, 5.0), 2)
        area = round(rng.uniform(0.001, 0.05), 4)
        dl = round(rng.uniform(0.0005, 0.02), 4)
        lhs = f"({f_n}*{l0})/({area}*{dl})"
        ans = _fmt((f_n * l0) / (area * dl))
        return {"domain": "materials_nuc", "task": task, "expr": f"F={f_n} N, L0={l0} m, A={area} m2, dL={dl} m", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "thermal_exp":
        l0 = rng.randint(100, 999) if ood else rng.randint(1, 99)
        alpha = round(rng.uniform(10.0, 30.0), 1)
        dt = rng.randint(20, 300)
        lhs = f"{l0}*({alpha}e-6)*{dt}"
        ans = _fmt(l0 * (alpha * 1e-6) * dt)
        return {"domain": "materials_nuc", "task": task, "expr": f"L0={l0} m, alpha={alpha}e-6 /K, dT={dt} K", "lhs": lhs, "rhs": ans, "answer": ans}

    if task == "bragg_d":
        n_ord = rng.randint(1, 4)
        lam = round(rng.uniform(1.6, 3.0) if ood else rng.uniform(0.5, 1.59), 3)
        theta = rng.randint(12, 75)
        lhs = f"({n_ord}*{lam})/(2*sin(radians({theta})))"
        ans = _fmt((n_ord * lam) / (2 * math.sin(math.radians(theta))))
        return {"domain": "materials_nuc", "task": task, "expr": f"n={n_ord}, lambda={lam} A, theta={theta} deg", "lhs": lhs, "rhs": ans, "answer": ans}

    # q_value: dm (u) * 931.494 MeV
    dm = round(rng.uniform(0.05, 0.9) if ood else rng.uniform(0.001, 0.049), 4)
    lhs = f"{dm}*931.494"
    ans = _fmt(dm * 931.494)
    return {"domain": "materials_nuc", "task": task, "expr": f"dm={dm} u (MeV)", "lhs": lhs, "rhs": ans, "answer": ans}


def _gen_cs_theory(rng: random.Random, ood: bool) -> dict[str, Any]:
    task = rng.choice(["dec_to_bin", "dec_to_hex", "dec_to_oct", "twos_comp", "cidr_hosts", "master_theorem", "shannon_entropy", "dijkstra_dist"])
    if task == "dec_to_bin":
        n = rng.randint(1024, 65535) if ood else rng.randint(1, 1023)
        return {"domain": "cs_theory", "task": task, "expr": str(n), "lhs": str(n), "rhs": bin(n)[2:], "answer": bin(n)[2:]}
    if task == "dec_to_hex":
        n = rng.randint(4096, 65535) if ood else rng.randint(1, 4095)
        ans = hex(n)[2:].upper()
        return {"domain": "cs_theory", "task": task, "expr": str(n), "lhs": str(n), "rhs": ans, "answer": ans}
    if task == "dec_to_oct":
        n = rng.randint(1024, 32767) if ood else rng.randint(1, 1023)
        ans = oct(n)[2:]
        return {"domain": "cs_theory", "task": task, "expr": str(n), "lhs": str(n), "rhs": ans, "answer": ans}
    if task == "twos_comp":
        bits = 12 if ood else 8
        val = rng.randint(-(1 << (bits - 1)), -1)
        ans = format(val & ((1 << bits) - 1), f"0{bits}b")
        return {"domain": "cs_theory", "task": task, "expr": f"{val} in {bits}-bit", "lhs": f"twos({val}, {bits})", "rhs": ans, "answer": ans}
    if task == "cidr_hosts":
        prefix = rng.randint(1, 15) if ood else rng.randint(16, 30)
        ans = str((1 << (32 - prefix)) - 2)
        return {"domain": "cs_theory", "task": task, "expr": f"/{prefix}", "lhs": f"/{prefix}", "rhs": ans, "answer": ans}
    if task == "master_theorem":
        b = rng.choice([2, 3, 4])
        p = rng.randint(1, 4) if ood else rng.randint(1, 3)
        a = b**p
        d = rng.randint(0, p + 2)
        logba = float(p)
        if abs(logba - d) < 1e-6:
            ans = f"O(n^{d}*log(n))" if d != 1 else "O(n*log(n))"
        elif logba > d:
            ans = f"O(n^{int(logba)})" if logba != 1 else "O(n)"
        else:
            ans = f"O(n^{d})" if d != 1 else "O(n)"
        return {"domain": "cs_theory", "task": task, "expr": f"T(n)={a}*T(n/{b})+n^{d}", "lhs": f"{a},{b},{d}", "rhs": ans, "answer": ans}
    if task == "shannon_entropy":
        w = [rng.randint(1, 20) for _ in range(4 if ood else 3)]
        tot = sum(w)
        ps = [round(x / tot, 4) for x in w[:-1]]
        ps.append(round(1.0 - sum(ps), 4))
        if ps[-1] <= 0:
            ps = [0.25, 0.25, 0.25, 0.25]
        ent = -sum(p * math.log2(p) for p in ps if p > 0)
        lhs = ",".join(str(p) for p in ps)
        ans = _fmt(ent)
        return {"domain": "cs_theory", "task": task, "expr": f"p=[{lhs}]", "lhs": lhs, "rhs": ans, "answer": ans}

    # dijkstra_dist
    n_nodes = 5 if ood else 4
    edges = []
    for u in range(n_nodes - 1):
        edges.append((u, u + 1, rng.randint(1, 30 if ood else 15)))
    for _ in range(3):
        u = rng.randint(0, n_nodes - 2)
        v = rng.randint(u + 1, n_nodes - 1)
        edges.append((u, v, rng.randint(1, 30 if ood else 15)))
    dist = dijkstra_shortest(edges, 0, n_nodes - 1)
    assert dist is not None
    lhs = f"{edges}|0->{n_nodes - 1}"
    return {"domain": "cs_theory", "task": task, "expr": lhs, "lhs": lhs, "rhs": str(dist), "answer": str(dist)}


def _gen_electronics(rng: random.Random, ood: bool) -> dict[str, Any]:
    task = rng.choice(["series_r", "parallel_r", "voltage_divider", "rc_tau", "rl_tau", "rlc_res_freq", "opamp_gain", "nyquist_rate", "snr_db"])
    if task == "series_r":
        r1 = rng.randint(1000, 9999) if ood else rng.randint(10, 999)
        r2 = rng.randint(1000, 9999) if ood else rng.randint(10, 999)
        return {"domain": "electronics", "task": task, "expr": f"R1={r1}, R2={r2}", "lhs": f"{r1}+{r2}", "rhs": str(r1 + r2), "answer": str(r1 + r2)}
    if task == "parallel_r":
        r1 = rng.randint(1000, 9999) if ood else rng.randint(10, 999)
        r2 = rng.randint(1000, 9999) if ood else rng.randint(10, 999)
        ans = _fmt((r1 * r2) / (r1 + r2))
        return {"domain": "electronics", "task": task, "expr": f"R1={r1}, R2={r2}", "lhs": f"({r1}*{r2})/({r1}+{r2})", "rhs": ans, "answer": ans}
    if task == "voltage_divider":
        vin = rng.randint(25, 240) if ood else rng.randint(3, 24)
        r1 = rng.randint(100, 9999)
        r2 = rng.randint(100, 9999)
        ans = _fmt(vin * r2 / (r1 + r2))
        return {"domain": "electronics", "task": task, "expr": f"Vin={vin}, R1={r1}, R2={r2}", "lhs": f"{vin}*{r2}/({r1}+{r2})", "rhs": ans, "answer": ans}
    if task == "rc_tau":
        r = rng.randint(1000, 50000) if ood else rng.randint(100, 999)
        c_uf = rng.randint(1, 470)
        lhs = f"{r}*{c_uf}e-6"
        ans = _fmt(r * c_uf * 1e-6)
        return {"domain": "electronics", "task": task, "expr": f"R={r} ohm, C={c_uf} uF", "lhs": lhs, "rhs": ans, "answer": ans}
    if task == "rl_tau":
        r = rng.randint(50, 999) if ood else rng.randint(1, 49)
        l_mh = rng.randint(1, 500)
        lhs = f"({l_mh}e-3)/{r}"
        ans = _fmt((l_mh * 1e-3) / r)
        return {"domain": "electronics", "task": task, "expr": f"L={l_mh} mH, R={r} ohm", "lhs": lhs, "rhs": ans, "answer": ans}
    if task == "rlc_res_freq":
        l_mh = rng.randint(10, 500) if ood else rng.randint(1, 9)
        c_uf = rng.randint(1, 200)
        lhs = f"1/(2*pi*sqrt(({l_mh}e-3)*({c_uf}e-6)))"
        ans = _fmt(1.0 / (2 * math.pi * math.sqrt(l_mh * 1e-3 * c_uf * 1e-6)))
        return {"domain": "electronics", "task": task, "expr": f"L={l_mh} mH, C={c_uf} uF", "lhs": lhs, "rhs": ans, "answer": ans}
    if task == "opamp_gain":
        rf = rng.randint(1000, 99000) if ood else rng.randint(100, 999)
        rin = rng.randint(10, 999)
        lhs = f"1 + {rf}/{rin}"
        ans = _fmt(1 + rf / rin)
        return {"domain": "electronics", "task": task, "expr": f"Rf={rf}, Rin={rin} (non-inv)", "lhs": lhs, "rhs": ans, "answer": ans}
    if task == "nyquist_rate":
        fmax = rng.randint(25000, 192000) if ood else rng.randint(100, 24000)
        return {"domain": "electronics", "task": task, "expr": f"fmax={fmax} Hz", "lhs": f"2*{fmax}", "rhs": str(2 * fmax), "answer": str(2 * fmax)}
    # snr_db
    ratio = rng.randint(1000, 100000) if ood else rng.randint(2, 999)
    lhs = f"10*log10({ratio})"
    ans = _fmt(10 * math.log10(ratio))
    return {"domain": "electronics", "task": task, "expr": f"P_sig/P_noise={ratio}", "lhs": lhs, "rhs": ans, "answer": ans}


# ── WAVE 3 GENERATORS ─────────────────────────────────────────────────────────

def _gen_code_py_c(rng: random.Random, ood: bool) -> dict[str, Any]:
    task = rng.choice(["py_affine", "py_gcd", "py_clamp", "c_gcd", "c_clamp", "c_dot"])
    if task == "py_affine":
        a = rng.randint(15, 99) if ood else rng.randint(1, 14)
        b = rng.randint(-50, 50)
        fn = f"f_{a}_{abs(b)}"
        code = f"def {fn}(x):\n    return {a}*x + ({b})\n#TEST:\nassert {fn}(2) == {a*2+b}"
        return {"domain": "code_py_c", "task": task, "expr": f"python {fn}(x) = {a}*x + {b}", "lhs": f"py_def({fn})", "rhs": code, "answer": code}
    if task == "py_gcd":
        k = rng.randint(10, 999) if ood else rng.randint(2, 9)
        code = f"import math\ndef gcd_k{k}(a, b):\n    return math.gcd(a, b)\n#TEST:\nassert gcd_k{k}({k*6}, {k*9}) == {k*3}"
        return {"domain": "code_py_c", "task": task, "expr": f"python gcd test scale {k}", "lhs": f"py_gcd({k})", "rhs": code, "answer": code}
    if task == "py_clamp":
        lo = rng.randint(-50, 0)
        hi = rng.randint(100, 500) if ood else rng.randint(10, 99)
        fn = f"clamp_{abs(lo)}_{hi}"
        code = f"def {fn}(x):\n    return max({lo}, min({hi}, x))\n#TEST:\nassert {fn}({hi+5}) == {hi} and {fn}({lo-5}) == {lo}"
        return {"domain": "code_py_c", "task": task, "expr": f"python clamp [{lo}, {hi}]", "lhs": f"py_clamp({lo},{hi})", "rhs": code, "answer": code}
    if task == "c_gcd":
        k = rng.randint(100, 999) if ood else rng.randint(1, 99)
        code = f"int gcd_{k}(int a, int b) {{ while (b != 0) {{ int t = a % b; a = b; b = t; }} return a; }}"
        return {"domain": "code_py_c", "task": task, "expr": f"C11 euclid gcd id {k}", "lhs": f"c_gcd({k})", "rhs": code, "answer": code}
    if task == "c_clamp":
        lo = rng.randint(-100, 0)
        hi = rng.randint(100, 999) if ood else rng.randint(10, 99)
        code = f"int clamp_{abs(lo)}_{hi}(int x) {{ return x < {lo} ? {lo} : (x > {hi} ? {hi} : x); }}"
        return {"domain": "code_py_c", "task": task, "expr": f"C11 clamp [{lo}, {hi}]", "lhs": f"c_clamp({lo},{hi})", "rhs": code, "answer": code}
    # c_dot
    n = rng.randint(5, 64) if ood else rng.randint(2, 4)
    code = f"double dot_{n}(const double *a, const double *b) {{ double s = 0.0; for (int i = 0; i < {n}; ++i) s += a[i]*b[i]; return s; }}"
    return {"domain": "code_py_c", "task": task, "expr": f"C11 dot product len={n}", "lhs": f"c_dot({n})", "rhs": code, "answer": code}


def _gen_graphics_3d(rng: random.Random, ood: bool) -> dict[str, Any]:
    task = rng.choice(["orbit_canvas", "pendulum_canvas", "wave_canvas"])
    size = rng.randint(600, 1024) if ood else rng.randint(300, 599)
    speed = round(rng.uniform(0.5, 4.0), 2)
    color = rng.choice(["#38bdf8", "#f472b6", "#34d399", "#fbbf24", "#a78bfa"])
    mid = size // 2
    rad = size // 4
    if task == "orbit_canvas":
        body = (
            f"const x={mid}+{rad}*Math.cos(t*{speed}),y={mid}+{rad}*Math.sin(t*{speed});"
            f"g.beginPath();g.arc(x,y,8,0,6.28);g.fill();"
        )
    elif task == "pendulum_canvas":
        body = (
            f"const a=0.7*Math.sin(t*{speed}),x={mid}+{rad}*Math.sin(a),y={rad//2}+{rad}*Math.cos(a);"
            f"g.beginPath();g.moveTo({mid},{rad//2});g.lineTo(x,y);g.stroke();"
            f"g.beginPath();g.arc(x,y,8,0,6.28);g.fill();"
        )
    else:
        body = (
            f"g.beginPath();for(let x=0;x<{size};x+=8){{"
            f"const y={mid}+{rad//2}*Math.sin(x*0.04+t*{speed});"
            f"x?g.lineTo(x,y):g.moveTo(x,y);}}g.stroke();"
        )
    html = (
        f"<!doctype html><html><canvas id=c width={size} height={size}></canvas>"
        f"<script>const g=c.getContext('2d');let t=0;g.fillStyle=g.strokeStyle='{color}';"
        f"function draw(){{g.clearRect(0,0,{size},{size});{body}"
        f"t+=.03;requestAnimationFrame(draw)}}draw()</script></html>"
    )
    return {"domain": "graphics_3d", "task": task, "expr": f"{task} size={size} speed={speed} color={color}", "lhs": f"{task}({size},{speed})", "rhs": html, "answer": html}


def _gen_mechanics_eng(rng: random.Random, ood: bool) -> dict[str, Any]:
    task = rng.choice(["torque", "gear_ratio", "beam_stress", "torsion_shear", "reynolds_num", "conduction", "otto_eff"])
    if task == "torque":
        f_n = rng.randint(200, 2000) if ood else rng.randint(5, 199)
        r_m = round(rng.uniform(0.2, 5.0), 2)
        deg = rng.randint(15, 90)
        lhs = f"{f_n}*{r_m}*sin(radians({deg}))"
        ans = _fmt(f_n * r_m * math.sin(math.radians(deg)))
        return {"domain": "mechanics_eng", "task": task, "expr": f"F={f_n} N, r={r_m} m, angle={deg} deg", "lhs": lhs, "rhs": ans, "answer": ans}
    if task == "gear_ratio":
        z_out = rng.randint(60, 240) if ood else rng.randint(12, 59)
        z_in = rng.randint(8, 40)
        lhs = f"{z_out}/{z_in}"
        ans = _fmt(z_out / z_in)
        return {"domain": "mechanics_eng", "task": task, "expr": f"z_out={z_out}, z_in={z_in}", "lhs": lhs, "rhs": ans, "answer": ans}
    if task == "beam_stress":
        m_nm = rng.randint(1000, 9999) if ood else rng.randint(50, 999)
        y_m = round(rng.uniform(0.01, 0.2), 3)
        i_m4 = round(rng.uniform(0.0001, 0.01), 4)
        lhs = f"{m_nm}*{y_m}/{i_m4}"
        ans = _fmt(m_nm * y_m / i_m4)
        return {"domain": "mechanics_eng", "task": task, "expr": f"M={m_nm}, y={y_m}, I={i_m4}", "lhs": lhs, "rhs": ans, "answer": ans}
    if task == "torsion_shear":
        t_nm = rng.randint(1000, 9000) if ood else rng.randint(50, 999)
        r_m = round(rng.uniform(0.01, 0.15), 3)
        j_m4 = round(rng.uniform(0.0001, 0.01), 4)
        lhs = f"{t_nm}*{r_m}/{j_m4}"
        ans = _fmt(t_nm * r_m / j_m4)
        return {"domain": "mechanics_eng", "task": task, "expr": f"T={t_nm}, r={r_m}, J={j_m4}", "lhs": lhs, "rhs": ans, "answer": ans}
    if task == "reynolds_num":
        rho = rng.randint(700, 1400)
        v = round(rng.uniform(1.0, 20.0) if ood else rng.uniform(0.1, 0.99), 2)
        d = round(rng.uniform(0.05, 1.0), 3)
        mu = round(rng.uniform(0.0005, 0.005), 4)
        lhs = f"({rho}*{v}*{d})/{mu}"
        ans = _fmt(rho * v * d / mu)
        return {"domain": "mechanics_eng", "task": task, "expr": f"rho={rho}, v={v}, D={d}, mu={mu}", "lhs": lhs, "rhs": ans, "answer": ans}
    if task == "conduction":
        k_val = rng.randint(10, 400)
        a_m2 = round(rng.uniform(0.5, 10.0), 2)
        dt = rng.randint(20, 400) if ood else rng.randint(5, 19)
        dx = round(rng.uniform(0.01, 0.5), 3)
        lhs = f"{k_val}*{a_m2}*{dt}/{dx}"
        ans = _fmt(k_val * a_m2 * dt / dx)
        return {"domain": "mechanics_eng", "task": task, "expr": f"k={k_val}, A={a_m2}, dT={dt}, dx={dx}", "lhs": lhs, "rhs": ans, "answer": ans}
    # otto_eff
    cr = round(rng.uniform(13.0, 22.0) if ood else rng.uniform(5.0, 12.9), 2)
    lhs = f"1 - 1/({cr}**0.4)"
    ans = _fmt(1.0 - 1.0 / (cr**0.4))
    return {"domain": "mechanics_eng", "task": task, "expr": f"compression_ratio={cr}", "lhs": lhs, "rhs": ans, "answer": ans}


def _gen_robotics_ctrl(rng: random.Random, ood: bool) -> dict[str, Any]:
    task = rng.choice(["pid_step", "rot_2d", "fk_2dof", "damping_ratio", "kalman_1d"])
    if task == "pid_step":
        kp = round(rng.uniform(5.0, 25.0) if ood else rng.uniform(0.5, 4.9), 2)
        ki = round(rng.uniform(0.1, 3.0), 2)
        kd = round(rng.uniform(0.05, 2.0), 2)
        e = round(rng.uniform(-10.0, 10.0), 2)
        ie = round(rng.uniform(-5.0, 5.0), 2)
        de = round(rng.uniform(-5.0, 5.0), 2)
        lhs = f"{kp}*{e} + {ki}*{ie} + {kd}*{de}"
        ans = _fmt(kp * e + ki * ie + kd * de)
        return {"domain": "robotics_ctrl", "task": task, "expr": f"Kp={kp}, Ki={ki}, Kd={kd}, e={e}, ie={ie}, de={de}", "lhs": lhs, "rhs": ans, "answer": ans}
    if task == "rot_2d":
        x = rng.randint(20, 150) if ood else rng.randint(-19, 19)
        y = rng.randint(-150, 150) if ood else rng.randint(-19, 19)
        deg = rng.randint(0, 359)
        a = math.radians(deg)
        rx = x * math.cos(a) - y * math.sin(a)
        ry = x * math.sin(a) + y * math.cos(a)
        ans = f"({_fmt(rx)}, {_fmt(ry)})"
        return {"domain": "robotics_ctrl", "task": task, "expr": f"({x},{y}) rot {deg} deg", "lhs": f"rot2({x}, {y}, {deg})", "rhs": ans, "answer": ans}
    if task == "fk_2dof":
        l1 = rng.randint(15, 60) if ood else rng.randint(1, 14)
        l2 = rng.randint(15, 60) if ood else rng.randint(1, 14)
        t1 = rng.randint(-180, 180)
        t2 = rng.randint(-180, 180)
        a1 = math.radians(t1)
        a2 = math.radians(t1 + t2)
        ex = l1 * math.cos(a1) + l2 * math.cos(a2)
        ey = l1 * math.sin(a1) + l2 * math.sin(a2)
        ans = f"({_fmt(ex)}, {_fmt(ey)})"
        return {"domain": "robotics_ctrl", "task": task, "expr": f"L1={l1}, L2={l2}, t1={t1}, t2={t2}", "lhs": f"fk2({l1}, {l2}, {t1}, {t2})", "rhs": ans, "answer": ans}
    if task == "damping_ratio":
        m = rng.randint(15, 120) if ood else rng.randint(1, 14)
        k = rng.randint(10, 500)
        c = rng.randint(1, 80)
        lhs = f"{c}/(2*sqrt({k}*{m}))"
        ans = _fmt(c / (2 * math.sqrt(k * m)))
        return {"domain": "robotics_ctrl", "task": task, "expr": f"m={m}, k={k}, c={c}", "lhs": lhs, "rhs": ans, "answer": ans}
    # kalman_1d
    x_pred = round(rng.uniform(50.0, 200.0) if ood else rng.uniform(0.0, 49.9), 2)
    z_meas = round(x_pred + rng.uniform(-10.0, 10.0), 2)
    kg = round(rng.uniform(0.05, 0.95), 3)
    lhs = f"{x_pred} + {kg}*({z_meas} - {x_pred})"
    ans = _fmt(x_pred + kg * (z_meas - x_pred))
    return {"domain": "robotics_ctrl", "task": task, "expr": f"x_pred={x_pred}, z={z_meas}, K={kg}", "lhs": lhs, "rhs": ans, "answer": ans}


def _gen_lean_proof(rng: random.Random, ood: bool) -> dict[str, Any]:
    task = rng.choice(["ring_sq", "ring_diff_sq", "ring_comm", "ring_dist", "ring_assoc", "ring_mul", "linarith_id", "linarith_sub"])
    lo, hi = (121, 999) if ood else (1, 120)
    a = rng.randint(lo, hi)
    b = rng.randint(lo, hi)
    c = rng.randint(lo, hi)
    if task == "ring_sq":
        lhs = f"({a}*x + {b}*y)**2 = {a*a}*x**2 + {2*a*b}*x*y + {b*b}*y**2"
        rhs = "by ring"
    elif task == "ring_diff_sq":
        lhs = f"({a}*x - {b}*y)*({a}*x + {b}*y) = {a*a}*x**2 - {b*b}*y**2"
        rhs = "by ring"
    elif task == "ring_comm":
        lhs = f"({a}*x + {b}*y + {c}*z) = ({c}*z + {b}*y + {a}*x)"
        rhs = "by ring"
    elif task == "ring_dist":
        lhs = f"{a}*({b}*x + {c}*y) = {a*b}*x + {a*c}*y"
        rhs = "by ring"
    elif task == "ring_assoc":
        lhs = f"(({a}*x + {b}*y) + {c}*z) = ({a}*x + ({b}*y + {c}*z))"
        rhs = "by ring"
    elif task == "ring_mul":
        lhs = f"({a}*x)*({b}*y + {c}) = {a*b}*x*y + {a*c}*x"
        rhs = "by ring"
    elif task == "linarith_id":
        lhs = f"{a}*x + {b}*x + {c}*x = {a + b + c}*x"
        rhs = "by linarith"
    else:
        lhs = f"{a + b}*x - {b}*x + {c} = {a}*x + {c}"
        rhs = "by linarith"
    return {"domain": "lean_proof", "task": task, "expr": lhs, "lhs": lhs, "rhs": rhs, "answer": rhs}


MODULE_GEN: dict[str, Callable[[random.Random, bool], dict[str, Any]]] = {
    "mod_002_math_adv": _gen_math_adv,
    "mod_003_logic_sat": _gen_logic_sat,
    "mod_006_physics_modern": _gen_physics_modern,
    "mod_007_space_astro": _gen_space_astro,
    "mod_008_chem": _gen_chem,
    "mod_009_bio": _gen_bio,
    "mod_010_materials_nuc": _gen_materials_nuc,
    "mod_011_cs_theory": _gen_cs_theory,
    "mod_012_electronics": _gen_electronics,
    "mod_013_code_py_c": _gen_code_py_c,
    "mod_014_graphics_3d": _gen_graphics_3d,
    "mod_015_mechanics_eng": _gen_mechanics_eng,
    "mod_016_robotics_ctrl": _gen_robotics_ctrl,
    "mod_004_lean_proof": _gen_lean_proof,
}


def generate_module_split(
    module: str,
    n_samples: int,
    seed: int = 2027,
    ood: bool = False,
    exclude_prompts: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    gen_fn = MODULE_GEN[module]
    ver_fn = VERIFY_DISPATCH[module]
    excluded = exclude_prompts or set()
    seen: set[str] = set()
    recs: list[dict[str, Any]] = []
    rejected = 0
    attempts = 0
    max_attempts = max(n_samples * 12, 400)

    while len(recs) < n_samples and attempts < max_attempts:
        attempts += 1
        raw = gen_fn(rng, ood)
        prompt = f"<Q> [{raw['domain']}] {raw['task']}: {raw['expr']} "
        if prompt in excluded or prompt in seen:
            continue
        v = ver_fn(raw["lhs"], raw["rhs"], raw["task"])
        if not v["valid"]:
            rejected += 1
            continue
        if raw["domain"] in {"code_py_c", "graphics_3d"}:
            # Avoid duplicating full code/HTML payload in both rhs and <ANS>
            target = f"<STEP> lhs={raw['lhs']} ; rhs=plan_ok <CHECK> <OK> <ANS> {raw['answer']}"
        else:
            target = f"<STEP> lhs={raw['lhs']} ; rhs={raw['rhs']} <CHECK> <OK> <ANS> {raw['answer']}"
        seen.add(prompt)
        recs.append({
            "module": module,
            "domain": raw["domain"],
            "task": raw["task"],
            "prompt": prompt,
            "target": target,
            "answer": raw["answer"],
            "lhs": raw["lhs"],
            "rhs": raw["rhs"],
            "ood": ood,
            "verified": True,
        })

    return recs, {
        "module": module,
        "n": len(recs),
        "seed": seed,
        "ood": ood,
        "rejected": rejected,
        "attempts": attempts,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def generate_module_dataset(
    module: str,
    out_dir: Path | str,
    n_train: int = 2000,
    n_test_id: int = 200,
    n_test_ood: int = 200,
    seed: int = 2027,
) -> dict[str, Any]:
    tok = UniversalSymbolicTokenizer()
    out = Path(out_dir)
    tr, tr_s = generate_module_split(module, n_train, seed=seed, ood=False)
    tr_p = {r["prompt"] for r in tr}
    tid, tid_s = generate_module_split(module, n_test_id, seed=seed + 3001, ood=False, exclude_prompts=tr_p)
    tid_p = {r["prompt"] for r in tid}
    tood, tood_s = generate_module_split(module, n_test_ood, seed=seed + 7777, ood=True, exclude_prompts=tr_p | tid_p)
    tood_p = {r["prompt"] for r in tood}

    write_jsonl(tr, out / "train.jsonl")
    write_jsonl(tid, out / "test_id.jsonl")
    write_jsonl(tood, out / "test_ood.jsonl")
    rep = {
        "module": module,
        "shared_tokenizer_hash": tok.vocab_hash,
        "train": tr_s,
        "test_id_unseen": tid_s,
        "test_ood": tood_s,
        "overlap_train_id": len(tr_p & tid_p),
        "overlap_train_ood": len(tr_p & tood_p),
        "overlap_id_ood": len(tid_p & tood_p),
    }
    (out / "data_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", choices=list(MODULE_GEN), help="Single module to generate")
    ap.add_argument("--wave", choices=["1", "2", "3", "all"], help="Generate an entire wave")
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--test-id", type=int, default=200)
    ap.add_argument("--test-ood", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", default="sovereign/artifacts/v3_data")
    args = ap.parse_args()

    if args.module:
        mods = [args.module]
    elif args.wave == "all":
        mods = list(WAVE_MODULES[1]) + list(WAVE_MODULES[2]) + list(WAVE_MODULES[3])
    elif args.wave:
        mods = list(WAVE_MODULES[int(args.wave)])
    else:
        ap.error("Specify either --module or --wave")

    base_out = Path(args.out)
    reports = []
    for idx, m in enumerate(mods):
        m_out = base_out / m if len(mods) > 1 else base_out
        reports.append(generate_module_dataset(m, m_out, args.train, args.test_id, args.test_ood, args.seed + idx * 101))
    print(json.dumps(reports if len(reports) > 1 else reports[0], indent=2))


if __name__ == "__main__":
    main()
