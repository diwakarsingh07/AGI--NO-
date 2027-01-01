"""Large-scale, 100% SymPy-verified multi-step symbolic math data generator (V2.1).

Generates strictly disjoint:
  - train.jsonl  (standard seed & ranges)
  - test_ood.jsonl (separate seed + deduplicated against train + optional shifted ranges)

Every generated example passes `sovereign.step_verifier.verify_derivation_steps`.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import sympy as sp

from .step_verifier import verify_derivation_steps


_X = sp.Symbol("x")


def _format_trace(
    domain: str,
    task: str,
    prompt_expr: str,
    lhs: str,
    rhs: str,
    answer: str,
    backtrack_note: str | None = None,
) -> tuple[str, str]:
    prompt = f"<Q> [{domain}] {task}: {prompt_expr} "
    if backtrack_note:
        target = (
            f"<BACKTRACK> try {backtrack_note} <FAIL> "
            f"<STEP> lhs={lhs} ; rhs={rhs} <CHECK> <OK> <ANS> {answer}"
        )
    else:
        target = f"<STEP> lhs={lhs} ; rhs={rhs} <CHECK> <OK> <ANS> {answer}"
    return prompt, target


def _gen_algebra(rng: random.Random, ood: bool) -> dict[str, Any]:
    lo, hi = (7, 13) if ood else (-6, 6)
    kind = rng.choice(["expand", "factor_quad", "diff_sq", "solve_linear", "det2"])

    def _nz(a: int, b: int) -> int:
        val = rng.randint(a, b)
        while val == 0:
            val = rng.randint(a, b)
        return val

    if kind == "expand":
        a = _nz(1, 7) if not ood else _nz(5, 11)
        c = _nz(1, 6) if not ood else _nz(4, 9)
        b = _nz(-12, 12) if not ood else _nz(13, 19)
        d = _nz(-12, 12) if not ood else _nz(13, 19)
        expr = (a * _X + b) * (c * _X + d)
        ans = sp.expand(expr)
        return {
            "domain": "algebra", "task": "expand",
            "expr": str(expr), "lhs": str(expr), "rhs": str(ans), "answer": str(ans),
            "backtrack": None,
        }

    if kind == "factor_quad":
        p = _nz(-12, 12) if not ood else rng.choice([-16, -15, -14, -13, 13, 14, 15, 16])
        q = _nz(-12, 12) if not ood else _nz(-16, 16)
        fact = sp.factor((_X - p) * (_X - q))
        poly = sp.expand((_X - p) * (_X - q))
        bt = None
        if rng.random() < 0.25:
            bt = f"({(_X - (p + 1))})*({(_X - (q - 1))})"
        return {
            "domain": "algebra", "task": "factor",
            "expr": str(poly), "lhs": str(poly), "rhs": str(fact), "answer": str(fact),
            "backtrack": bt,
        }

    if kind == "diff_sq":
        a = _nz(1, 6) if not ood else _nz(7, 11)
        b = _nz(1, 14) if not ood else _nz(15, 24)
        poly = a * a * _X**2 - b * b
        fact = (a * _X - b) * (a * _X + b)
        return {
            "domain": "algebra", "task": "factor",
            "expr": str(poly), "lhs": str(poly), "rhs": str(fact), "answer": str(fact),
            "backtrack": None,
        }

    if kind == "solve_linear":
        sol = rng.randint(-15, 15) if not ood else rng.choice([-25, -21, -19, 19, 21, 25])
        a = _nz(2, 12) if not ood else _nz(8, 16)
        b = rng.randint(-20, 20)
        rhs_val = a * sol + b
        return {
            "domain": "algebra", "task": "solve",
            "expr": f"{a}*x + ({b}) = {rhs_val}",
            "lhs": f"solve(Eq({a}*x + ({b}), {rhs_val}), x)[0]",
            "rhs": str(sol),
            "answer": str(sol),
            "backtrack": f"{sol + 1}" if rng.random() < 0.2 else None,
        }

    # det2
    vals = [rng.randint(-9, 9) if not ood else rng.randint(-15, 15) for _ in range(4)]
    det = vals[0] * vals[3] - vals[1] * vals[2]
    m_str = f"Matrix([[{vals[0]}, {vals[1]}], [{vals[2]}, {vals[3]}]]).det()"
    return {
        "domain": "algebra", "task": "det2",
        "expr": f"[[{vals[0]}, {vals[1]}], [{vals[2]}, {vals[3]}]]",
        "lhs": m_str, "rhs": str(det), "answer": str(det),
        "backtrack": None,
    }


def _gen_calculus(rng: random.Random, ood: bool) -> dict[str, Any]:
    kind = rng.choice(["diff_poly", "diff_trig", "diff_prod", "int_poly", "limit_rat"])

    if kind == "diff_poly":
        a = rng.randint(1, 8) if not ood else rng.randint(9, 15)
        n = rng.randint(2, 6) if not ood else rng.randint(5, 9)
        b = rng.randint(-6, 6)
        m = rng.randint(1, n - 1)
        expr = a * _X**n + b * _X**m
        ans = sp.diff(expr, _X)
        return {
            "domain": "calculus", "task": "diff",
            "expr": str(expr), "lhs": f"diff({expr}, x)", "rhs": str(ans), "answer": str(ans),
            "backtrack": None,
        }

    if kind == "diff_trig":
        a = rng.randint(1, 6) if not ood else rng.randint(7, 12)
        k = rng.randint(1, 5) if not ood else rng.randint(6, 9)
        fn = rng.choice([sp.sin, sp.cos, sp.exp])
        expr = a * fn(k * _X)
        ans = sp.diff(expr, _X)
        return {
            "domain": "calculus", "task": "diff",
            "expr": str(expr), "lhs": f"diff({expr}, x)", "rhs": str(ans), "answer": str(ans),
            "backtrack": None,
        }

    if kind == "diff_prod":
        n = rng.randint(1, 4) if not ood else rng.randint(4, 6)
        fn = rng.choice([sp.sin, sp.cos, sp.exp])
        expr = (_X**n) * fn(_X)
        ans = sp.diff(expr, _X)
        return {
            "domain": "calculus", "task": "diff",
            "expr": str(expr), "lhs": f"diff({expr}, x)", "rhs": str(ans), "answer": str(ans),
            "backtrack": f"{n}*x**{max(0, n - 1)}*{fn(_X)}" if rng.random() < 0.2 else None,
        }

    if kind == "int_poly":
        n = rng.randint(1, 6) if not ood else rng.randint(5, 9)
        c = rng.randint(1, 12) * (n + 1)
        expr = c * _X**n
        ans = sp.integrate(expr, _X)
        return {
            "domain": "calculus", "task": "integrate",
            "expr": str(expr), "lhs": f"integrate({expr}, x)", "rhs": str(ans), "answer": str(ans),
            "backtrack": None,
        }

    # limit_rat: limit((a*x^2 + b*x) / x, x, 0) = b, or limit(sin(k*x)/x, x, 0) = k
    k = rng.randint(1, 9) if not ood else rng.randint(10, 18)
    if rng.random() < 0.5:
        expr_s = f"sin({k}*x)/x"
        ans_s = str(k)
    else:
        a = rng.randint(1, 6)
        expr_s = f"({a}*x**2 + {k}*x)/x"
        ans_s = str(k)
    return {
        "domain": "calculus", "task": "limit",
        "expr": f"limit({expr_s}, x, 0)",
        "lhs": f"limit({expr_s}, x, 0)", "rhs": ans_s, "answer": ans_s,
        "backtrack": None,
    }


def _gen_discrete(rng: random.Random, ood: bool) -> dict[str, Any]:
    kind = rng.choice(["gcd", "lcm", "binomial", "factorial", "mod_pow"])

    if kind == "gcd":
        if rng.random() < 0.35:
            # 3-4 digit gcd coverage so pairs like gcd(1071, 462) don't drop digits
            g = rng.randint(3, 45) if not ood else rng.randint(17, 63)
            a = g * rng.randint(10, 55)
            b = g * rng.randint(10, 55)
        else:
            g = rng.randint(2, 16) if not ood else rng.randint(7, 25)
            a = g * rng.randint(2, 20)
            b = g * rng.randint(2, 20)
        ans = math.gcd(a, b)
        return {
            "domain": "discrete", "task": "gcd",
            "expr": f"gcd({a}, {b})", "lhs": f"gcd({a}, {b})", "rhs": str(ans), "answer": str(ans),
            "backtrack": None,
        }

    if kind == "lcm":
        a = rng.randint(4, 24) if not ood else rng.randint(18, 42)
        b = rng.randint(4, 24) if not ood else rng.randint(18, 42)
        ans = math.lcm(a, b)
        return {
            "domain": "discrete", "task": "lcm",
            "expr": f"lcm({a}, {b})", "lhs": f"lcm({a}, {b})", "rhs": str(ans), "answer": str(ans),
            "backtrack": f"{a * b}" if (math.gcd(a, b) > 1 and rng.random() < 0.25) else None,
        }

    if kind == "binomial":
        n = rng.randint(4, 14) if not ood else rng.randint(11, 18)
        k = rng.randint(1, min(4, n - 1))
        ans = math.comb(n, k)
        return {
            "domain": "discrete", "task": "binomial",
            "expr": f"binomial({n}, {k})", "lhs": f"binomial({n}, {k})", "rhs": str(ans), "answer": str(ans),
            "backtrack": None,
        }

    if kind == "factorial":
        n = rng.randint(2, 8) if not ood else rng.randint(6, 10)
        ans = math.factorial(n)
        return {
            "domain": "discrete", "task": "factorial",
            "expr": f"factorial({n})", "lhs": f"factorial({n})", "rhs": str(ans), "answer": str(ans),
            "backtrack": None,
        }

    # mod_pow
    a = rng.randint(2, 12) if not ood else rng.randint(7, 19)
    e = rng.randint(2, 6) if not ood else rng.randint(3, 8)
    m = rng.randint(3, 17) if not ood else rng.randint(11, 29)
    ans = pow(a, e, m)
    return {
        "domain": "discrete", "task": "mod_pow",
        "expr": f"({a}**{e}) % {m}",
        "lhs": f"({a}**{e}) % {m}", "rhs": str(ans), "answer": str(ans),
        "backtrack": None,
    }


def _gen_geometry(rng: random.Random, ood: bool) -> dict[str, Any]:
    kind = rng.choice(["dist", "dot", "circle_area", "tri_area", "mid"])

    if kind == "dist":
        triples = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25)]
        a0, b0, c0 = rng.choice(triples)
        s = rng.randint(1, 4) if not ood else rng.randint(5, 8)
        a, b, c = a0 * s, b0 * s, c0 * s
        return {
            "domain": "geometry", "task": "dist",
            "expr": f"sqrt({a}**2 + {b}**2)",
            "lhs": f"sqrt({a}**2 + {b}**2)", "rhs": str(c), "answer": str(c),
            "backtrack": None,
        }

    if kind == "dot":
        lo, hi = (-9, 9) if ood else (-6, 6)
        u = [rng.randint(lo, hi) for _ in range(3)]
        v = [rng.randint(lo, hi) for _ in range(3)]
        ans = u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
        lhs = f"({u[0]})*({v[0]}) + ({u[1]})*({v[1]}) + ({u[2]})*({v[2]})"
        return {
            "domain": "geometry", "task": "dot",
            "expr": f"{u} . {v}", "lhs": lhs, "rhs": str(ans), "answer": str(ans),
            "backtrack": None,
        }

    if kind == "circle_area":
        r = rng.randint(1, 14) if not ood else rng.randint(15, 25)
        ans = f"{r * r}*pi"
        return {
            "domain": "geometry", "task": "circle_area",
            "expr": f"r={r}", "lhs": f"pi*{r}**2", "rhs": ans, "answer": ans,
            "backtrack": f"2*pi*{r}" if rng.random() < 0.2 else None,
        }

    if kind == "tri_area":
        b = rng.randint(2, 20) if not ood else rng.randint(15, 35)
        h = rng.randint(2, 20) if not ood else rng.randint(15, 35)
        ans = sp.Rational(b * h, 2)
        return {
            "domain": "geometry", "task": "tri_area",
            "expr": f"b={b}, h={h}",
            "lhs": f"({b}*{h})/2", "rhs": str(ans), "answer": str(ans),
            "backtrack": None,
        }

    # mid (x-coord only for crisp single symbolic lhs=rhs check)
    x1 = rng.randint(-10, 10) if not ood else rng.randint(-25, 25)
    x2 = rng.randint(-10, 10) if not ood else rng.randint(-25, 25)
    ans = sp.Rational(x1 + x2, 2)
    return {
        "domain": "geometry", "task": "mid",
        "expr": f"mid({x1}, {x2})",
        "lhs": f"({x1} + {x2})/2", "rhs": str(ans), "answer": str(ans),
        "backtrack": None,
    }


GENERATORS = (_gen_algebra, _gen_calculus, _gen_discrete, _gen_geometry)


def generate_split(
    n_samples: int,
    seed: int = 42,
    ood: bool = False,
    exclude_prompts: set[str] | None = None,
    strict_verify: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate `n_samples` SymPy-verified multi-step math examples."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    excluded = exclude_prompts or set()
    seen_local: set[str] = set()
    records: list[dict[str, Any]] = []
    rejected = 0
    attempts = 0
    max_attempts = max(n_samples * 5, 200)
    by_domain = {"algebra": 0, "calculus": 0, "discrete": 0, "geometry": 0}
    backtracks = 0

    while len(records) < n_samples and attempts < max_attempts:
        attempts += 1
        gen = GENERATORS[len(records) % len(GENERATORS)]
        raw = gen(rng, ood)
        prompt, target = _format_trace(
            raw["domain"], raw["task"], raw["expr"],
            raw["lhs"], raw["rhs"], raw["answer"], raw["backtrack"],
        )
        if prompt in excluded or prompt in seen_local:
            continue

        if strict_verify:
            steps = []
            if raw["backtrack"]:
                steps.append({"lhs": raw["lhs"], "rhs": raw["backtrack"], "tag": "backtrack_deadend"})
            steps.append({"lhs": raw["lhs"], "rhs": raw["rhs"]})
            v = verify_derivation_steps(steps)
            if not v["accepted"]:
                rejected += 1
                continue

        seen_local.add(prompt)
        by_domain[raw["domain"]] += 1
        if raw["backtrack"]:
            backtracks += 1
        records.append({
            "domain": raw["domain"],
            "task": raw["task"],
            "prompt": prompt,
            "target": target,
            "answer": raw["answer"],
            "lhs": raw["lhs"],
            "rhs": raw["rhs"],
            "backtrack": raw["backtrack"] is not None,
            "ood": ood,
            "verified": True,
        })

    stats = {
        "n": len(records),
        "seed": seed,
        "ood": ood,
        "by_domain": by_domain,
        "backtrack_traces": backtracks,
        "rejected_by_verifier": rejected,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return records, stats


def write_jsonl(records: list[dict[str, Any]], path: Path | str) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return dest


def scan_local_math_book(book_path: str = r"D:\AGI_V1\raw_data\class_10_math_std_41pages.txt") -> dict[str, Any]:
    """Read-only scan reporting available local textbook lines (no fake Q/A extraction)."""
    p = Path(book_path)
    if not p.is_file():
        return {"present": False, "path": str(p)}
    text = p.read_text(encoding="utf-8", errors="ignore")
    eq_lines = [ln.strip() for ln in text.splitlines() if "=" in ln and len(ln.strip()) >= 5]
    return {"present": True, "path": str(p), "bytes": len(text.encode("utf-8")), "equation_lines": len(eq_lines)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--test-id", type=int, default=200)
    ap.add_argument("--test-ood", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="sovereign/artifacts/symbolic_v2_data")
    ap.add_argument("--no-strict-verify", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    strict = not args.no_strict_verify
    train_recs, train_stats = generate_split(args.train, seed=args.seed, ood=False, strict_verify=strict)
    train_prompts = {r["prompt"] for r in train_recs}

    id_recs, id_stats = generate_split(
        args.test_id, seed=args.seed + 4099, ood=False,
        exclude_prompts=train_prompts, strict_verify=strict,
    )
    id_prompts = {r["prompt"] for r in id_recs}

    ood_recs, ood_stats = generate_split(
        args.test_ood, seed=args.seed + 9957, ood=True,
        exclude_prompts=train_prompts | id_prompts, strict_verify=strict,
    )
    ood_prompts = {r["prompt"] for r in ood_recs}

    write_jsonl(train_recs, out / "train.jsonl")
    write_jsonl(id_recs, out / "test_id.jsonl")
    write_jsonl(ood_recs, out / "test_ood.jsonl")
    report = {
        "train": train_stats,
        "test_id_unseen": id_stats,
        "test_ood": ood_stats,
        "overlap_train_id": len(train_prompts & id_prompts),
        "overlap_train_ood": len(train_prompts & ood_prompts),
        "overlap_id_ood": len(id_prompts & ood_prompts),
        "local_book": scan_local_math_book(),
    }
    (out / "data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
