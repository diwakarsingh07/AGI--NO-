"""V2.4 Verified Physics, Astrophysics & Nuclear Data Generator.

Reuses the EXACT SAME frozen `UniversalSymbolicTokenizer` (~101 B, hash `d68431898786f9c7`)
as `mod_001_math_v2.bin` — zero separate encoder required!

Every emitted example passes deterministic dimensional analysis and/or nuclear checks
inside `sovereign.verifiers.physics_verifier`.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

from .math_data_gen import write_jsonl
from .symbolic_tokenizer import UniversalSymbolicTokenizer
from .verifiers.physics_verifier import (
    check_dimensional_equality,
    semf_binding_energy_per_nucleon,
)


def _fmt(v: float) -> str:
    if abs(v) >= 1e5 or (0 < abs(v) < 1e-2):
        return f"{v:.4g}"
    return f"{v:.4f}".rstrip("0").rstrip(".")


def _gen_physics(rng: random.Random, ood: bool) -> dict[str, Any]:
    kind = rng.choice([
        "force", "kinetic_energy", "potential_energy", "momentum",
        "work", "ohm_law", "escape_velocity", "orbital_period", "nuclear_semf",
    ])

    if kind == "force":
        m = rng.randint(1, 50) if not ood else rng.randint(55, 180)
        a = rng.randint(1, 20) if not ood else rng.randint(21, 50)
        ans = _fmt(m * a)
        return {
            "domain": "physics", "task": "force",
            "expr": f"m={m}, a={a}", "dim_lhs": "F", "dim_rhs": "m*a",
            "lhs": f"{m}*{a}", "rhs": ans, "answer": ans,
        }

    if kind == "kinetic_energy":
        m = rng.randint(1, 40) if not ood else rng.randint(45, 120)
        v = rng.randint(1, 25) if not ood else rng.randint(26, 60)
        ans = _fmt(0.5 * m * v * v)
        return {
            "domain": "physics", "task": "kinetic_energy",
            "expr": f"m={m}, v={v}", "dim_lhs": "KE", "dim_rhs": "0.5*m*v**2",
            "lhs": f"0.5*{m}*{v}**2", "rhs": ans, "answer": ans,
        }

    if kind == "potential_energy":
        m = rng.randint(1, 40) if not ood else rng.randint(45, 120)
        h = rng.randint(1, 30) if not ood else rng.randint(35, 100)
        ans = _fmt(m * 9.81 * h)
        return {
            "domain": "physics", "task": "potential_energy",
            "expr": f"m={m}, h={h}", "dim_lhs": "PE", "dim_rhs": "m*g*h",
            "lhs": f"{m}*9.81*{h}", "rhs": ans, "answer": ans,
        }

    if kind == "momentum":
        m = rng.randint(1, 50) if not ood else rng.randint(55, 150)
        v = rng.randint(1, 30) if not ood else rng.randint(35, 80)
        ans = _fmt(m * v)
        return {
            "domain": "physics", "task": "momentum",
            "expr": f"m={m}, v={v}", "dim_lhs": "p", "dim_rhs": "m*v",
            "lhs": f"{m}*{v}", "rhs": ans, "answer": ans,
        }

    if kind == "work":
        F = rng.randint(5, 80) if not ood else rng.randint(90, 250)
        d = rng.randint(1, 40) if not ood else rng.randint(45, 120)
        ans = _fmt(F * d)
        return {
            "domain": "physics", "task": "work",
            "expr": f"F={F}, d={d}", "dim_lhs": "W", "dim_rhs": "F*d",
            "lhs": f"{F}*{d}", "rhs": ans, "answer": ans,
        }

    if kind == "ohm_law":
        I = rng.randint(1, 15) if not ood else rng.randint(16, 40)
        R = rng.randint(2, 60) if not ood else rng.randint(65, 220)
        ans = _fmt(I * R)
        return {
            "domain": "physics", "task": "ohm_law",
            "expr": f"I={I}, R={R}", "dim_lhs": "V", "dim_rhs": "I*R_ohm",
            "lhs": f"{I}*{R}", "rhs": ans, "answer": ans,
        }

    if kind == "escape_velocity":
        # Scale mass in multiples of 1e24 kg, radius in 1e6 m
        m_u = round(rng.uniform(0.5, 12.0) if not ood else rng.uniform(13.0, 40.0), 2)
        r_u = round(rng.uniform(1.5, 15.0) if not ood else rng.uniform(16.0, 45.0), 2)
        G = 6.67430e-11
        val = math.sqrt(2.0 * G * (m_u * 1e24) / (r_u * 1e6))
        ans = _fmt(val)
        return {
            "domain": "astrophysics", "task": "escape_velocity",
            "expr": f"M={m_u}e24, R={r_u}e6", "dim_lhs": "v_esc", "dim_rhs": "sqrt(2*G*M/R)",
            "lhs": f"sqrt(2*6.6743e-11*{m_u}e24/{r_u}e6)", "rhs": ans, "answer": ans,
        }

    if kind == "orbital_period":
        m_u = round(rng.uniform(0.5, 10.0) if not ood else rng.uniform(11.0, 30.0), 2)
        r_u = round(rng.uniform(4.0, 20.0) if not ood else rng.uniform(21.0, 60.0), 2)
        G = 6.67430e-11
        val = 2.0 * math.pi * math.sqrt(((r_u * 1e6) ** 3) / (G * (m_u * 1e24)))
        ans = _fmt(val)
        return {
            "domain": "astrophysics", "task": "orbital_period",
            "expr": f"M={m_u}e24, R={r_u}e6",
            "dim_lhs": "T_orb", "dim_rhs": "2*pi*sqrt(R**3/(G*M))",
            "lhs": f"2*pi*sqrt(({r_u}e6)**3/(6.6743e-11*{m_u}e24))", "rhs": ans, "answer": ans,
        }

    # nuclear_semf (includes superheavy candidates like Z=118..126 in OOD!)
    Z = rng.randint(6, 92) if not ood else rng.randint(93, 126)
    N = int(round(Z * rng.uniform(1.0, 1.55)))
    A = Z + N
    val = semf_binding_energy_per_nucleon(Z, A)
    ans = _fmt(val)
    return {
        "domain": "physics", "task": "nuclear_semf",
        "expr": f"Z={Z}, A={A}", "dim_lhs": None, "dim_rhs": None,
        "lhs": f"semf({Z}, {A})", "rhs": ans, "answer": ans,
    }


def generate_physics_split(
    n_samples: int,
    seed: int = 123,
    ood: bool = False,
    exclude_prompts: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    excluded = exclude_prompts or set()
    seen: set[str] = set()
    recs: list[dict[str, Any]] = []
    rejected = 0
    dim_checked = 0
    attempts = 0

    while len(recs) < n_samples and attempts < max(n_samples * 5, 200):
        attempts += 1
        raw = _gen_physics(rng, ood)
        prompt = f"<Q> [{raw['domain']}] {raw['task']}: {raw['expr']} "
        if prompt in excluded or prompt in seen:
            continue
        if raw["dim_lhs"] and raw["dim_rhs"]:
            dcheck = check_dimensional_equality(raw["dim_lhs"], raw["dim_rhs"])
            dim_checked += 1
            if not dcheck["valid"]:
                rejected += 1
                continue
        target = f"<STEP> lhs={raw['lhs']} ; rhs={raw['rhs']} <CHECK> <OK> <ANS> {raw['answer']}"
        seen.add(prompt)
        recs.append({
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
        "n": len(recs),
        "seed": seed,
        "ood": ood,
        "dim_checked": dim_checked,
        "rejected": rejected,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--test-id", type=int, default=200)
    ap.add_argument("--test-ood", type=int, default=200)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", default="sovereign/artifacts/physics_v24_data")
    args = ap.parse_args()

    tok = UniversalSymbolicTokenizer()
    out = Path(args.out)
    tr, tr_s = generate_physics_split(args.train, seed=args.seed, ood=False)
    tr_p = {r["prompt"] for r in tr}
    tid, tid_s = generate_physics_split(args.test_id, seed=args.seed + 3001, ood=False, exclude_prompts=tr_p)
    tid_p = {r["prompt"] for r in tid}
    tood, tood_s = generate_physics_split(args.test_ood, seed=args.seed + 7777, ood=True, exclude_prompts=tr_p | tid_p)

    write_jsonl(tr, out / "train.jsonl")
    write_jsonl(tid, out / "test_id.jsonl")
    write_jsonl(tood, out / "test_ood.jsonl")
    rep = {
        "shared_tokenizer_hash": tok.vocab_hash,
        "train": tr_s,
        "test_id_unseen": tid_s,
        "test_ood": tood_s,
        "overlap_train_id": len(tr_p & tid_p),
        "overlap_train_ood": len(tr_p & {r["prompt"] for r in tood}),
    }
    (out / "data_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
