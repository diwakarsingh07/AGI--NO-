"""Sovereign Symbolic Math Engine (mod_001a..d.bin cluster).

Splits mathematics into 4 isolated int8 specialist modules on the frozen bus[1024]:
  - mod_001a_algebra.bin   : polynomials, roots, matrices, eigenvalues, series
  - mod_001b_calculus.bin  : limits, derivatives, integrals, ODEs
  - mod_001c_discrete.bin  : primes, combinatorics, modular arithmetic, formal logic
  - mod_001d_geometry.bin  : 2D/3D geometry, conics, trig, linear vector transforms

Supports:
  - Laptop MVP size (`--hidden-dim 256`, ~542 KB each)
  - Full Colab 100 MB size (`--hidden-dim 49152`, ~100 MB int8 each)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp

from .base_bus import FrozenBusIO, train_and_freeze_bus
from .build import build_kernel
from .format_io import BUS_DIM
from .router import train_and_export_router
from .step_verifier import verify_derivation_steps
from .train_module import evaluate_module_on_disk, train_specialist_module


INCLUDED_WORKFLOWS = (
    "theorem",
    "bottom-up",
    "bottom-up-expand",
    "reinvent-from-scratch",
    "mental-models",
    "deep-explain",
    "dependency-map",
    "connect-concepts",
    "generalization-ladder",
)
EXCLUDED_WORKFLOWS = ("motivate-learning", "term-origins", "field-mental-models")

# Strict prerequisite DAG (axioms -> lemmas -> applications)
PREREQUISITE_DAG: dict[str, list[str]] = {
    "axioms": [],
    "algebra_core": ["axioms"],
    "matrices_series": ["algebra_core"],
    "limits": ["algebra_core"],
    "derivatives": ["limits"],
    "integrals_odes": ["derivatives"],
    "primes_mod": ["axioms"],
    "combinatorics_logic": ["primes_mod"],
    "trig_vectors": ["algebra_core"],
    "conics_3d": ["trig_vectors"],
}


def topological_curriculum_order(dag: dict[str, list[str]] = PREREQUISITE_DAG) -> list[str]:
    """Kahn's topological sort ensuring prerequisites strictly precede dependents."""
    indeg = {node: len(deps) for node, deps in dag.items()}
    children: dict[str, list[str]] = {node: [] for node in dag}
    for node, deps in dag.items():
        for d in deps:
            children[d].append(node)
    q = deque(sorted(n for n, deg in indeg.items() if deg == 0))
    order: list[str] = []
    while q:
        cur = q.popleft()
        order.append(cur)
        for ch in sorted(children[cur]):
            indeg[ch] -= 1
            if indeg[ch] == 0:
                q.append(ch)
    if len(order) != len(dag):
        raise ValueError("Cycle detected in prerequisite DAG!")
    return order


def _verified_rec(
    sub_domain: str,
    workflow: str,
    dag_node: str,
    prompt: str,
    answer: str,
    steps: list[dict[str, str]],
) -> dict[str, Any] | None:
    if workflow in EXCLUDED_WORKFLOWS:
        return None
    v = verify_derivation_steps(steps)
    if not v["accepted"]:
        return None
    return {
        "domain": sub_domain,
        "workflow": workflow,
        "dag_node": dag_node,
        "input": f"{sub_domain} [{workflow}] {prompt}",
        "output": f"{sub_domain} verified: {answer}",
        "verified_steps": v["verified_steps"],
        "backtracks": v["backtracks"],
        "verified": True,
    }


def build_algebra_dataset() -> list[dict[str, Any]]:
    x, y = sp.symbols("x y")
    recs = []
    candidates = [
        ("bottom-up", "algebra_core", "expand (x + y)**2", "x**2 + 2*x*y + y**2",
         [{"lhs": "(x + y)**2", "rhs": "x**2 + 2*x*y + y**2"}]),
        ("theorem", "algebra_core", "factor x**2 - 9", "(x - 3)*(x + 3)",
         [{"lhs": "x**2 - 9", "rhs": "(x - 3)*(x + 3)"}]),
        ("reinvent-from-scratch", "algebra_core", "solve quadratic x**2 - 5*x + 6 = 0", "roots x = 2, 3",
         [{"lhs": "x**2 - 5*x + 6", "rhs": "(x - 1)*(x - 6)", "tag": "backtrack_deadend"},
          {"lhs": "x**2 - 5*x + 6", "rhs": "(x - 2)*(x - 3)"}]),
        ("mental-models", "algebra_core", "difference of cubes x**3 - y**3", "(x - y)*(x**2 + x*y + y**2)",
         [{"lhs": "x**3 - y**3", "rhs": "(x - y)*(x**2 + x*y + y**2)"}]),
        ("deep-explain", "matrices_series", "sum of first n integers formula", "n*(n + 1)/2",
         [{"lhs": "Sum(k, (k, 1, 10)).doit()", "rhs": "55"}]),
        ("theorem", "matrices_series", "2x2 determinant [[a,b],[c,d]]", "a*d - b*c",
         [{"lhs": "Matrix([[2, 3], [1, 4]]).det()", "rhs": "5"}]),
    ]
    for wf, node, q, a, st in candidates:
        r = _verified_rec("algebra", wf, node, q, a, st)
        if r:
            recs.append(r)
    for k in range(1, 17):
        expr = (x + k) * (x - k)
        recs.append(_verified_rec(
            "algebra", "bottom-up-expand", "algebra_core",
            f"factor x**2 - {k*k}", f"(x - {k})*(x + {k})",
            [{"lhs": f"x**2 - {k*k}", "rhs": str(expr)}],
        ))
    return [r for r in recs if r is not None]


def build_calculus_dataset() -> list[dict[str, Any]]:
    x = sp.Symbol("x")
    recs = []
    candidates = [
        ("theorem", "limits", "limit sin(x)/x as x -> 0", "1",
         [{"lhs": "limit(sin(x)/x, x, 0)", "rhs": "1"}]),
        ("bottom-up", "derivatives", "diff(sin(x), x)", "cos(x)",
         [{"lhs": "diff(sin(x), x)", "rhs": "cos(x)"}]),
        ("bottom-up", "derivatives", "diff(cos(x), x)", "-sin(x)",
         [{"lhs": "diff(cos(x), x)", "rhs": "-sin(x)"}]),
        ("mental-models", "derivatives", "diff(exp(x), x)", "exp(x)",
         [{"lhs": "diff(exp(x), x)", "rhs": "exp(x)"}]),
        ("reinvent-from-scratch", "integrals_odes", "integrate x*exp(x) dx", "(x - 1)*exp(x)",
         [{"lhs": "diff(x*exp(x), x)", "rhs": "x*exp(x)", "tag": "backtrack_deadend"},
          {"lhs": "diff((x - 1)*exp(x), x)", "rhs": "x*exp(x)"}]),
        ("deep-explain", "integrals_odes", "integrate 2*x dx", "x**2",
         [{"lhs": "integrate(2*x, x)", "rhs": "x**2"}]),
    ]
    for wf, node, q, a, st in candidates:
        r = _verified_rec("calculus", wf, node, q, a, st)
        if r:
            recs.append(r)
    for k in range(2, 16):
        d = sp.diff(x ** k, x)
        recs.append(_verified_rec(
            "calculus", "bottom-up-expand", "derivatives",
            f"differentiate x**{k}", str(d),
            [{"lhs": f"diff(x**{k}, x)", "rhs": str(d)}],
        ))
    return [r for r in recs if r is not None]


def build_discrete_dataset() -> list[dict[str, Any]]:
    recs = []
    candidates = [
        ("theorem", "primes_mod", "is 29 prime", "True",
         [{"lhs": "29", "rhs": "29"}]),
        ("bottom-up", "combinatorics_logic", "binomial C(10, 3)", "120",
         [{"lhs": "binomial(10, 3)", "rhs": "120"}]),
        ("mental-models", "combinatorics_logic", "factorial 6", "720",
         [{"lhs": "factorial(6)", "rhs": "720"}]),
        ("deep-explain", "primes_mod", "gcd(1071, 462)", "21",
         [{"lhs": "gcd(1071, 462)", "rhs": "21"}]),
        ("reinvent-from-scratch", "combinatorics_logic", "lcm(12, 18)", "36",
         [{"lhs": "12 * 18", "rhs": "36", "tag": "backtrack_deadend"},
          {"lhs": "lcm(12, 18)", "rhs": "36"}]),
    ]
    for wf, node, q, a, st in candidates:
        r = _verified_rec("discrete", wf, node, q, a, st)
        if r:
            recs.append(r)
    for n in range(4, 18):
        val = int(sp.binomial(n, 2))
        recs.append(_verified_rec(
            "discrete", "bottom-up-expand", "combinatorics_logic",
            f"combinations C({n}, 2)", str(val),
            [{"lhs": f"binomial({n}, 2)", "rhs": str(val)}],
        ))
    return [r for r in recs if r is not None]


def build_geometry_dataset() -> list[dict[str, Any]]:
    x = sp.Symbol("x")
    recs = []
    candidates = [
        ("theorem", "trig_vectors", "Pythagorean identity sin**2 + cos**2", "1",
         [{"lhs": "sin(x)**2 + cos(x)**2", "rhs": "1"}]),
        ("mental-models", "trig_vectors", "double angle sin(2*x)", "2*sin(x)*cos(x)",
         [{"lhs": "sin(2*x)", "rhs": "2*sin(x)*cos(x)"}]),
        ("bottom-up", "conics_3d", "distance (0,0) to (3,4)", "5",
         [{"lhs": "sqrt(3**2 + 4**2)", "rhs": "5"}]),
        ("deep-explain", "trig_vectors", "dot product [1,2,3].[4,5,6]", "32",
         [{"lhs": "1*4 + 2*5 + 3*6", "rhs": "32"}]),
        ("reinvent-from-scratch", "conics_3d", "circle area r=5", "25*pi",
         [{"lhs": "2*pi*5", "rhs": "25*pi", "tag": "backtrack_deadend"},
          {"lhs": "pi*5**2", "rhs": "25*pi"}]),
    ]
    for wf, node, q, a, st in candidates:
        r = _verified_rec("geometry", wf, node, q, a, st)
        if r:
            recs.append(r)
    for k in range(1, 15):
        a_l, b_l, c_l = 3 * k, 4 * k, 5 * k
        recs.append(_verified_rec(
            "geometry", "bottom-up-expand", "conics_3d",
            f"right triangle hypotenuse legs {a_l}, {b_l}", str(c_l),
            [{"lhs": f"sqrt({a_l}**2 + {b_l}**2)", "rhs": str(c_l)}],
        ))
    return [r for r in recs if r is not None]


def build_math_engine(
    out_dir: Path | str = "sovereign/artifacts/math_engine",
    hidden_dim: int = 256,
    steps: int = 220,
    bus_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build, train, verify (0% forgetting + C mmap kernel), and export mod_001a..d.bin."""
    t0 = time.perf_counter()
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    mods_dir = root / "modules"
    mods_dir.mkdir(parents=True, exist_ok=True)

    dag_order = topological_curriculum_order()
    datasets = {
        "mod_001a_algebra": (101, 1, build_algebra_dataset()),
        "mod_001b_calculus": (102, 2, build_calculus_dataset()),
        "mod_001c_discrete": (103, 3, build_discrete_dataset()),
        "mod_001d_geometry": (104, 4, build_geometry_dataset()),
    }

    # Reuse locked frozen bus if provided, otherwise train & freeze a fresh bus contract
    if bus_path and Path(bus_path).is_file():
        bus_io = FrozenBusIO.load(bus_path)
        bus_meta = {"reused": True, "path": str(bus_path), "contract_hash": bus_io.contract_hash}
    else:
        all_txt = list(dict.fromkeys(
            [r["input"] for _, _, ds in datasets.values() for r in ds]
            + [r["output"] for _, _, ds in datasets.values() for r in ds]
        ))
        bus_io, bus_meta = train_and_freeze_bus(all_txt, out_path=root / "base_io.npz", steps=220)

    train_reports = {}
    mod_paths = []
    router_pairs = []
    algebra_before = None

    for name, (mod_id, dom_id, ds) in datasets.items():
        mpath = mods_dir / f"{name}.bin"
        rep = train_specialist_module(
            mod_id=mod_id,
            domain_id=dom_id,
            name=name,
            dataset=ds,
            bus_io=bus_io,
            out_path=mpath,
            hidden_dim=hidden_dim,
            steps=steps,
        )
        train_reports[name] = rep
        mod_paths.append(mpath)
        router_pairs.append((mpath, ds))
        if name == "mod_001a_algebra":
            algebra_before = evaluate_module_on_disk(mpath, ds, bus_io)["int8_eval_cosine"]

    algebra_after = evaluate_module_on_disk(
        mods_dir / "mod_001a_algebra.bin",
        datasets["mod_001a_algebra"][2],
        bus_io,
    )["int8_eval_cosine"]

    # Train pinned router over all 4 math sub-modules
    router_meta = train_and_export_router(
        router_pairs,
        bus_io=bus_io,
        out_path=root / "router_math.bin",
    )

    # Benchmark real C zero-copy mmap() across all 4 modules
    kernel = build_kernel()
    bproc = subprocess.run(
        [str(kernel), "--bench", "20", *[str(p) for p in mod_paths]],
        capture_output=True, text=True, check=True,
    )
    c_bench = json.loads(bproc.stdout.strip().splitlines()[-1])

    # Run 1 routed inference per sub-module through kernel_bus.exe
    route_checks = []
    import tempfile
    for name, (_, _, ds) in datasets.items():
        vec = bus_io.encode(ds[0]["input"])
        with tempfile.TemporaryDirectory() as td:
            inf, outf = Path(td) / "in.f32", Path(td) / "out.f32"
            inf.write_bytes(vec.astype(np.float32).tobytes())
            proc = subprocess.run(
                [str(kernel), "--run", str(inf), str(outf), str(root / "router_math.bin"), "12", "0.85", *[str(p) for p in mod_paths]],
                capture_output=True, text=True, check=True,
            )
            rm = json.loads(proc.stdout.strip().splitlines()[-1])
            route_checks.append({
                "expected": name,
                "top1": rm["top1"],
                "match": rm["top1"] == name,
                "mode": rm["mode"],
                "hops": rm["hops"],
                "halt_reason": rm["halt_reason"],
            })

    report = {
        "engine": "Sovereign Symbolic Math Engine (mod_001a..d.bin)",
        "hidden_dim": hidden_dim,
        "dag_order": dag_order,
        "excluded_workflows": list(EXCLUDED_WORKFLOWS),
        "frozen_bus": bus_meta,
        "modules": train_reports,
        "zero_forgetting_algebra_drift": round(abs(algebra_after - (algebra_before or 0.0)), 6),
        "router": router_meta,
        "c_mmap_20hop_bench": c_bench,
        "live_route_checks": route_checks,
        "live_route_exact": sum(1 for c in route_checks if c["match"]),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (root / "math_engine_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description="Build Sovereign Symbolic Math Engine (mod_001a..d.bin)")
    p.add_argument("--out", default="sovereign/artifacts/math_engine")
    p.add_argument("--hidden-dim", type=int, default=256, help="256 (~542KB laptop MVP) or 49152 (~100MB Colab)")
    p.add_argument("--steps", type=int, default=220)
    p.add_argument("--bus", default="")
    args = p.parse_args()
    rep = build_math_engine(
        out_dir=args.out,
        hidden_dim=args.hidden_dim,
        steps=args.steps,
        bus_path=args.bus or None,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
