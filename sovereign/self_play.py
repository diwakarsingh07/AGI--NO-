"""Phase 4: Autonomous Proposer-Solver-Verifier Self-Play Loop with budget & audit log."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .plasticity import SkillLibrary
from .skin import SovereignSkin


SELF_PLAY_CHALLENGES = [
    {
        "domain": "math",
        "query": "math axiom verify binomial square (x + 3)**2",
        "spec": {"kind": "sympy", "lhs": "(x + 3)**2", "rhs": "x**2 + 6*x + 9"},
    },
    {
        "domain": "math",
        "query": "math derivative differentiate x**3 + 2*x",
        "spec": {"kind": "sympy", "lhs": "diff(x**3 + 2*x, x)", "rhs": "3*x**2 + 2"},
    },
    {
        "domain": "c_systems",
        "query": "c systems program sum 1 to 5",
        "spec": {
            "kind": "c",
            "code": '#include <stdio.h>\nint main(void){int s=0;for(int i=1;i<=5;i++)s+=i;printf("%d",s);return 0;}',
            "expected": "15",
        },
    },
    {
        "domain": "physics",
        "query": "physics compute kinetic energy m=6 v=4",
        "spec": {"kind": "physics", "law": "kinetic_energy", "values": {"m": 6.0, "v": 4.0}, "expected": 48.0},
    },
]


def run_self_play(
    skin: SovereignSkin,
    skill_lib: SkillLibrary,
    audit_path: Path | str = "sovereign/artifacts/self_play_audit.jsonl",
    max_challenges: int = 4,
) -> dict[str, Any]:
    """Run grounded Proposer -> Kernel -> Reality Sandbox loop and cache verified skills."""
    audit_file = Path(audit_path)
    audit_file.parent.mkdir(parents=True, exist_ok=True)
    passed = 0
    rows = []

    for item in SELF_PLAY_CHALLENGES[:max_challenges]:
        res = skin.answer(item["query"], verify_spec=item["spec"])
        ok = bool(res["verified"])
        if ok:
            passed += 1
            skill_lib.cache_verified(
                domain=item["domain"],
                query=item["query"],
                solution=json.dumps(res["verification"]),
                verifier=item["spec"]["kind"],
            )
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "domain": item["domain"],
            "query": item["query"],
            "top1_module": res["kernel"].get("top1"),
            "hops": res["kernel"].get("hops"),
            "halted": res["kernel"].get("halted"),
            "verified": ok,
        }
        with audit_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        rows.append(entry)

    return {
        "total": len(rows),
        "verified": passed,
        "skills_stats": skill_lib.stats(),
        "audit_path": str(audit_file),
        "results": rows,
    }
