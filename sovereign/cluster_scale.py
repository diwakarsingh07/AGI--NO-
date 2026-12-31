"""Phase 4: Horizontal Cluster Scale Manifest (parallel 100MB module specs on frozen bus)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


CLUSTER_DOMAINS = [
    ("mod_001_math", 1, "Symbolic Math & Calculus"),
    ("mod_002_c_systems", 2, "C99 & POSIX Systems"),
    ("mod_003_physics", 3, "Classical & Modern Physics Axioms"),
    ("mod_004_chemistry", 4, "Stoichiometry & Thermodynamics"),
    ("mod_005_logic", 5, "Formal Propositional & Predicate Logic"),
    ("mod_006_algorithms", 6, "Data Structures & Graph Algorithms"),
    ("mod_007_electronics", 7, "Circuits, Signals & Semiconductor Laws"),
    ("mod_008_probability", 8, "Statistics, Bayes & Information Theory"),
    ("mod_009_biology", 9, "Molecular Biology & Genetics Axioms"),
    ("mod_010_planning", 10, "Constraint Solving & Task Decomposition"),
]


def export_cluster_manifest(
    bus_contract_hash: int,
    out_path: Path | str = "sovereign/artifacts/cluster_manifest.json",
    target_module_mb: int = 100,
) -> dict[str, Any]:
    """Generate a parallel training manifest locked to one frozen bus_contract_hash."""
    manifest = {
        "bus_contract_hash": bus_contract_hash,
        "quantization": "int8_per_row",
        "target_module_mb": target_module_mb,
        "hidden_dim_for_100mb_int8": 49152,  # 2 * 1024 * 49152 int8 bytes ≈ 96 MB + headers/scales
        "modules": [
            {
                "mod_id": mid,
                "name": name,
                "domain_title": title,
                "target_file": f"{name}.bin",
                "requires_retraining_existing": False,
            }
            for name, mid, title in CLUSTER_DOMAINS
        ],
    }
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"path": str(dest), "modules_planned": len(CLUSTER_DOMAINS), "bus_contract_hash": bus_contract_hash}
