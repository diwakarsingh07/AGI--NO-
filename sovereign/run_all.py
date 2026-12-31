"""End-to-end runner executing Phases 1-4 of the Sovereign Modular AGI Architecture."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from .base_bus import train_and_freeze_bus
from .build import build_kernel
from .cluster_scale import export_cluster_manifest
from .data_factory import build_all_datasets
from .plasticity import SkillLibrary, attach_fast_lora, sleep_consolidate_module
from .router import train_and_export_router
from .self_play import run_self_play
from .skin import SovereignSkin
from .train_module import evaluate_module_on_disk, load_jsonl, train_specialist_module


def run_all(artifacts_dir: Path | str = "sovereign/artifacts") -> dict[str, Any]:
    t0 = time.perf_counter()
    art = Path(artifacts_dir)
    art.mkdir(parents=True, exist_ok=True)
    mods_dir = art / "modules"
    mods_dir.mkdir(parents=True, exist_ok=True)

    # PHASE 1: Build C Executive Kernel (zero-copy mmap + latent bus)
    kernel_bin = build_kernel()

    # PHASE 2A: Build Verified 3-Layer Data Factory (SymPy + GCC -Wall -Werror + Physics)
    data_summary = build_all_datasets(art / "data")
    math_ds = load_jsonl(data_summary["mod_001_math"]["path"])
    c_ds = load_jsonl(data_summary["mod_002_c_systems"]["path"])
    phys_ds = load_jsonl(data_summary["mod_003_physics"]["path"])

    # PHASE 2B: Train & Freeze Universal Latent Bus (base_io.npz)
    corpus = [r["input"] for r in (math_ds + c_ds + phys_ds)] + [r["output"] for r in (math_ds + c_ds + phys_ds)]
    # Deduplicate while preserving order
    seen: set[str] = set()
    uniq_corpus = []
    for text in corpus:
        if text not in seen:
            seen.add(text)
            uniq_corpus.append(text)
    bus_io, bus_meta = train_and_freeze_bus(uniq_corpus, out_path=art / "base_io.npz", steps=250)

    # PHASE 2C: Train First 2 Modules (mod_001 Math, mod_002 C/OS) + Verify 0% Forgetting
    m1_path = mods_dir / "mod_001_math.bin"
    m2_path = mods_dir / "mod_002_c_systems.bin"
    m3_path = mods_dir / "mod_003_physics.bin"

    m1_train = train_specialist_module(1, 1, "mod_001_math", math_ds, bus_io, m1_path)
    m1_before_m2 = evaluate_module_on_disk(m1_path, math_ds, bus_io)

    m2_train = train_specialist_module(2, 2, "mod_002_c_systems", c_ds, bus_io, m2_path)
    m1_after_m2 = evaluate_module_on_disk(m1_path, math_ds, bus_io)

    # PHASE 4 Plug-and-Play Scale Test: Add mod_003 (Physics) with ZERO updates to #1/#2
    m3_train = train_specialist_module(3, 3, "mod_003_physics", phys_ds, bus_io, m3_path)
    m1_after_m3 = evaluate_module_on_disk(m1_path, math_ds, bus_io)
    m2_after_m3 = evaluate_module_on_disk(m2_path, c_ds, bus_io)

    # Phase 1 REAL C Kernel Benchmark (20-hop stability + zero-copy mmap latency)
    bench_proc = subprocess.run(
        [str(kernel_bin), "--bench", "20", str(m1_path), str(m2_path), str(m3_path)],
        capture_output=True, text=True, check=True,
    )
    kernel_bench = json.loads(bench_proc.stdout.strip().splitlines()[-1])

    # PHASE 3A: Train & Export Pinned Router (router.bin)
    router_meta = train_and_export_router(
        [(m1_path, math_ds), (m2_path, c_ds), (m3_path, phys_ds)],
        bus_io=bus_io,
        out_path=art / "router.bin",
    )

    # PHASE 3B: Instant Fast LoRA Plasticity + C Kernel LoRA Load Verification
    new_math = [{"input": "math integrate cos(x) dx", "output": "math verified integral = sin(x) + C"}]
    lora_info = attach_fast_lora(m1_path, new_math, bus_io, rank=8, steps=80)
    lora_bench_proc = subprocess.run(
        [str(kernel_bin), "--info", lora_info["lora_bin_path"]],
        capture_output=True, text=True, check=True,
    )
    lora_hdr = json.loads(lora_bench_proc.stdout.strip().splitlines()[-1])

    # PHASE 3C: Sleep Consolidation with Regression Gate (on a copy inside artifacts)
    sleep_res = sleep_consolidate_module(
        mod_path=m1_path,
        base_eval_ds=math_ds,
        new_verified_ds=new_math,
        bus_io=bus_io,
        max_regression=0.01,
        steps=60,
    )

    # PHASE 4: Translator Skin + Autonomous Self-Play + Cluster Scale Manifest
    skin = SovereignSkin(
        kernel_bin=kernel_bin,
        bus_io=bus_io,
        router_bin=art / "router.bin",
        mod_paths=[m1_path, m2_path, m3_path],
    )
    skill_lib = SkillLibrary(art / "skill_library.db")
    self_play_res = run_self_play(skin, skill_lib, audit_path=art / "self_play_audit.jsonl")
    cluster_meta = export_cluster_manifest(bus_io.contract_hash, out_path=art / "cluster_manifest.json")

    report = {
        "architecture": "Sovereign Modular AGI",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "phase_1_kernel": {
            "binary": str(kernel_bin),
            "benchmark_20_hops": kernel_bench,
            "mmap_under_2ms": kernel_bench["avg_map_ms"] < 2.0,
            "norm_stable": 0.5 <= kernel_bench["min_norm"] and kernel_bench["max_norm"] <= 2.0 and kernel_bench["nonfinite_hops"] == 0,
        },
        "phase_2_bus_and_modules": {
            "frozen_bus": bus_meta,
            "data_factory": data_summary,
            "mod_001_math": m1_train,
            "mod_002_c_systems": m2_train,
            "zero_forgetting_check": {
                "m1_before_m2": m1_before_m2["int8_eval_cosine"],
                "m1_after_m2": m1_after_m2["int8_eval_cosine"],
                "m1_after_m3": m1_after_m3["int8_eval_cosine"],
                "m1_drift": round(abs(m1_after_m3["int8_eval_cosine"] - m1_before_m2["int8_eval_cosine"]), 6),
                "m2_after_m3": m2_after_m3["int8_eval_cosine"],
            },
        },
        "phase_3_router_and_plasticity": {
            "router": router_meta,
            "fast_lora": lora_info,
            "lora_c_header_verified": lora_hdr.get("has_lora") == 1,
            "sleep_consolidation": sleep_res,
        },
        "phase_4_skin_selfplay_cluster": {
            "mod_003_physics": m3_train,
            "self_play": self_play_res,
            "cluster_manifest": cluster_meta,
        },
    }
    rep_path = art / "sovereign_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_all(), indent=2))
