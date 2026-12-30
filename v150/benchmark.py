"""Phase 5 unified benchmark suite: evaluates Phases 0-4 into one JSON report."""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Callable, Optional

from v148.eval import eval_symbolic_baseline, wilson_ci
from v149.brain import evolve_specialist
from v149.factory import _normalize_output
from v149.consolidate import consolidate, consolidate_lora, log_verified_trace
from v149.dispatcher import dispatch
from v149.registry import SpecialistRegistry
from v149.research import conduct_research
from jack01.word_math import eval_word_problems
from jack01.codeact_bench import eval_codeact_20
from jack01.consolidation import post_lora_regression_gate


EVOLVE_BENCHMARK_TASKS = [
    {"name": "c_to_f", "domain": "units", "patterns": [r"C\s+to\s+F"], "task": "Convert Celsius to Fahrenheit", "tests": [{"input": "0 C to F", "expected": "32"}, {"input": "37 C to F", "expected": "98.6"}], "probe": "convert 100 C to F", "expected": "212"},
    {"name": "km_to_m", "domain": "units", "patterns": [r"km\s+to\s+m"], "task": "Convert kilometers to meters", "tests": [{"input": "2.5 km to m", "expected": "2500"}, {"input": "1 km to m", "expected": "1000"}], "probe": "convert 3 km to m", "expected": "3000"},
    {"name": "kg_to_g", "domain": "units", "patterns": [r"kg\s+to\s+g"], "task": "Convert kilograms to grams", "tests": [{"input": "1.5 kg to g", "expected": "1500"}, {"input": "2 kg to g", "expected": "2000"}], "probe": "convert 4 kg to g", "expected": "4000"},
    {"name": "hrs_to_sec", "domain": "time", "patterns": [r"hr\s+to\s+sec"], "task": "Convert hours to seconds", "tests": [{"input": "1 hr to sec", "expected": "3600"}, {"input": "0.5 hr to sec", "expected": "1800"}], "probe": "convert 2 hr to sec", "expected": "7200"},
    {"name": "circle_area", "domain": "geometry", "patterns": [r"circle\s+area"], "task": "Compute circle area pi*r^2 rounded to 2 decimals", "tests": [{"input": "circle area r=1", "expected": "3.14"}, {"input": "circle area r=2", "expected": "12.57"}], "probe": "circle area r=5", "expected": "78.54"},
    {"name": "rect_perim", "domain": "geometry", "patterns": [r"rect\s+perimeter"], "task": "Compute rectangle perimeter 2*(w+h)", "tests": [{"input": "rect perimeter 3 by 5", "expected": "16"}, {"input": "rect perimeter 2 by 8", "expected": "20"}], "probe": "rect perimeter 4 by 7", "expected": "22"},
    {"name": "factorial", "domain": "math", "patterns": [r"factorial\s+\d+"], "task": "Compute factorial n!", "tests": [{"input": "factorial 4", "expected": "24"}, {"input": "factorial 5", "expected": "120"}], "probe": "factorial 6", "expected": "720"},
    {"name": "gcd_pair", "domain": "math", "patterns": [r"gcd\s+\d+\s+and\s+\d+"], "task": "Compute greatest common divisor of two integers", "tests": [{"input": "gcd 12 and 8", "expected": "4"}, {"input": "gcd 35 and 14", "expected": "7"}], "probe": "gcd 48 and 18", "expected": "6"},
    {"name": "bmi_calc", "domain": "health", "patterns": [r"bmi\s+[\d\.]+kg\s+[\d\.]+m"], "task": "Compute BMI = weight_kg / (height_m ** 2) rounded to 2 decimals", "tests": [{"input": "bmi 80kg 2m", "expected": "20"}, {"input": "bmi 60kg 1.5m", "expected": "26.67"}], "probe": "bmi 70kg 1.75m", "expected": "22.86"},
    {"name": "simple_interest", "domain": "finance", "patterns": [r"si\s+P="], "task": "Compute simple interest (P * R * T) / 100", "tests": [{"input": "si P=500 R=4 T=3", "expected": "60"}, {"input": "si P=2000 R=5 T=1", "expected": "100"}], "probe": "si P=1000 R=5 T=2", "expected": "100"},
]

RESEARCH_BENCHMARK_TOPICS = [
    "quantum error correction",
    "crispr gene editing",
    "transformer attention mechanism",
]


def _run_unit_suites() -> dict[str, Any]:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    loaded = []
    for mod in ("test_v150", "test_v149", "test_v148", "test_v147"):
        try:
            suite.addTests(loader.loadTestsFromName(mod))
            loaded.append(mod)
        except Exception:
            pass
    import io
    buf = io.StringIO()
    res = unittest.TextTestRunner(stream=buf, verbosity=0).run(suite)
    return {
        "suites": loaded,
        "tests_run": res.testsRun,
        "failures": len(res.failures),
        "errors": len(res.errors),
        "passed": res.wasSuccessful(),
    }


def _eval_phase1_evolution(generate_fn: Optional[Callable[[str, str], str]]) -> dict[str, Any]:
    if generate_fn is None:
        return {
            "mode": "skipped_no_brain",
            "note": "Pass --live-brain (or run in Colab) to benchmark live 1.5B specialist evolution.",
            "passed": 0,
            "total": len(EVOLVE_BENCHMARK_TASKS),
        }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        reg = SpecialistRegistry(root / "specialists.json")
        rows = []
        passed = 0
        for item in EVOLVE_BENCHMARK_TASKS:
            res = evolve_specialist(
                task=item["task"],
                generate_fn=generate_fn,
                registry=reg,
                registry_path=str(root / "specialists.json"),
                specialists_dir=root / "specs",
                name=item["name"],
                domain=item["domain"],
                patterns=item["patterns"],
                tests=item["tests"],
                max_attempts=3,
            )
            ok = bool(res.get("registered"))
            probe_ans = None
            probe_ok = False
            if ok:
                disp = dispatch(
                    item["probe"],
                    weights_path="missing.pt",
                    log_traces=False,
                    registry_path=root / "specialists.json",
                    specialists_dir=root / "specs",
                )
                probe_ans = _normalize_output(str(disp.get("answer") or ""))
                probe_ok = probe_ans == _normalize_output(item["expected"])
            if ok and probe_ok:
                passed += 1
            rows.append({
                "name": item["name"],
                "registered": ok,
                "attempt": res.get("attempt"),
                "probe_ok": probe_ok,
                "probe_answer": probe_ans,
                "expected": item["expected"],
                "reason": res.get("reason") if not ok else None,
                "failures": res.get("failures") if not ok else None,
                "raw_preview": res.get("raw_preview") if not ok else None,
            })
        n = len(EVOLVE_BENCHMARK_TASKS)
        lo, hi = wilson_ci(passed, n)
        return {
            "mode": "live_brain",
            "passed": passed,
            "total": n,
            "accuracy": round(passed / n, 4),
            "wilson_95": [round(lo, 4), round(hi, 4)],
            "target_met": passed >= 8,
            "tasks": rows,
        }


def _eval_phase2_research(offline: bool) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        notes_path = root / "notes.json"
        if offline:
            (root / "quantum_note.md").write_text("Quantum error correction protects qubits using stabilizer codes.", encoding="utf-8")
            (root / "crispr_note.md").write_text("CRISPR gene editing uses Cas9 endonuclease guided by RNA.", encoding="utf-8")
            (root / "transformer_note.md").write_text("Transformer attention computes scaled dot-product weights across tokens.", encoding="utf-8")
        rows = []
        readme_noise = 0
        cited = 0
        for topic in RESEARCH_BENCHMARK_TOPICS:
            brief = conduct_research(
                topic,
                offline=offline,
                local_root=root if offline else ".",
                max_sources=3,
                notes_path=notes_path,
                save=True,
            )
            has_readme = any(f.get("title", "").lower() == "readme.md" for f in brief.findings)
            if has_readme:
                readme_noise += 1
            if brief.findings:
                cited += 1
            rows.append({
                "topic": topic,
                "findings_count": len(brief.findings),
                "groundings": [f.get("grounding") for f in brief.findings],
                "readme_noise": has_readme,
                "elapsed_ms": brief.elapsed_ms,
            })
        return {
            "offline": offline,
            "topics_tested": len(RESEARCH_BENCHMARK_TOPICS),
            "topics_with_citations": cited,
            "readme_noise_hits": readme_noise,
            "target_met": readme_noise == 0 and cited == len(RESEARCH_BENCHMARK_TOPICS),
            "details": rows,
        }


def _eval_phase3_autonomous_loop(generate_fn: Optional[Callable[[str, str], str]]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        reg_path = root / "specialists.json"
        specs_dir = root / "specs"
        traces_path = root / "traces.jsonl"
        notes_path = root / "notes.json"

        # Deterministic fallback generator if no live 1.5B brain is attached
        def _fallback_gen(_s: str, _u: str) -> str:
            return (
                "NAME: miles_to_km\n"
                "DOMAIN: distance\n"
                "DESCRIPTION: Convert miles to km.\n"
                "PATTERNS:\n- miles\\s+to\\s+km\n"
                "TESTS:\n- 10 miles to km => 16.0934\n- 5 miles to km => 8.0467\n"
                "```python\nimport re\n\ndef solve(query: str):\n"
                "    m = re.search(r'(\\d+(?:\\.\\d+)?)\\s*miles\\s+to\\s+km', query, re.I)\n"
                "    return str(round(float(m.group(1))*1.60934, 4)) if m else None\n```\n"
            )

        gen = generate_fn if generate_fn is not None else _fallback_gen
        query = "convert 10 miles to km" if generate_fn is None else "convert 25 miles to km"
        cold = dispatch(
            query,
            weights_path="missing.pt",
            auto_evolve=True,
            auto_research=True,
            offline=True,
            generate_fn=gen,
            registry_path=reg_path,
            specialists_dir=specs_dir,
            notes_path=notes_path,
            traces_path=traces_path,
        )
        warm = dispatch(
            query,
            weights_path="missing.pt",
            auto_evolve=False,
            registry_path=reg_path,
            specialists_dir=specs_dir,
            notes_path=notes_path,
            traces_path=traces_path,
        )
        return {
            "brain_mode": "live" if generate_fn is not None else "synthetic_smoke",
            "cold_route": cold.get("route"),
            "cold_ms": cold.get("elapsed_ms"),
            "warm_route": warm.get("route"),
            "warm_ms": warm.get("elapsed_ms"),
            "warm_answer": warm.get("answer"),
            "warm_verified": warm.get("verified"),
            "reflex_speed_target_met": bool(warm.get("verified")) and float(warm.get("elapsed_ms", 999)) < 25.0,
        }


def _eval_phase4_consolidation(run_lora: bool, model_id: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        traces = root / "traces.jsonl"
        notes = root / "notes.json"
        for i in range(6):
            log_verified_trace(f"Calculate {i+1} + {i+2}", f"#### {2*i+3}", "symbolic_math", traces_path=traces)
        base_check = consolidate(traces_path=traces, notes_path=notes, weights_path="missing.pt", out_dir=root / "c_out")
        out: dict[str, Any] = {"v147_consolidation_check": base_check}
        if run_lora:
            lora_res = consolidate_lora(
                model_id=model_id,
                traces_path=traces,
                notes_path=notes,
                out_dir=Path("v149_data/lora_adapter"),
                min_examples=5,
                steps=8,
            )
            if lora_res.get("adapter_saved"):
                lora_res["regression_gate"] = post_lora_regression_gate(
                    {"nll_improvement": 0.0},
                    {"nll_improvement": round(lora_res["before_nll"] - lora_res["after_nll"], 4)},
                )
            out["lora_consolidation"] = lora_res
        return out


def run_full_report(
    out_path: Path | str = "jarvis_v150_report.json",
    live_brain: bool = False,
    run_lora: bool = False,
    offline_research: bool = False,
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    include_unit_tests: bool = True,
) -> dict[str, Any]:
    """Execute Phases 0-5 and write one unified JSON report."""
    t0 = time.perf_counter()
    gen_fn: Optional[Callable[[str, str], str]] = None
    if live_brain:
        from v149.brain import HFLocalBrain

        brain = HFLocalBrain(model_id=model_id)
        brain.load()
        gen_fn = lambda s, u: brain.generate(s, u)

    report = {
        "version": "Jack-01",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_id": model_id if live_brain else None,
        "phase_0_foundation": {
            "unit_tests": _run_unit_suites() if include_unit_tests else {"skipped": True},
            "symbolic_math_50": eval_symbolic_baseline(),
        },
        "phase_1_tool_evolution": _eval_phase1_evolution(gen_fn),
        "phase_2_research": _eval_phase2_research(offline=offline_research),
        "phase_3_autonomous_loop": _eval_phase3_autonomous_loop(gen_fn),
        "phase_4_consolidation": _eval_phase4_consolidation(run_lora=run_lora, model_id=model_id),
        "jack01_word_math_50": eval_word_problems(gen_fn) if gen_fn is not None else {"mode": "skipped_no_brain", "n": 50},
        "jack01_codeact_20": eval_codeact_20(gen_fn) if gen_fn is not None else {"mode": "skipped_no_brain", "n": 20},
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    dest = Path(out_path)
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
