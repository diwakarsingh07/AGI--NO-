"""Single clean CLI entry point for JARVIS V150 (AGI--NO-).

Subcommands:
  python jarvis.py ask "<prompt>" [--math] [--research] [--evolve] [--offline]
  python jarvis.py research "<topic>" [--offline] [--max-sources 3]
  python jarvis.py evolve "<task>" [--model Qwen/Qwen2.5-1.5B-Instruct] [--attempts 3]
  python jarvis.py notes [query]
  python jarvis.py specialists
  python jarvis.py consolidate [--weights weights/model.pt] [--lora] [--min-examples 5]
  python jarvis.py eval [--weights weights/model.pt] [--json out.json]
  python jarvis.py report [--out jarvis_v150_report.json] [--live-brain] [--lora] [--offline]
  python jarvis.py train --stage foundation|reasoning|general --initial <pt> --out <dir>
  python jarvis.py test
  python jarvis.py info
"""
from __future__ import annotations

import argparse
import json
import unittest
from pathlib import Path

from jack01 import __version__ as jack01_version
from jack01.brains import check_ram_headroom, select_best_brain
from jack01.web_ui import serve_ui
from v151 import __version__ as v151_version
from v151.agency import system_health
from v151.live import run_interactive
from v151.memory import WorldMemory
from v150 import __version__
from v150.benchmark import run_full_report
from v149.dispatcher import dispatch
from v149.registry import SpecialistRegistry
from v149.research import conduct_research, list_notes
from v149.consolidate import consolidate, consolidate_lora
from v148.eval import eval_symbolic_baseline, eval_relation_suite
from v148.train import STAGE_PROFILES


def cmd_ask(args: argparse.Namespace) -> int:
    gen_fn = None
    if args.evolve:
        from v149.brain import HFLocalBrain

        brain = HFLocalBrain(model_id=args.model)
        gen_fn = lambda s, u: brain.generate(s, u)

    res = dispatch(
        args.prompt,
        weights_path=args.weights,
        limit=args.limit,
        force_math=args.math,
        auto_evolve=args.evolve,
        auto_research=args.research,
        offline=args.offline,
        generate_fn=gen_fn,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_research(args: argparse.Namespace) -> int:
    brief = conduct_research(
        args.topic,
        offline=args.offline,
        max_sources=args.max_sources,
    )
    print(json.dumps(brief.to_dict(), indent=2, ensure_ascii=False))
    return 0


def cmd_notes(args: argparse.Namespace) -> int:
    notes = list_notes(query=args.query)
    print(json.dumps({"count": len(notes), "notes": notes}, indent=2, ensure_ascii=False))
    return 0


def cmd_specialists(_args: argparse.Namespace) -> int:
    reg = SpecialistRegistry()
    items = reg.list_all()
    print(json.dumps({"count": len(items), "specialists": items}, indent=2))
    return 0


def cmd_evolve(args: argparse.Namespace) -> int:
    from v149.brain import HFLocalBrain, evolve_specialist

    brain = HFLocalBrain(model_id=args.model)
    result = evolve_specialist(
        task=args.task,
        generate_fn=lambda sys_p, usr_p: brain.generate(sys_p, usr_p),
        max_attempts=args.attempts,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get("registered") else 1


def cmd_consolidate(args: argparse.Namespace) -> int:
    if args.lora:
        result = consolidate_lora(
            model_id=args.model,
            min_examples=args.min_examples,
            steps=args.steps,
            lr=args.lr,
        )
    else:
        result = consolidate(
            weights_path=args.weights,
            min_examples=args.min_examples,
            steps=args.steps,
            lr=args.lr,
        )
    print(json.dumps(result, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    report: dict = {
        "version": __version__,
        "symbolic_math_50": eval_symbolic_baseline(),
    }
    ckpt = Path(args.weights) if args.weights else None
    if ckpt and ckpt.is_file():
        import torch
        from v147.model import load

        torch.set_num_threads(2)
        model, tok = load(str(ckpt))
        report["weights"] = str(ckpt)
        report["relations"] = eval_relation_suite(model, tok)
    else:
        report["weights"] = None
        report["note"] = (
            f"No checkpoint found at '{args.weights}'. "
            "Ran the offline 50-item symbolic math benchmark only."
        )
    text = json.dumps(report, indent=2)
    if args.json:
        Path(args.json).write_text(text, encoding="utf-8")
    print(text)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    report = run_full_report(
        out_path=args.out,
        live_brain=args.live_brain,
        run_lora=args.lora,
        offline_research=args.offline,
        model_id=args.model,
        include_unit_tests=not args.no_tests,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from v147.data import fetch
    from v148.train import run_stage

    def read(k: str, n: int):
        return fetch(k, n, args.cache)

    mix = STAGE_PROFILES[args.stage]
    counts = {k: (7473 if k == "gsm" else args.count) for k in mix if k != "relation"}
    run_stage(
        initial=args.initial,
        folder=args.out,
        read=read,
        counts=counts,
        stage=args.stage,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        interval=args.interval,
        nval=args.nval,
        device=args.device,
        lr=args.lr,
        seed=args.seed,
    )
    return 0


def cmd_live(args: argparse.Namespace) -> int:
    return run_interactive(live_brain=args.live_brain, model_id=args.model, offline=args.offline)


def cmd_health(_args: argparse.Namespace) -> int:
    print(json.dumps(system_health("."), indent=2))
    return 0


def cmd_memory(args: argparse.Namespace) -> int:
    mem = WorldMemory()
    if args.query:
        print(json.dumps(mem.recall(args.query), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(mem.stats(), indent=2))
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    serve_ui(host=args.host, port=args.port, offline=args.offline)
    return 0


def cmd_jack01(_args: argparse.Namespace) -> int:
    brain_name, _ = select_best_brain()
    info = {
        "version": jack01_version,
        "ram_headroom": check_ram_headroom(),
        "selected_brain": brain_name,
        "world_memory": WorldMemory().stats(),
        "ui_command": "python jarvis.py ui",
    }
    print(json.dumps(info, indent=2))
    return 0


def cmd_test(_args: argparse.Namespace) -> int:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for mod in ("test_jack01", "test_v151", "test_v150", "test_v149", "test_v148", "test_v147"):
        suite.addTests(loader.loadTestsFromName(mod))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def cmd_info(_args: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parent
    weights = root / "weights" / "model.pt"
    reg = SpecialistRegistry()
    info = {
        "name": "JARVIS (AGI--NO-)",
        "active_version": jack01_version,
        "entry_point": "jarvis.py",
        "colab_notebook": "JARVIS_Colab.ipynb",
        "weights_present": weights.is_file(),
        "weights_path": "weights/model.pt (untracked via .gitignore)",
        "registered_specialists": len(reg.entries),
        "world_memory": WorldMemory().stats(),
        "stages": list(STAGE_PROFILES.keys()),
        "test_suites": ["test_jack01", "test_v151", "test_v150", "test_v149", "test_v148", "test_v147"],
    }
    print(json.dumps(info, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JARVIS V150 unified CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="Fast reflex dispatch (specialists -> math -> neural -> evolve -> research)")
    p_ask.add_argument("prompt")
    p_ask.add_argument("--weights", default="weights/model.pt")
    p_ask.add_argument("--limit", type=int, default=256)
    p_ask.add_argument("--math", action="store_true")
    p_ask.add_argument("--evolve", action="store_true", help="Auto-evolve a specialist if unknown")
    p_ask.add_argument("--research", action="store_true", help="Fallback to open-domain research if unknown")
    p_ask.add_argument("--offline", action="store_true")
    p_ask.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p_ask.set_defaults(func=cmd_ask)

    p_res = sub.add_parser("research", help="Research any unseen/unspecific domain and save cited notes")
    p_res.add_argument("topic")
    p_res.add_argument("--offline", action="store_true")
    p_res.add_argument("--max-sources", type=int, default=3)
    p_res.set_defaults(func=cmd_research)

    p_notes = sub.add_parser("notes", help="List or search saved research briefs")
    p_notes.add_argument("query", nargs="?", default="")
    p_notes.set_defaults(func=cmd_notes)

    p_spec = sub.add_parser("specialists", help="List registered verified specialists")
    p_spec.set_defaults(func=cmd_specialists)

    p_evo = sub.add_parser("evolve", help="Use 1.5B Colab brain to draft, audit, test & register a new specialist")
    p_evo.add_argument("task")
    p_evo.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p_evo.add_argument("--attempts", type=int, default=3)
    p_evo.set_defaults(func=cmd_evolve)

    p_con = sub.add_parser("consolidate", help="Sleep loop: pack verified traces & run gated neuron/LoRA update")
    p_con.add_argument("--weights", default="weights/model.pt")
    p_con.add_argument("--lora", action="store_true")
    p_con.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p_con.add_argument("--min-examples", type=int, default=5)
    p_con.add_argument("--steps", type=int, default=20)
    p_con.add_argument("--lr", type=float, default=1e-5)
    p_con.set_defaults(func=cmd_consolidate)

    p_eval = sub.add_parser("eval", help="Run grounded math/relation eval suite with Wilson 95%% CIs")
    p_eval.add_argument("--weights", default="weights/model.pt")
    p_eval.add_argument("--json", default="")
    p_eval.set_defaults(func=cmd_eval)

    p_rep = sub.add_parser("report", help="Run Phases 0-5 and export all-in-one JSON report")
    p_rep.add_argument("--out", default="jarvis_v150_report.json")
    p_rep.add_argument("--live-brain", action="store_true", help="Load 1.5B Colab brain for Phase 1 & 3")
    p_rep.add_argument("--lora", action="store_true", help="Run Phase 4 LoRA sleep update")
    p_rep.add_argument("--offline", action="store_true", help="Use offline docs for Phase 2 research")
    p_rep.add_argument("--no-tests", action="store_true", help="Skip unittest runner inside report")
    p_rep.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p_rep.set_defaults(func=cmd_report)

    p_train = sub.add_parser("train", help="Run curriculum-staged training")
    p_train.add_argument("--stage", choices=list(STAGE_PROFILES), default="reasoning")
    p_train.add_argument("--initial", required=True)
    p_train.add_argument("--out", required=True)
    p_train.add_argument("--cache", default="cache")
    p_train.add_argument("--count", type=int, default=512)
    p_train.add_argument("--steps", type=int, default=500)
    p_train.add_argument("--batch-size", type=int, default=2)
    p_train.add_argument("--grad-accum", type=int, default=4)
    p_train.add_argument("--interval", type=int, default=50)
    p_train.add_argument("--nval", type=int, default=16)
    p_train.add_argument("--device", default="cuda")
    p_train.add_argument("--lr", type=float, default=3e-4)
    p_train.add_argument("--seed", type=int, default=148)
    p_train.set_defaults(func=cmd_train)

    p_live = sub.add_parser("live", help="Interactive low-spec laptop JARVIS shell (Memory + Code-Act + Agency)")
    p_live.add_argument("--live-brain", action="store_true")
    p_live.add_argument("--offline", action="store_true")
    p_live.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p_live.set_defaults(func=cmd_live)

    p_health = sub.add_parser("health", help="Check laptop OS, CPU, RAM, and disk status")
    p_health.set_defaults(func=cmd_health)

    p_mem = sub.add_parser("memory", help="Inspect or query persistent WorldMemory")
    p_mem.add_argument("query", nargs="?", default="")
    p_mem.set_defaults(func=cmd_memory)

    p_ui = sub.add_parser("ui", help="Launch Jack-01 local browser dashboard (< 30 MB RAM)")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--offline", action="store_true")
    p_ui.set_defaults(func=cmd_ui)

    p_j01 = sub.add_parser("jack01", help="Show Jack-01 brain router, RAM guard & memory status")
    p_j01.set_defaults(func=cmd_jack01)

    p_test = sub.add_parser("test", help="Run Jack-01 and V147-V151 unit tests")
    p_test.set_defaults(func=cmd_test)

    p_info = sub.add_parser("info", help="Show active version and repo layout summary")
    p_info.set_defaults(func=cmd_info)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
