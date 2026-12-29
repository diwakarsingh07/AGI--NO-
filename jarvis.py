"""Single clean CLI entry point for JARVIS V148 (AGI--NO-).

Subcommands:
  python jarvis.py ask "<prompt>" [--math] [--weights weights/model.pt] [--limit 256]
  python jarvis.py eval [--weights weights/model.pt] [--json out.json]
  python jarvis.py train --stage foundation|reasoning|general --initial <pt> --out <dir> [options]
  python jarvis.py test
  python jarvis.py info
"""
from __future__ import annotations

import argparse
import json
import sys
import unittest
from pathlib import Path

from v148 import __version__
from v148.eval import eval_symbolic_baseline, eval_relation_suite
from v148.runtime import answer_query
from v148.train import STAGE_PROFILES


def cmd_ask(args: argparse.Namespace) -> int:
    res = answer_query(
        args.prompt,
        weights_path=args.weights,
        limit=args.limit,
        force_math=args.math,
    )
    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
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
        Path(args.json).write_text(text)
    print(text)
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


def cmd_test(_args: argparse.Namespace) -> int:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for mod in ("test_v148", "test_v147"):
        suite.addTests(loader.loadTestsFromName(mod))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def cmd_info(_args: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parent
    import re
    def _nb_key(name: str) -> tuple[int, str]:
        m = re.search(r"V(\d+)", name)
        return (int(m.group(1)) if m else -1, name)
    notebooks = sorted((p.name for p in root.glob("JARVIS_*.ipynb")), key=_nb_key)
    weights = Path(root / "weights" / "model.pt")
    info = {
        "name": "JARVIS (AGI--NO-)",
        "active_version": f"V{__version__}",
        "entry_point": "jarvis.py",
        "weights_present": weights.is_file(),
        "weights_path": "weights/model.pt (untracked via .gitignore)",
        "stages": list(STAGE_PROFILES.keys()),
        "notebooks_count": len(notebooks),
        "latest_notebooks": notebooks[-5:],
        "test_suites": ["test_v148", "test_v147"],
    }
    print(json.dumps(info, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JARVIS V148 unified CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="Answer a prompt via the V148 neuro-symbolic router")
    p_ask.add_argument("prompt")
    p_ask.add_argument("--weights", default="weights/model.pt")
    p_ask.add_argument("--limit", type=int, default=256)
    p_ask.add_argument("--math", action="store_true")
    p_ask.set_defaults(func=cmd_ask)

    p_eval = sub.add_parser("eval", help="Run grounded V148 eval suite with Wilson 95%% CIs")
    p_eval.add_argument("--weights", default="weights/model.pt")
    p_eval.add_argument("--json", default="")
    p_eval.set_defaults(func=cmd_eval)

    p_train = sub.add_parser("train", help="Run curriculum-staged V148 training")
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

    p_test = sub.add_parser("test", help="Run V148 and V147 unit tests")
    p_test.set_defaults(func=cmd_test)

    p_info = sub.add_parser("info", help="Show active version and repo layout summary")
    p_info.set_defaults(func=cmd_info)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
