"""Curriculum-staged V148 trainer with retention & novel-wording gating.

Fixes three V147 bottlenecks:
  1. Curriculum staging: math/logic foundation -> worked reasoning -> general mix
  2. Proper LR schedule: linear warmup + cosine decay + gradient accumulation
  3. Regression gate: refuses to promote a checkpoint if EITHER familiar relation
     accuracy OR novel/recombined wording accuracy drops below the baseline.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any


STAGE_PROFILES: dict[str, dict[str, int]] = {
    # Stage 1: Heavy math + logic + relation grounding
    "foundation": dict(gsm=45, relation=25, ropes=10, tiny=10, edu=10),
    # Stage 2: Worked reasoning + QA + retention
    "reasoning": dict(gsm=30, ropes=15, squad=10, arc_easy=10, relation=15, tiny=10, edu=10),
    # Stage 3: Full balanced general mix
    "general": dict(tiny=20, edu=15, cosmo=10, gsm=20, ropes=10, squad=5, arc_easy=5, talk=5, relation=10),
}


def cosine_warmup_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_ratio: float = 0.1) -> float:
    """Compute LR for 1-indexed step using linear warmup followed by cosine decay."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    warmup = max(0, min(warmup_steps, total_steps))
    if warmup > 0 and step <= warmup:
        return base_lr * (step / warmup)
    if step >= total_steps:
        return base_lr * min_ratio
    progress = (step - warmup) / max(1, total_steps - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def should_promote(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    best_mean: float,
) -> bool:
    """Gate checkpoint promotion on BOTH familiar retention AND novel-wording non-regression."""
    if candidate["relation_first"] < baseline["relation_first"]:
        return False
    if candidate.get("novel_exact", 0) < baseline.get("novel_exact", 0):
        return False
    return candidate["mean"] < best_mean


def run_stage(
    initial: str,
    folder: str,
    read: Any,
    counts: dict[str, int],
    stage: str = "reasoning",
    steps: int = 500,
    batch_size: int = 2,
    grad_accum: int = 4,
    interval: int = 50,
    nval: int = 16,
    device: str = "cpu",
    lr: float = 3e-4,
    warmup_ratio: float = 0.1,
    seed: int = 148,
) -> dict[str, Any]:
    """Run one curriculum stage on top of a V146/V147/V148 checkpoint."""
    if stage not in STAGE_PROFILES:
        raise ValueError(f"Unknown stage '{stage}'. Choose from: {', '.join(STAGE_PROFILES)}")
    if min(steps, batch_size, grad_accum, interval, nval) < 1:
        raise ValueError("Use positive training settings")

    import torch
    from v147.model import load, loss, save
    from v147.train import prepare, evaluate
    from .eval import eval_relation_suite

    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Use a fresh output folder: {out}")

    mix = STAGE_PROFILES[stage]
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model, tok = load(initial, device)
    tr, val, info = prepare(model, tok, read, counts, mix=mix)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup_steps = max(1, int(steps * warmup_ratio))

    def _full_eval() -> dict[str, Any]:
        score = evaluate(model, tok, val, nval)
        rel = eval_relation_suite(model, tok, seed=2)
        novel_key = next((k for k in rel if "recomb" in k.lower() or "novel" in k.lower() or "new" in k.lower()), None)
        score["relations"] = rel
        score["novel_exact"] = rel[novel_key]["exact"] if novel_key else 0
        return score

    ref = _full_eval()
    best_mean = ref["mean"]
    report: dict[str, Any] = {
        "version": "v148",
        "stage": stage,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lr": lr,
        "warmup_steps": warmup_steps,
        "mix": mix,
        "nval": nval,
        "parameters": sum(p.numel() for p in model.parameters()),
        "data": info,
        "before": ref,
        "history": [],
        "best_step": 0,
        "targets": {k: 0 for k in mix},
    }

    for step in range(1, steps + 1):
        model.train()
        step_lr = cosine_warmup_lr(step, steps, lr, warmup_steps)
        for group in opt.param_groups:
            group["lr"] = step_lr
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(grad_accum):
            k = rng.choices(list(mix), weights=list(mix.values()))[0]
            rows = rng.choices(tr[k], k=batch_size)
            report["targets"][k] += sum(len(r.target) for r in rows)
            micro = loss(model, rows) / grad_accum
            micro.backward()
            total_loss += float(micro.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

        if step == 1 or step % 10 == 0:
            print(f"[{stage}] step={step}/{steps} lr={step_lr:.2e} loss={total_loss:.4f}", flush=True)

        if step % interval == 0 or step == steps:
            score = _full_eval()
            report["history"].append({"step": step, "lr": step_lr, **score})
            if should_promote(score, ref, best_mean):
                save(out / "best.pt", model, tok, step)
                best_mean = score["mean"]
                report["best_step"] = step
            print(
                f"[{stage}] eval step={step} mean={score['mean']:.4f} "
                f"rel={score['relation_first']}/{score['relation_n']} "
                f"novel={score['novel_exact']} selected={report['best_step']}",
                flush=True,
            )
            (out / "metrics.json").write_text(json.dumps(report, indent=2))

    save(out / "last.pt", model, tok, steps)
    return report
