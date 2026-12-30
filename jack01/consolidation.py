"""Track 8 (T075-T077): LoRA adapter auto-loading, replay mixing & post-LoRA regression gate."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable


def build_replay_mixed_dataset(
    new_examples: list[dict[str, str]],
    replay_examples: list[dict[str, str]],
    replay_ratio: float = 0.35,
    seed: int = 1,
) -> list[dict[str, str]]:
    """T076: Mix general replay samples with new verified traces to prevent catastrophic forgetting."""
    if not new_examples:
        return list(replay_examples)
    if not replay_examples or replay_ratio <= 0:
        return list(new_examples)
    rng = random.Random(seed)
    n_replay = max(1, int(len(new_examples) * replay_ratio / max(0.05, 1.0 - replay_ratio)))
    sampled = [rng.choice(replay_examples) for _ in range(min(n_replay, len(replay_examples)))]
    combined = list(new_examples) + sampled
    rng.shuffle(combined)
    return combined


def post_lora_regression_gate(
    baseline_metrics: dict[str, float],
    candidate_metrics: dict[str, float],
    max_drop: float = 0.0,
) -> dict[str, Any]:
    """T077: Reject a LoRA adapter if any tracked benchmark metric regresses."""
    regressions = []
    for k, base_val in baseline_metrics.items():
        cand_val = candidate_metrics.get(k, 0.0)
        if cand_val < base_val - max_drop:
            regressions.append({"metric": k, "before": base_val, "after": cand_val})
    return {"promoted": len(regressions) == 0, "regressions": regressions}


from v151.memory import WorldMemory


def extract_failure_repair_pairs(mem: WorldMemory) -> list[dict[str, str]]:
    """T078: Pair previously failed episodes with later verified repairs for the same query."""
    with mem._tx() as conn:
        failed = {
            r["query"].strip().lower(): r["query"]
            for r in conn.execute("SELECT query FROM episodes WHERE verified = 0").fetchall()
        }
        repaired = conn.execute("SELECT query, answer FROM episodes WHERE verified = 1").fetchall()
    pairs: list[dict[str, str]] = []
    for r in repaired:
        if r["query"].strip().lower() in failed:
            pairs.append({"question": r["query"], "answer": r["answer"]})
    return pairs


def load_hf_with_optional_lora(model_id: str, adapter_dir: str | Path = "v149_data/lora_adapter") -> dict[str, Any]:
    """T075: Check and load a saved PEFT LoRA adapter on top of the base 1.5B brain."""
    adapter = Path(adapter_dir)
    has_adapter = adapter.is_dir() and (adapter / "adapter_config.json").is_file()
    if not has_adapter:
        return {"loaded_adapter": False, "model_id": model_id, "adapter_dir": str(adapter)}
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        tok = AutoTokenizer.from_pretrained(model_id)
        base = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        model = PeftModel.from_pretrained(base, str(adapter))
        return {"loaded_adapter": True, "model": model, "tokenizer": tok, "adapter_dir": str(adapter)}
    except Exception as exc:
        return {"loaded_adapter": False, "error": str(exc), "adapter_dir": str(adapter)}
