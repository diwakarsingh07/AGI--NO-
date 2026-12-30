"""Safe 'sleep' consolidation loop: verified traces -> gated weight updates.

Never modifies neural weights live during chat. Instead:
  1. Awake path logs only externally verified Q&A traces to verified_traces.jsonl.
  2. Consolidation collects verified traces + research briefs into a replay-safe set.
  3. If weights/model.pt exists, fine-tunes a candidate copy and only promotes it
     when `v148.train.should_promote` passes (zero regression).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

from .research import list_notes, DEFAULT_NOTES_PATH


DEFAULT_TRACES_PATH = Path("v149_data/verified_traces.jsonl")


def log_verified_trace(
    question: str,
    answer: str,
    source: str,
    traces_path: Path | str = DEFAULT_TRACES_PATH,
) -> None:
    """Append one externally verified Q&A trace to the awake log."""
    if not question.strip() or not answer.strip():
        return
    path = Path(traces_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "question": question.strip(),
        "answer": answer.strip(),
        "source": source,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_verified_traces(traces_path: Path | str = DEFAULT_TRACES_PATH) -> list[dict[str, Any]]:
    path = Path(traces_path)
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def build_consolidation_dataset(
    traces_path: Path | str = DEFAULT_TRACES_PATH,
    notes_path: Path | str = DEFAULT_NOTES_PATH,
) -> list[dict[str, str]]:
    """Combine deduplicated verified traces and grounded research notes into Q&A pairs."""
    seen: set[str] = set()
    dataset: list[dict[str, str]] = []

    for row in load_verified_traces(traces_path):
        q = row.get("question", "").strip()
        a = row.get("answer", "").strip()
        key = q.lower()
        if q and a and key not in seen:
            seen.add(key)
            dataset.append({"question": q, "answer": a, "source": row.get("source", "trace")})

    for note in list_notes(notes_path=notes_path):
        topic = note.get("topic", "").strip()
        findings = note.get("findings", [])
        if not topic or not findings:
            continue
        key = topic.lower()
        if key in seen:
            continue
        top = findings[0]
        summary = top.get("summary", "").strip()
        src = top.get("source", "")
        if summary:
            seen.add(key)
            dataset.append({
                "question": f"What do verified notes say about {topic}?",
                "answer": f"{summary} (Source: {src})",
                "source": f"research:{top.get('grounding', 'unknown')}",
            })

    return dataset


def consolidate(
    traces_path: Path | str = DEFAULT_TRACES_PATH,
    notes_path: Path | str = DEFAULT_NOTES_PATH,
    weights_path: Optional[str] = "weights/model.pt",
    out_dir: Path | str = "v149_data/consolidation",
    min_examples: int = 5,
    steps: int = 20,
    lr: float = 1e-5,
) -> dict[str, Any]:
    """Prepare verified traces and (if weights exist & threshold met) run a gated update."""
    dataset = build_consolidation_dataset(traces_path=traces_path, notes_path=notes_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    snap_path = out / "dataset.jsonl"
    snap_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dataset) + ("\n" if dataset else ""),
        encoding="utf-8",
    )

    if len(dataset) < min_examples:
        return {
            "status": "queued",
            "reason": f"Need at least {min_examples} verified examples before rewriting neurons.",
            "examples": len(dataset),
            "dataset_path": str(snap_path),
            "weights_updated": False,
        }

    ckpt = Path(weights_path) if weights_path else None
    if ckpt is None or not ckpt.is_file():
        return {
            "status": "ready_no_weights",
            "reason": f"Collected {len(dataset)} verified examples, but no checkpoint found at '{weights_path}'.",
            "examples": len(dataset),
            "dataset_path": str(snap_path),
            "weights_updated": False,
        }

    import torch
    from v147.model import load, encode, loss, save
    from v148.train import should_promote
    from v148.eval import eval_relation_suite

    model, tok = load(str(ckpt))
    device = next(model.parameters()).device
    rows = [
        encode(model, tok, r["question"], r["answer"])
        for r in dataset
        if len(encode(model, tok, r["question"], r["answer"])) <= model.net.config["context"]
    ]
    if not rows:
        return {"status": "skipped", "reason": "All examples exceeded context length.", "weights_updated": False}

    def _measure() -> dict[str, Any]:
        model.eval()
        with torch.no_grad():
            mean_nll = sum(float(loss(model, [r])) for r in rows) / len(rows)
        rel = eval_relation_suite(model, tok, seed=2)
        fam_key = next((k for k in rel if "support" in k.lower() or "familiar" in k.lower()), None)
        nov_key = next((k for k in rel if "recomb" in k.lower() or "novel" in k.lower() or "new" in k.lower()), None)
        return {
            "mean": mean_nll,
            "relation_first": rel[fam_key]["exact"] if fam_key else 0,
            "novel_exact": rel[nov_key]["exact"] if nov_key else 0,
            "relations": rel,
        }

    before = _measure()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        val = loss(model, [rows[i % len(rows)]])
        val.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    after = _measure()
    promoted = should_promote(after, before, before["mean"])
    candidate_path = out / "candidate.pt"
    if promoted:
        save(candidate_path, model, tok, steps)

    return {
        "status": "promoted" if promoted else "rejected_regression_gate",
        "examples": len(rows),
        "steps": steps,
        "before_nll": round(before["mean"], 4),
        "after_nll": round(after["mean"], 4),
        "weights_updated": promoted,
        "candidate_path": str(candidate_path) if promoted else None,
        "dataset_path": str(snap_path),
        "device": str(device),
    }


def consolidate_lora(
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    traces_path: Path | str = DEFAULT_TRACES_PATH,
    notes_path: Path | str = DEFAULT_NOTES_PATH,
    out_dir: Path | str = "v149_data/lora_adapter",
    min_examples: int = 5,
    steps: int = 12,
    lr: float = 1e-4,
) -> dict[str, Any]:
    """Phase 4: Safe LoRA sleep consolidation for 1.5B HF models on Colab GPU.

    Only saves the LoRA adapter if post-update NLL strictly improves over baseline.
    """
    dataset = build_consolidation_dataset(traces_path=traces_path, notes_path=notes_path)
    if len(dataset) < min_examples:
        return {
            "status": "queued",
            "reason": f"Need at least {min_examples} verified examples before LoRA update.",
            "examples": len(dataset),
            "adapter_saved": False,
        }

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        return {
            "status": "unavailable",
            "reason": f"LoRA consolidation requires transformers + peft ({exc}).",
            "examples": len(dataset),
            "adapter_saved": False,
        }

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    lora_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(base, lora_cfg)

    encoded = []
    for row in dataset:
        text = f"Question: {row['question']}\nAnswer: {row['answer']}{tok.eos_token}"
        ids = tok(text, return_tensors="pt", truncation=True, max_length=256)["input_ids"].to(model.device)
        encoded.append(ids)

    def _eval_nll() -> float:
        model.eval()
        with torch.no_grad():
            losses = [float(model(input_ids=ids, labels=ids).loss) for ids in encoded]
        return sum(losses) / len(losses)

    before_nll = _eval_nll()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        ids = encoded[step % len(encoded)]
        loss_val = model(input_ids=ids, labels=ids).loss
        loss_val.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    after_nll = _eval_nll()
    promoted = after_nll < before_nll
    out = Path(out_dir)
    if promoted:
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out))

    return {
        "status": "promoted" if promoted else "rejected_no_improvement",
        "model_id": model_id,
        "examples": len(encoded),
        "steps": steps,
        "before_nll": round(before_nll, 4),
        "after_nll": round(after_nll, 4),
        "adapter_saved": promoted,
        "adapter_dir": str(out) if promoted else None,
    }
