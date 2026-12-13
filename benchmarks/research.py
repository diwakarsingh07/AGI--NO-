"""Run paired retrieval and answer experiments. Defaults to the development split."""

import argparse
import json
import platform
import resource
import time
from pathlib import Path

from benchmarks.dossiers import build, fingerprint, validate
from cognition.evidence import Index, read


def generate_answers(checkpoint, items, limit=12):
    """Cache the previous attention keys and values for each batch."""
    import torch

    from neural.cached import greedy
    from neural.trainer import load

    model, tok = load(checkpoint)
    encoded = []
    for question, context in items:
        prompt = (
            "Reply with one name, UNKNOWN if missing or CONFLICT if inconsistent.\n"
        )
        prompt += (
            "\n".join(text for _, text in context)
            + "\nQuestion: "
            + question
            + "\nAnswer:\n"
        )
        seq = [tok.bos] + tok.encode(prompt)
        if len(seq) + limit > model.config["context"]:
            raise ValueError(
                "Prompt exceeds model context. Use a longer-context checkpoint."
            )
        encoded.append(seq)
    output = [None] * len(items)
    with torch.inference_mode():
        ids = sorted(range(len(items)), key=lambda i: len(encoded[i]))
        for start in range(0, len(ids), 8):
            batch = ids[start : start + 8]
            begin = time.perf_counter()
            answers = greedy(model, tok, [encoded[i] for i in batch], limit)
            elapsed = (time.perf_counter() - begin) * 1000 / len(batch)
            for i, tokens in zip(batch, answers):
                output[i] = (tok.decode(tokens).strip(), elapsed)
    return output


def run(split="dev", checkpoint=None, selector=None):
    validate()
    docs, cases = build(split)
    idx = Index(docs)
    rows = []
    prompts = []
    try:
        for c in cases:
            for mode in ("none", "supplied", "lexical", "expanded"):
                begin = time.perf_counter()
                if mode == "none":
                    context = []
                elif mode == "supplied":
                    context = [(s, docs[s]) for s in c.supplied]
                elif mode == "lexical":
                    context = idx.lexical(c.question)
                else:
                    context = idx.expand(c.question)
                retrieved = time.perf_counter()
                answer, cited = read(c.question, context)
                end = time.perf_counter()
                supported = c.answer == answer and set(c.evidence) <= set(cited)
                rows.append(
                    {
                        "id": c.uid,
                        "domain": c.domain,
                        "category": c.category,
                        "mode": mode,
                        "question": c.question,
                        "expected": c.answer,
                        "required": c.evidence,
                        "passages": context,
                        "answer": answer,
                        "citations": cited,
                        "supported": supported,
                        "retrieval_ms": (retrieved - begin) * 1000,
                        "read_ms": (end - retrieved) * 1000,
                    }
                )
                prompts.append((c.question, context))
    finally:
        idx.close()
    if checkpoint:
        for row, (text, elapsed) in zip(
            rows, generate_answers(checkpoint, prompts), strict=True
        ):
            row.update(
                neural=text,
                neural_exact=text.casefold() == row["expected"].casefold(),
                batch_ms_per_example=elapsed,
            )
    if selector is not None:
        from neural.selector import select

        answers = select(
            selector, [(q, [body for _, body in ctx]) for q, ctx in prompts]
        )
        for row, prediction in zip(rows, answers, strict=True):
            row.update(
                selection=prediction, selection_exact=prediction == row["expected"]
            )
    stats = {}
    for mode in ("none", "supplied", "lexical", "expanded"):
        group = [r for r in rows if r["mode"] == mode]
        eligible = [r for r in group if r["category"] in ("direct", "multi")]
        totals = {
            key: sum(r["supported"] for r in group if r["category"] == key)
            for key in ("direct", "multi", "conflict", "missing")
        }
        stats[mode] = {
            "evidence_of_70": sum(
                set(r["required"]) <= set(dict(r["passages"])) for r in eligible
            ),
            "rule_reader": totals,
            "rule_total": sum(totals.values()),
            "p95_retrieval_ms": round(sorted(r["retrieval_ms"] for r in group)[94], 4),
        }
        if selector is not None:
            stats[mode]["selector_exact"] = sum(r["selection_exact"] for r in group)
            stats[mode]["selector_by_category"] = {
                key: sum(r["selection_exact"] for r in group if r["category"] == key)
                for key in totals
            }
        if checkpoint:
            stats[mode]["decoder_exact"] = sum(r["neural_exact"] for r in group)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "split": split,
        "dataset_sha256": fingerprint(docs, cases),
        "checkpoint": str(checkpoint) if checkpoint else None,
        "peak_process_mib": round(
            peak / (1024**2 if platform.system() == "Darwin" else 1024), 1
        ),
        "stats": stats,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "final"], default="dev")
    parser.add_argument("--checkpoint")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--selector",
        action="store_true",
        help="Train and compare the small neural reader",
    )
    args = parser.parse_args()
    if args.checkpoint:
        import torch

        torch.set_num_threads(2)
    selector = None
    if args.selector:
        import torch

        from neural.selector import train

        torch.set_num_threads(1)
        selector = train()
    result = run(args.split, args.checkpoint, selector)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2)
    result.pop("rows")
    print(json.dumps(result, indent=2))
