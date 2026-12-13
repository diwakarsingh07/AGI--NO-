"""Document-level next-token pretraining for the existing tied decoder."""

import argparse
import json
import random
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

from neural.tokenizer import Tokenizer
from neural.trainer import load
from neural.transformer import Decoder


def documents(folder):
    files = sorted(Path(folder).glob("*.txt"))
    if not files or sum(f.stat().st_size for f in files) > 8_000_000:
        raise ValueError("Use a nonempty folder with at most 8 MB of UTF-8 text")
    docs = [p.read_text(encoding="utf-8").strip() for p in files]
    if not all(docs):
        raise ValueError("Empty document")
    return docs


def fit(train, validation, output, steps=50, device="cpu", tiny=False, resume=None):
    out = Path(output)
    if out.exists() or not 1 <= steps <= 100000:
        raise ValueError("Choose a fresh checkpoint and 1..100000 steps")
    texts, held = documents(train), documents(validation)

    def paragraphs(docs):
        return {
            " ".join(s.casefold().split())
            for d in docs
            for s in d.split("\n\n")
            if s.strip()
        }

    if paragraphs(texts) & paragraphs(held):
        raise ValueError("Repeated paragraph across train and validation")
    rng = random.Random(37)
    torch.manual_seed(37)
    if resume:
        net, tok = load(resume)
    else:
        net = (
            Decoder(width=64, layers=2, heads=4, vocab=512, context=256)
            if tiny
            else Decoder()
        )
        tok = Tokenizer.fit(texts, net.config["vocab"])
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0001 if resume else 0.00035)
    width = min(128, net.config["context"])

    def blocks(docs):
        result = []
        for text in docs:
            seq = [tok.bos] + tok.encode(text) + [tok.eos]
            result.extend(seq[i : i + width + 1] for i in range(0, len(seq) - 1, width))
        return result

    training, checks = blocks(texts), blocks(held)

    def loss(rows):
        longest = max(map(len, rows))
        batch = torch.tensor(
            [x + [tok.pad] * (longest - len(x)) for x in rows], device=device
        )
        labels = batch[:, 1:].reshape(-1)
        total = F.cross_entropy(
            net(batch[:, :-1]).flatten(0, 1),
            labels,
            ignore_index=tok.pad,
            reduction="sum",
        )
        return total, sum(len(x) - 1 for x in rows)

    @torch.no_grad()
    def evaluate():
        net.eval()
        total = n = 0
        for i in range(0, len(checks), 4):
            part, k = loss(checks[i : i + 4])
            total += part.item()
            n += k
        return total / n

    initial = best = evaluate()
    chosen = 0
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        candidate = Path(tmp) / "best.pt"
        for step in range(1, steps + 1):
            net.train()
            opt.zero_grad(set_to_none=True)
            value, n = loss(rng.choices(training, k=2))
            (value / n).backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if step % 25 and step != steps:
                continue
            score = evaluate()
            print(f"step={step} validation_loss={score:.5f}", flush=True)
            if score < best:
                best, chosen = score, step
                torch.save(
                    {
                        "config": net.config,
                        "words": tok.words,
                        "weights": net.state_dict(),
                        "step": chosen,
                        "validation_loss": score,
                    },
                    candidate,
                )
        if chosen:
            out.hardlink_to(candidate)
    return {
        "parameters": sum(p.numel() for p in net.parameters()),
        "train_tokens": sum(len(x) - 1 for x in training),
        "initial_loss": initial,
        "best_loss": best,
        "step": chosen,
        "saved": bool(chosen),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("train", "validation", "output"):
        parser.add_argument(name)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--resume")
    print(json.dumps(fit(**vars(parser.parse_args())), indent=2))
