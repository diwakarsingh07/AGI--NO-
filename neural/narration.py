"""Train a small experimental free-text decoder over reports and optional user examples."""

import json
import random
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

from neural.tokenizer import Tokenizer
from neural.trainer import batch, generate, load
from neural.transformer import Decoder


def context(verdict, kind):
    return f"report {kind} {verdict}"


def examples():
    for kind, phrase in (("order", "comes before"), ("size", "is smaller than")):
        answers = {
            "YES": f"The first item {phrase} the second.",
            "NO": "The first item does not precede the second in this comparison.",
            "CONTRADICTION": "There is a cycle. I need a corrected observation.",
            "UNKNOWN": "I need more evidence to compare these items.",
        }
        for answer, description in answers.items():
            yield context(answer, kind), description


def train_text(path, steps=250, corpus=None):
    if not 1 <= steps <= 5000:
        raise ValueError("Use 1..5000 steps")
    rows = list(examples())
    if corpus:
        with open(corpus, encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                if not isinstance(row, dict) or not all(
                    isinstance(row.get(k), str) for k in ("prompt", "answer")
                ):
                    raise ValueError("Each row needs a text prompt and answer")
                rows.append((row["prompt"], row["answer"]))
    rng = random.Random(13)
    torch.manual_seed(13)
    # Add single examples twice to make their words eligible for the vocabulary.
    tok = Tokenizer.fit((s for pair in rows * 2 for s in pair), 512)
    model = Decoder(
        vocab=259 + len(tok.words), width=64, layers=2, heads=4, context=256
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    for row in rows:
        batch([row], tok, 256, "cpu")
    for _ in range(steps):
        x, y = batch(rng.choices(rows, k=8), tok, 256, "cpu")
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    output = Path(path)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        torch.save(
            {"config": model.config, "words": tok.words, "weights": model.state_dict()},
            tmp,
        )
    Path(tmp.name).replace(output)
    return {"text_examples": len(rows), "training_loss": loss.item()}


def draft(path, prompt):
    return generate(load(path), prompt, length=64)
