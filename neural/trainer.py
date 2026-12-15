"""Train on local JSONL prompt/answer pairs, keeping the lowest validation loss."""

import argparse
import json
import random
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

from neural.tokenizer import Tokenizer
from neural.transformer import Decoder


def read(path):
    with open(path, encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            yield row["prompt"], row["answer"]


def batch(rows, tok, context, device):
    encoded = []
    for prompt, answer in rows:
        prefix = [tok.bos] + tok.encode(prompt + "\n")
        target = tok.encode(answer) + [tok.eos]
        if len(prefix) + len(target) - 1 > context:
            raise ValueError("Example exceeds context")
        encoded.append((prefix + target[:-1], [-100] * (len(prefix) - 1) + target))
    length = max(len(x) for x, _ in encoded)
    x = [a + [tok.pad] * (length - len(a)) for a, _ in encoded]
    y = [b + [-100] * (length - len(b)) for _, b in encoded]
    return torch.tensor(x, device=device), torch.tensor(y, device=device)


def train(
    train_file, validation, output, steps=100, tiny=False, device="cpu", resume=None
):
    if steps < 1:
        raise ValueError("Positive training steps required")
    if resume and (tiny or Path(output).exists()):
        raise ValueError(
            "Resume uses the saved architecture and requires a new output path"
        )
    torch.manual_seed(7)
    rng = random.Random(7)
    examples = list(read(train_file))
    held = list(read(validation))
    if (
        not held
        or not examples
        or {p for p, _ in examples}.intersection(p for p, _ in held)
    ):
        raise ValueError("Use nonempty splits with disjoint prompts")
    config = (
        {"width": 64, "heads": 4, "layers": 2, "context": 256, "vocab": 512}
        if tiny
        else {}
    )
    if resume:
        model, tok = load(resume)
        model.to(device)
    else:
        tok = Tokenizer.fit(
            (s for row in examples for s in row), config.get("vocab", 8192)
        )
        model = Decoder(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001 if resume else 0.0005)
    context = model.config["context"]
    best = float("inf")
    output = Path(output)
    published = False

    def loss(rows):
        x, y = batch(rows, tok, context, device)
        return F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="sum"), (
            y != -100
        ).sum()

    @torch.no_grad()
    def validate():
        model.eval()
        scores = [loss(held[i : i + 4]) for i in range(0, len(held), 4)]
        return sum(v.item() for v, _ in scores) / sum(n.item() for _, n in scores)

    if resume:
        best = validate()
        print(f"step=0 validation_loss={best:.5f}")
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, count = loss(rng.choices(examples, k=4))
        (total / count).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 25 and step != steps:
            continue
        score = validate()
        print(f"step={step} validation_loss={score:.5f}")
        if score < best:
            best = score
            with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
                torch.save(
                    {
                        "config": model.config,
                        "words": tok.words,
                        "weights": model.state_dict(),
                        "validation_loss": best,
                        "step": step,
                    },
                    tmp,
                )
            if resume and not published:
                try:
                    output.hardlink_to(tmp.name)
                finally:
                    Path(tmp.name).unlink()
                published = True
            else:
                Path(tmp.name).replace(output)
    return best


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = Decoder(**saved["config"])
    model.load_state_dict(saved["weights"])
    return model.eval(), Tokenizer(saved["words"])


@torch.inference_mode()
def generate(path, prompt, length=48):
    model, tok = path if isinstance(path, tuple) else load(path)
    ids = [tok.bos] + tok.encode(prompt + "\n")
    start = len(ids)
    context = model.config["context"]
    for _ in range(length):
        logits = model(torch.tensor([ids[-context:]]))[0, -1, : 259 + len(tok.words)]
        token = int(logits[2:].argmax()) + 2
        if token == tok.eos:
            break
        ids.append(token)
    return tok.decode(ids[start:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("train_file", "validation", "output"):
        parser.add_argument(name)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--resume", help="fine-tune an existing tokenizer and model into a new file"
    )
    train(**vars(parser.parse_args()))
