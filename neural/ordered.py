"""Supervised edge selection with explicit ordered composition. No labels at inference."""

import argparse
import random

import torch
from torch import nn

from cognition.paths import claim, plan

FORMAT = "ordered-edges-v1"


def features(subject, relation, fact):
    # Keep matches on the two ends distinct, including for a reversed edge.
    a, key, b = fact
    return [float(a == subject), float(key == relation), float(b == subject)]


class EdgeReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.rank = nn.Sequential(nn.Linear(3, 12), nn.ReLU(), nn.Linear(12, 1))

    def forward(self, x):
        return self.rank(x).squeeze(-1)

    @torch.inference_mode()
    def answer(self, question, passages):
        path = plan(question)
        facts = [t for text in passages if (t := claim(text))]
        if not path or not facts:
            return "UNKNOWN"
        current, steps = path
        for key in steps:
            matrix = torch.tensor([features(current, key, f) for f in facts])
            logits = self(matrix).tolist()
            values = {f[2] for f, z in zip(facts, logits, strict=True) if z > 0}
            if not values:
                return "UNKNOWN"
            if len(values) > 1:
                return "CONFLICT"
            current = values.pop()
        return current


def train(seed=121, steps=400):
    # Generate independent positive, distractor, reversed and self-loop edges.
    rng = random.Random(seed)
    features_train = []
    labels = []
    for _ in range(4096):
        x, y, z = rng.sample(range(50), 3)
        relation = rng.randrange(4)
        head = rng.choice([x, y])
        role = rng.choice([relation, (relation + 1) % 4])
        tail = rng.choice([x, y, z])
        features_train.append(features(x, relation, (head, role, tail)))
        labels.append(float((head, role) == (x, relation)))
    samples = torch.tensor(features_train)
    targets = torch.tensor(labels)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = EdgeReader()
        opt = torch.optim.AdamW(model.parameters(), lr=0.02)
        for _ in range(steps):
            ids = torch.randint(len(labels), (64,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(samples[ids]), targets[ids]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


def save(model, path):
    with open(path, "xb") as f:
        torch.save({"format": FORMAT, "weights": model.state_dict()}, f)


def load(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT:
        raise ValueError("Expected ordered-edges-v1 checkpoint")
    model = EdgeReader()
    model.load_state_dict(data["weights"])
    return model.eval()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output")
    cli.add_argument("--seed", type=int, default=121)
    args = cli.parse_args()
    torch.set_num_threads(1)
    save(train(args.seed), args.output)
