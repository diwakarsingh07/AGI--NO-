"""Learn a shared message-passing update from ordering experiments."""

import itertools
import random
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class Relations(nn.Module):
    def __init__(self, width=12):
        super().__init__()
        self.message = nn.Linear(width, width, bias=False)
        self.update = nn.Sequential(
            nn.Linear(2 * width + 1, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
        )
        self.score = nn.Linear(width, 1)

    def forward(self, edges, starts, rounds):
        # One seed indicator per query. Message direction follows the raw facts.
        seed = starts.unsqueeze(-1)
        hidden = seed.new_zeros(*starts.shape, self.message.in_features)
        for _ in range(rounds):
            incoming = torch.bmm(edges.transpose(1, 2), self.message(hidden))
            hidden = self.update(torch.cat((seed, hidden, incoming), dim=-1))
        return self.score(hidden).squeeze(-1)


def experiment(rng, size, count):
    """Generate shuffled chains, disconnected segments and branching DAGs."""
    edges = torch.zeros(count, size, size)
    starts = torch.zeros(count, size)
    labels = torch.zeros(count, size)
    for batch in range(count):
        ids = rng.sample(range(size), size)
        links = list(itertools.pairwise(ids))
        if batch % 3:
            links = [pair for pair in links if rng.random() > 0.25]
        if batch % 3 == 2:
            links.extend(
                (a, b)
                for i, a in enumerate(ids)
                for b in ids[i + 2 :]
                if rng.random() < 0.15
            )
        root = rng.choice(ids)
        starts[batch, root] = 1
        reached = {root}
        for a in ids:
            for src, dst in links:
                if src == a:
                    edges[batch, src, dst] = 1
                    if src in reached:
                        reached.add(dst)
        labels[batch, list(reached)] = 1
    return edges, starts, labels


def train_relations(steps=300, seed=7):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = Relations()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    validation = experiment(random.Random(seed + 900), 6, 96)
    best = None
    for step in range(1, steps + 1):
        n = rng.choice((3, 4, 5, 6))
        edges, starts, labels = experiment(rng, n, 32)
        opt.zero_grad(set_to_none=True)
        logits = model(edges, starts, n)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 25 == 0 or step == steps:
            with torch.no_grad():
                a, b, y = validation
                raw = model(a, b, 6)
                error = F.binary_cross_entropy_with_logits(raw, y).item()
                hit = ((raw > 0) == y.bool()).float().mean().item()
            if best is None or error < best["loss"]:
                best = {
                    "loss": error,
                    "accuracy": hit,
                    "step": step,
                    "weights": {k: v.clone() for k, v in model.state_dict().items()},
                }
    model.load_state_dict(best["weights"])
    return model.eval(), best


def query_logits(model, facts, query):
    a, b = query
    names = sorted({a, b}.union(*facts))
    if len(names) > 64:
        raise ValueError("Maximum 64 entities per investigation")
    ids = {name: i for i, name in enumerate(names)}
    n = len(names)
    edges = torch.zeros(1, n, n)
    for left, right in facts:
        edges[0, ids[left], ids[right]] = 1
    seed = torch.zeros(2, n)
    seed[0, ids[a]] = seed[1, ids[b]] = 1
    raw = model(edges.expand(2, -1, -1), seed, n)
    return torch.stack([raw[0, ids[b]], raw[1, ids[a]]])


@torch.inference_mode()
def propose(model, facts, query):
    forward, reverse = query_logits(model, facts, query).tolist()
    a, b = query
    if a == b:
        return "NO"
    return {
        (True, False): "YES",
        (False, True): "NO",
        (False, False): "UNKNOWN",
        (True, True): "CONTRADICTION",
    }[forward > 0, reverse > 0]


def save_relations(path, steps=300, seed=7):
    if not 1 <= steps <= 5000:
        raise ValueError("Use 1..5000 steps")
    model, checkpoint = train_relations(steps, seed)
    output = Path(path)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        torch.save(checkpoint, tmp)
    Path(tmp.name).replace(output)
    return {
        "step": checkpoint["step"],
        "validation_accuracy": checkpoint["accuracy"],
        "weights": sum(p.numel() for p in model.parameters()),
    }


def load_relations(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = Relations()
    model.load_state_dict(checkpoint["weights"])
    return model.eval()
