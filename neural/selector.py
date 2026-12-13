"""Train an extractive answer selector from scratch on separate fictional records."""

import random
import re

import torch
from torch import nn
from torch.nn import functional as F


def example(rng, hard=False):
    # Training entities are disjoint from both evaluation splits.
    x, y, z, u, v, w, t, b = rng.sample([f"L{n}" for n in range(50)], 8)
    r, s, d = rng.sample(
        ["author", "maker", "designer", "owner", "keeper", "manager"], 3
    )
    kind = rng.randrange(4)
    facts = [(x, d, u), (v, r, w)]
    question = f"Give the {r} for {x}?"
    answer = y
    if kind != 0:
        facts.append((x, r, y))
    if kind == 0:
        answer = "UNKNOWN"
    if kind == 2:
        facts.append((x, r, t))
        answer = "CONFLICT"
    if kind == 3:
        facts.extend([(y, s, z), (y, d, b)])
        question = f"Give the {s} of the {r} for {x}?"
        answer = z
    if hard:
        if rng.random() < 0.45:
            facts.remove((v, r, w))
        if kind == 3:
            if rng.random() < 0.65:
                facts.append((u, s, w))
            if rng.random() < 0.5:
                facts.remove((y, d, b))
            draw = rng.random()
            if draw < 0.25:
                facts.remove((y, s, z))
                answer = "UNKNOWN"
            elif draw < 0.55:
                facts.append((y, s, t))
                answer = "CONFLICT"
        for j in range(rng.randrange(4)):
            facts.append((f"M{j}", rng.choice([r, s, d]), f"N{j}"))
    rng.shuffle(facts)
    return (
        question,
        [
            f"{a} has {b} as its {rel}."
            if rng.randrange(2)
            else f"The {rel} for {a} is {b}."
            for a, rel, b in facts
        ],
        answer,
    )


def encode(question, docs):
    # Indicators describe word overlap, never the expected category or answer.
    tokens = [re.findall(r"\w+", s) for s in docs]
    q = set(re.findall(r"\w+", question))

    def is_name(w):
        return w[0].isupper() and w not in {
            "The",
            "For",
            "Give",
            "Name",
            "What",
            "Which",
        }

    names = sorted({w for row in tokens for w in row if is_name(w)})

    # Inverted index for propagating question matches through one shared name.
    def info(row):
        return [w for w in row if is_name(w)]

    def common(row):
        return set(row) & q - {
            "the",
            "for",
            "of",
            "as",
            "its",
            "is",
            "a",
            "The",
            "with",
        }

    vectors = []
    for name in names:
        connected = [row for row in tokens if name in row]
        peers = {w for row in connected for w in info(row) if w != name}
        nearby = [row for row in tokens if peers.intersection(row) and name not in row]
        vectors.append(
            [
                int(name in q),
                len(connected),
                len(peers & q),
                max((len(common(row)) for row in connected), default=0),
                max((len(common(row)) for row in nearby), default=0),
                sum(any(is_name(w) and w in q for w in row) for row in nearby),
                len(nearby),
            ]
        )
    return names, vectors


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(7, 32), nn.ReLU(), nn.Linear(32, 24), nn.ReLU()
        )
        self.pick = nn.Linear(24, 1)
        self.special = nn.Sequential(nn.Linear(24, 24), nn.ReLU(), nn.Linear(24, 2))

    def forward(self, x, mask):
        emb = self.encode(x) * mask.unsqueeze(-1)
        scores = self.pick(emb).squeeze(-1).masked_fill(~mask, -1e6)
        return torch.cat([self.special(emb.sum(1)), scores], dim=1)


def batch(items):
    cases = [encode(q, docs) for q, docs in items]
    length = max(1, max(len(names) for names, _ in cases))
    x = torch.tensor(
        [rows + [[0] * 7] * (length - len(rows)) for _, rows in cases],
        dtype=torch.float32,
    )
    labels = [["UNKNOWN", "CONFLICT"] + names for names, _ in cases]
    return x, x[:, :, 1] > 0, labels


def train(steps=400, hard=True):
    rng = random.Random(121)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(121)
        net = Selector()
        opt = torch.optim.AdamW(net.parameters(), lr=0.008)
        data = [example(rng, hard) for _ in range(4096 if hard else 2048)]
        x, mask, labels = batch([(q, docs) for q, docs, _ in data])
        targets = torch.tensor(
            [names.index(answer) for names, (_, _, answer) in zip(labels, data)]
        )
        for _ in range(steps):
            take = torch.randint(len(data), (64,))
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x[take], mask[take]), targets[take])
            loss.backward()
            opt.step()
        return net.eval()


@torch.inference_mode()
def select(net, items):
    x, mask, labels = batch(items)
    return [
        names[index] for names, index in zip(labels, net(x, mask).argmax(1).tolist())
    ]


def save(net, path):
    with open(path, "xb") as out:
        torch.save(net.state_dict(), out)


def load(path):
    net = Selector()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    args = parser.parse_args()
    torch.set_num_threads(1)
    save(train(), args.output)
