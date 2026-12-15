"""Small tanh network trained on pair precedence. Pure Python CPU inference and fitting."""

import math
import random


def features(left, right, anchor, n):
    # No semantic identities or target edges. Preserve relative positions across lengths.
    a = (left - anchor) / n
    b = (right - anchor) / n
    return [1.0, float(left < anchor), float(right < anchor), a, b]


def predict(net, x):
    h = [
        math.tanh(sum(v * w for v, w in zip(x, row, strict=True)))
        for row in net["hidden"]
    ]
    score = sum(v * w for v, w in zip(h, net["output"], strict=True))
    return h, score


def train(pairs, seed=19):
    rng = random.Random(seed)
    net = {
        "hidden": [[rng.uniform(-0.4, 0.4) for _ in range(5)] for _ in range(8)],
        "output": [rng.uniform(-0.4, 0.4) for _ in range(8)],
    }
    order = list(pairs)
    for _ in range(180):
        rng.shuffle(order)
        for x, label in order:
            h, z = predict(net, x)
            error = label - 1 / (1 + math.exp(-max(-30, min(30, z))))
            for k, v in enumerate(h):
                delta = 0.09 * error * net["output"][k] * (1 - v * v)
                net["output"][k] += 0.09 * error * v
                for j, feature in enumerate(x):
                    net["hidden"][k][j] += delta * feature
    return net


def sort_cues(net, cues, anchor, n, layouts):
    """Require a confident, acyclic total order. Never guess an unseen layout."""
    wins = [0] * len(cues)
    for i, (left, _) in enumerate(cues):
        for j in range(i + 1, len(cues)):
            right = cues[j][0]
            x = features(left, right, anchor, n)
            if x[1:3] not in layouts:
                return None
            _, score = predict(net, x)
            if not math.isfinite(score) or abs(score) < 1.0:
                return None
            wins[i if score > 0 else j] += 1
    if sorted(wins) != list(range(len(cues))):
        return None
    return [cue for _, cue in sorted(zip(wins, cues), reverse=True)]
