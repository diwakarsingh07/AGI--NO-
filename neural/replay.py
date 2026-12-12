"""Rehearse independently checked mistakes and gate updates on fresh synthetic graphs."""

import json
import random
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

from neural.relations import experiment, load_relations, propose, query_logits


def adapt(agent, path, output, steps=40):
    if Path(path).resolve() == Path(output).resolve() or Path(output).exists():
        raise ValueError("Use a fresh candidate filename")
    model = load_relations(path)
    rows = agent.db.execute("""SELECT facts,question,verdict FROM inquiry_miss
                              ORDER BY id DESC LIMIT 32""")
    cases = [(json.loads(e), json.loads(q), v) for e, q, v in rows]
    if not cases:
        return {"accepted": False, "reason": "No verified mistakes to replay"}
    rng = random.Random(452)
    gate = [experiment(rng, n, 96) for n in (6, 9, 13)]

    @torch.inference_mode()
    def evaluate():
        errors = []
        for edges, seeds, truth in gate:
            logits = model(edges, seeds, seeds.shape[1])
            errors.append(int(((logits > 0) != truth.bool()).sum()))
        misses = sum(propose(model, facts, q) != answer for facts, q, answer in cases)
        return {"replay_misses": misses, "validation_errors": errors}

    before = evaluate()
    opt = torch.optim.Adam(model.parameters(), lr=0.0005)
    for i in range(steps):
        facts, q, answer = cases[i % len(cases)]
        labels = torch.tensor([answer == "YES", answer == "NO"], dtype=torch.float32)
        current = query_logits(model, facts, q)
        rehearsal = F.binary_cross_entropy_with_logits(current, labels)
        edges, seeds, truth = experiment(rng, 8, 16)
        baseline = F.binary_cross_entropy_with_logits(model(edges, seeds, 8), truth)
        opt.zero_grad(set_to_none=True)
        (rehearsal + baseline).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    after = evaluate()
    accepted = after["replay_misses"] < before["replay_misses"] and all(
        a <= b for a, b in zip(after["validation_errors"], before["validation_errors"])
    )
    if accepted:
        with tempfile.NamedTemporaryFile(dir=Path(output).parent, delete=False) as tmp:
            torch.save(
                {"weights": model.state_dict(), "before": before, "after": after}, tmp
            )
        try:
            Path(output).hardlink_to(tmp.name)
        finally:
            Path(tmp.name).unlink()
    return {"accepted": accepted, "before": before, "after": after, "cases": len(cases)}
