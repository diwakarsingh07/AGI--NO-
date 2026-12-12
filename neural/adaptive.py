"""Small independent CPU regression heads, learned entirely from measured examples."""

import io

import torch
from torch import nn


def build():
    return nn.Sequential(
        nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
    )


def restore(blob):
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    model = build()
    model.load_state_dict(state["weights"])
    return model.eval(), state["inputs"], state["output"]


def fit(train, previous, steps, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor([list(a) for a, _ in train], dtype=torch.float32)
        y = torch.tensor([b for _, b in train], dtype=torch.float32)
        if previous:
            model, inputs, output = restore(previous)
        else:
            model = build()
            inputs = x.amax(dim=0).clamp_min(1)
            output = y.amax().clamp_min(1)
        x = x / inputs
        y = y / output
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=0.008 if not previous else 0.002)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(model(x).flatten(), y, beta=0.03)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        buff = io.BytesIO()
        torch.save(
            {"weights": model.state_dict(), "inputs": inputs, "output": output}, buff
        )
        return buff.getvalue()


@torch.inference_mode()
def predict(blob, values):
    model, inputs, output = restore(blob)
    x = torch.tensor(values, dtype=torch.float32)
    return (model(x / inputs).flatten() * output).clamp_min(0).tolist()
