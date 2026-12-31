"""Phase 2: Train real residual MLP specialist modules strictly inside the frozen bus contract."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .base_bus import FrozenBusIO
from .format_io import BUS_DIM, SIG_DIM, write_module_bin


def _rms_norm_torch(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6)


def _clamp_norm_torch(x: torch.Tensor, min_n: float = 0.5, max_n: float = 2.0) -> torch.Tensor:
    nm = x.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    target = nm.clamp(min=min_n, max=max_n)
    return x * (target / nm)


def train_specialist_module(
    mod_id: int,
    domain_id: int,
    name: str,
    dataset: list[dict[str, Any]],
    bus_io: FrozenBusIO,
    out_path: Path | str,
    hidden_dim: int = 256,
    residual_scale: float = 0.35,
    steps: int = 220,
    seed: int = 100,
) -> dict[str, Any]:
    """Train a residual int8 adapter bus_in[1024] -> bus_out[1024] + halt neuron."""
    torch.manual_seed(seed + mod_id)
    rng = np.random.default_rng(seed + mod_id)

    inputs_txt = [r["input"] for r in dataset]
    targets_txt = [r["output"] for r in dataset]
    X_np = bus_io.encode_batch(inputs_txt)
    Y_np = bus_io.encode_batch(targets_txt)

    X = torch.from_numpy(X_np)
    Y = torch.from_numpy(Y_np)

    # Compact domain signature in SIG_DIM space (deterministic projection of mean input bus)
    mean_x = X_np.mean(axis=0)
    mean_x = mean_x / max(1e-8, float(np.linalg.norm(mean_x)))
    sig_blocks = mean_x.reshape(SIG_DIM, BUS_DIM // SIG_DIM).mean(axis=1)
    sig_norm = float(np.linalg.norm(sig_blocks))
    signature = (sig_blocks / max(1e-8, sig_norm)).astype(np.float32)

    w1 = nn.Linear(BUS_DIM, hidden_dim, bias=True)
    w2 = nn.Linear(hidden_dim, BUS_DIM, bias=True)
    halt = nn.Linear(BUS_DIM, 1, bias=True)
    nn.init.normal_(w1.weight, std=0.02)
    nn.init.zeros_(w1.bias)
    nn.init.normal_(w2.weight, std=0.01)
    nn.init.zeros_(w2.bias)
    nn.init.zeros_(halt.weight)
    nn.init.constant_(halt.bias, -1.0)

    opt = torch.optim.AdamW(list(w1.parameters()) + list(w2.parameters()) + list(halt.parameters()), lr=3e-3, weight_decay=0.01)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        h = F.silu(w1(_rms_norm_torch(X)))
        y_pred = _clamp_norm_torch(X + residual_scale * w2(h))
        # Target directional alignment on the frozen bus
        cos_loss = (1.0 - F.cosine_similarity(y_pred, Y, dim=-1)).mean()
        # Halt neuron fires high on aligned target outputs, low on raw unrefined inputs
        pos_conf = torch.sigmoid(halt(y_pred.detach()))
        neg_conf = torch.sigmoid(halt(X))
        halt_loss = F.binary_cross_entropy(pos_conf, torch.ones_like(pos_conf) * 0.96) + \
                    F.binary_cross_entropy(neg_conf, torch.ones_like(neg_conf) * 0.15)
        loss = cos_loss + 0.25 * halt_loss
        loss.backward()
        opt.step()

    with torch.no_grad():
        h = F.silu(w1(_rms_norm_torch(X)))
        y_pred = _clamp_norm_torch(X + residual_scale * w2(h))
        base_cos = float(F.cosine_similarity(X, Y, dim=-1).mean().item())
        after_cos = float(F.cosine_similarity(y_pred, Y, dim=-1).mean().item())
        mean_halt_pos = float(torch.sigmoid(halt(y_pred)).mean().item())

    # Random negative signature margin check
    noise_x = rng.normal(0, 1, size=(16, BUS_DIM)).astype(np.float32)
    noise_x /= np.linalg.norm(noise_x, axis=1, keepdims=True)
    with torch.no_grad():
        mean_halt_neg = float(torch.sigmoid(halt(torch.from_numpy(noise_x))).mean().item())

    dest = write_module_bin(
        path=out_path,
        mod_id=mod_id,
        domain_id=domain_id,
        name=name,
        bus_contract_hash=bus_io.contract_hash,
        w1=w1.weight.detach().cpu().numpy(),
        b1=w1.bias.detach().cpu().numpy(),
        w2=w2.weight.detach().cpu().numpy(),
        b2=w2.bias.detach().cpu().numpy(),
        halt_w=halt.weight.detach().cpu().numpy().reshape(BUS_DIM),
        halt_bias=float(halt.bias.detach().cpu().item()),
        residual_scale=residual_scale,
        signature=signature,
    )

    return {
        "name": name,
        "mod_id": mod_id,
        "domain_id": domain_id,
        "path": str(dest),
        "file_bytes": dest.stat().st_size,
        "hidden_dim": hidden_dim,
        "examples": len(dataset),
        "cosine_before": round(base_cos, 4),
        "cosine_after": round(after_cos, 4),
        "cosine_gain": round(after_cos - base_cos, 4),
        "halt_pos": round(mean_halt_pos, 4),
        "halt_neg": round(mean_halt_neg, 4),
        "bus_contract_hash": bus_io.contract_hash,
    }


def evaluate_module_on_disk(
    mod_path: Path | str,
    dataset: list[dict[str, Any]],
    bus_io: FrozenBusIO,
) -> dict[str, Any]:
    """Evaluate an int8 .bin module directly from disk (verifies quantization + zero forgetting)."""
    from .format_io import PAGE_ALIGN, read_module_header

    hdr = read_module_header(mod_path)
    hid = hdr["hidden_dim"]
    raw = Path(mod_path).read_bytes()[PAGE_ALIGN:]
    off = 0
    w1_q = np.frombuffer(raw, dtype=np.int8, count=hid * BUS_DIM, offset=off).reshape(hid, BUS_DIM)
    off += hid * BUS_DIM
    s1 = np.frombuffer(raw, dtype=np.float32, count=hid, offset=off)
    off += hid * 4
    b1 = np.frombuffer(raw, dtype=np.float32, count=hid, offset=off)
    off += hid * 4
    w2_q = np.frombuffer(raw, dtype=np.int8, count=BUS_DIM * hid, offset=off).reshape(BUS_DIM, hid)
    off += BUS_DIM * hid
    s2 = np.frombuffer(raw, dtype=np.float32, count=BUS_DIM, offset=off)
    off += BUS_DIM * 4
    b2 = np.frombuffer(raw, dtype=np.float32, count=BUS_DIM, offset=off)

    w1 = w1_q.astype(np.float32) * s1[:, None]
    w2 = w2_q.astype(np.float32) * s2[:, None]

    X = bus_io.encode_batch([r["input"] for r in dataset])
    Y = bus_io.encode_batch([r["output"] for r in dataset])

    rms = np.sqrt(np.mean(X * X, axis=1, keepdims=True) + 1e-6)
    xn = X / rms
    h_pre = xn @ w1.T + b1
    h = np.where(h_pre > -20, h_pre / (1.0 + np.exp(-np.clip(h_pre, -20, 20))), 0.0)
    pred = X + hdr["residual_scale"] * (h @ w2.T + b2)
    nm = np.linalg.norm(pred, axis=1, keepdims=True)
    target = np.clip(nm, 0.5, 2.0)
    pred = pred * (target / np.maximum(nm, 1e-6))

    cos = float(np.mean(np.sum(pred * Y, axis=1) / (np.linalg.norm(pred, axis=1) * np.linalg.norm(Y, axis=1) + 1e-8)))
    return {"name": hdr["name"], "int8_eval_cosine": round(cos, 4), "examples": len(dataset)}


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
