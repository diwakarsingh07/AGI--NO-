"""Phase 3: Compact pinned executive gating router (<= 10 MB RAM, router.bin)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .base_bus import FrozenBusIO
from .format_io import BUS_DIM, SIG_DIM, read_module_header, write_router_bin


def train_and_export_router(
    mod_paths_and_datasets: list[tuple[Path | str, list[dict[str, Any]]]],
    bus_io: FrozenBusIO,
    out_path: Path | str = "sovereign/artifacts/router.bin",
    halt_threshold: float = 0.85,
    steps: int = 250,
    seed: int = 7,
) -> dict[str, Any]:
    """Train router projection `bus[1024] -> signature[64]` aligned to module headers."""
    torch.manual_seed(seed)
    xs, target_sigs, true_idx = [], [], []
    headers = []
    for idx, (mpath, ds) in enumerate(mod_paths_and_datasets):
        hdr = read_module_header(mpath)
        headers.append(hdr)
        embs = bus_io.encode_batch([r["input"] for r in ds])
        sig = hdr["signature"]
        for e in embs:
            xs.append(e)
            target_sigs.append(sig)
            true_idx.append(idx)

    X = torch.from_numpy(np.stack(xs, axis=0))
    S = torch.from_numpy(np.stack(target_sigs, axis=0))
    Y_idx = torch.tensor(true_idx, dtype=torch.long)
    mod_sigs = torch.from_numpy(np.stack([h["signature"] for h in headers], axis=0))

    proj = nn.Linear(BUS_DIM, SIG_DIM, bias=True)
    nn.init.normal_(proj.weight, std=0.02)
    nn.init.zeros_(proj.bias)
    opt = torch.optim.AdamW(proj.parameters(), lr=5e-3, weight_decay=0.01)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        q = F.normalize(proj(X), dim=-1)
        cos_loss = (1.0 - (q * S).sum(dim=-1)).mean()
        logits = (q @ mod_sigs.T) * 8.0
        ce_loss = F.cross_entropy(logits, Y_idx)
        loss = cos_loss + ce_loss
        loss.backward()
        opt.step()

    t0 = time.perf_counter()
    with torch.no_grad():
        q = F.normalize(proj(X), dim=-1)
        preds = (q @ mod_sigs.T).argmax(dim=-1)
        acc = float((preds == Y_idx).float().mean().item())
    route_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(X))

    dest = write_router_bin(
        path=out_path,
        bus_contract_hash=bus_io.contract_hash,
        proj_w=proj.weight.detach().cpu().numpy(),
        proj_b=proj.bias.detach().cpu().numpy(),
        halt_threshold=halt_threshold,
    )
    return {
        "path": str(dest),
        "file_bytes": dest.stat().st_size,
        "modules_indexed": len(headers),
        "top1_accuracy": round(acc, 4),
        "avg_route_ms": round(route_ms, 5),
        "bus_contract_hash": bus_io.contract_hash,
    }
