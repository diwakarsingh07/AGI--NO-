"""Phase 3: Dual-speed plasticity (SQLite Skill Library + 2MB LoRA delta + sleep distillation)."""
from __future__ import annotations

import json
import shutil
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .base_bus import FrozenBusIO
from .format_io import BUS_DIM, PAGE_ALIGN, read_module_header, write_module_bin
from .train_module import evaluate_module_on_disk


class SkillLibrary:
    """Instant episodic plasticity: caches every SymPy/GCC-verified solution in SQLite."""

    def __init__(self, db_path: Path | str = "sovereign/artifacts/skill_library.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._tx() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS skills (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    domain TEXT NOT NULL,
                    query TEXT NOT NULL,
                    solution TEXT NOT NULL,
                    verifier TEXT NOT NULL,
                    surprise REAL NOT NULL DEFAULT 1.0,
                    consolidated INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(skills)").fetchall()}
            if "surprise" not in cols:
                conn.execute("ALTER TABLE skills ADD COLUMN surprise REAL NOT NULL DEFAULT 1.0")

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def cache_verified(self, domain: str, query: str, solution: str, verifier: str, surprise: float = 1.0) -> int:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT INTO skills (domain, query, solution, verifier, surprise, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (domain, query.strip(), solution.strip(), verifier, max(1e-3, float(surprise)), ts),
            )
            return int(cur.lastrowid)

    def pending_for_sleep(self, domain: str | None = None) -> list[dict[str, Any]]:
        with self._tx() as conn:
            if domain:
                rows = conn.execute(
                    "SELECT * FROM skills WHERE consolidated = 0 AND domain = ? ORDER BY surprise DESC, id ASC",
                    (domain,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM skills WHERE consolidated = 0 ORDER BY surprise DESC, id ASC").fetchall()
        return [dict(r) for r in rows]

    def mark_consolidated(self, ids: list[int]) -> None:
        if not ids:
            return
        with self._tx() as conn:
            conn.executemany("UPDATE skills SET consolidated = 1 WHERE id = ?", [(i,) for i in ids])

    def stats(self) -> dict[str, int]:
        with self._tx() as conn:
            total = conn.execute("SELECT COUNT(*) FROM skills").fetchone()[0]
            pend = conn.execute("SELECT COUNT(*) FROM skills WHERE consolidated = 0").fetchone()[0]
        return {"total_skills": int(total), "pending_sleep": int(pend)}


def _read_mod_tensors(mod_path: Path | str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    hdr = read_module_header(mod_path)
    hid = hdr["hidden_dim"]
    raw = Path(mod_path).read_bytes()[PAGE_ALIGN:]
    off = 0
    w1_q = np.frombuffer(raw, dtype=np.int8, count=hid * BUS_DIM, offset=off).reshape(hid, BUS_DIM)
    off += hid * BUS_DIM
    s1 = np.frombuffer(raw, dtype=np.float32, count=hid, offset=off)
    off += hid * 4
    b1 = np.frombuffer(raw, dtype=np.float32, count=hid, offset=off).copy()
    off += hid * 4
    w2_q = np.frombuffer(raw, dtype=np.int8, count=BUS_DIM * hid, offset=off).reshape(BUS_DIM, hid)
    off += BUS_DIM * hid
    s2 = np.frombuffer(raw, dtype=np.float32, count=BUS_DIM, offset=off)
    off += BUS_DIM * 4
    b2 = np.frombuffer(raw, dtype=np.float32, count=BUS_DIM, offset=off).copy()
    off += BUS_DIM * 4
    halt_w = np.frombuffer(raw, dtype=np.float32, count=BUS_DIM, offset=off).copy()

    return hdr, {
        "w1": w1_q.astype(np.float32) * s1[:, None],
        "b1": b1,
        "w2": w2_q.astype(np.float32) * s2[:, None],
        "b2": b2,
        "halt_w": halt_w,
    }


def attach_fast_lora(
    mod_path: Path | str,
    new_examples: list[dict[str, str]],
    bus_io: FrozenBusIO,
    rank: int = 8,
    steps: int = 80,
) -> dict[str, Any]:
    """Attach a lightweight float32 LoRA delta directly to a .bin module without retraining parent weights."""
    import torch
    import torch.nn.functional as F

    hdr, t = _read_mod_tensors(mod_path)
    X = torch.from_numpy(bus_io.encode_batch([r["input"] for r in new_examples]))
    Y = torch.from_numpy(bus_io.encode_batch([r["output"] for r in new_examples]))

    w1 = torch.from_numpy(t["w1"])
    b1 = torch.from_numpy(t["b1"])
    w2 = torch.from_numpy(t["w2"])
    b2 = torch.from_numpy(t["b2"])

    lora_a = torch.randn(rank, BUS_DIM) * 0.01
    lora_b = torch.zeros(BUS_DIM, rank)
    lora_a.requires_grad_(True)
    lora_b.requires_grad_(True)
    opt = torch.optim.AdamW([lora_a, lora_b], lr=5e-3)
    rscale = float(hdr["residual_scale"])
    lscale = 1.0

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        xn = X * torch.rsqrt((X * X).mean(dim=-1, keepdim=True) + 1e-6)
        h = F.silu(xn @ w1.T + b1)
        base_d = h @ w2.T + b2
        lora_d = lscale * ((xn @ lora_a.T) @ lora_b.T)
        pred = X + rscale * (base_d + lora_d)
        nm = pred.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        pred = pred * (nm.clamp(min=0.5, max=2.0) / nm)
        loss = (1.0 - F.cosine_similarity(pred, Y, dim=-1)).mean()
        loss.backward()
        opt.step()

    out_with_lora = Path(mod_path).with_suffix(".lora.bin")
    write_module_bin(
        path=out_with_lora,
        mod_id=hdr["mod_id"],
        domain_id=hdr["domain_id"],
        name=hdr["name"],
        bus_contract_hash=hdr["bus_contract_hash"],
        w1=t["w1"],
        b1=t["b1"],
        w2=t["w2"],
        b2=t["b2"],
        halt_w=t["halt_w"],
        halt_bias=hdr["halt_bias"],
        residual_scale=rscale,
        signature=hdr["signature"],
        lora_a=lora_a.detach().numpy(),
        lora_b=lora_b.detach().numpy(),
        lora_scale=lscale,
    )
    delta_bytes = (rank * BUS_DIM + BUS_DIM * rank + 1) * 4
    return {
        "lora_bin_path": str(out_with_lora),
        "lora_rank": rank,
        "lora_delta_bytes": delta_bytes,
        "final_loss": round(float(loss.detach().item()), 4),
    }


def sleep_consolidate_module(
    mod_path: Path | str,
    base_eval_ds: list[dict[str, Any]],
    new_verified_ds: list[dict[str, Any]],
    bus_io: FrozenBusIO,
    max_regression: float = 0.01,
    steps: int = 80,
    ewc_lambda: float = 0.5,
) -> dict[str, Any]:
    """Sleep daemon: distill new verified traces with Online EWC + regression gate."""
    import torch
    import torch.nn.functional as F
    from .cara_upgrades import compute_diagonal_fisher, ewc_penalty

    src = Path(mod_path)
    before_eval = evaluate_module_on_disk(src, base_eval_ds, bus_io)
    hdr, t = _read_mod_tensors(src)

    Xb = torch.from_numpy(bus_io.encode_batch([r["input"] for r in base_eval_ds]))
    Yb = torch.from_numpy(bus_io.encode_batch([r["output"] for r in base_eval_ds]))
    combined = list(base_eval_ds) + list(new_verified_ds)
    X = torch.from_numpy(bus_io.encode_batch([r["input"] for r in combined]))
    Y = torch.from_numpy(bus_io.encode_batch([r["output"] for r in combined]))

    w1 = torch.nn.Parameter(torch.from_numpy(t["w1"].copy()))
    b1 = torch.nn.Parameter(torch.from_numpy(t["b1"].copy()))
    w2 = torch.nn.Parameter(torch.from_numpy(t["w2"].copy()))
    b2 = torch.nn.Parameter(torch.from_numpy(t["b2"].copy()))
    params = [w1, b1, w2, b2]
    anchors = [p.detach().clone() for p in params]
    rscale = float(hdr["residual_scale"])

    def _base_loss() -> torch.Tensor:
        xn = Xb * torch.rsqrt((Xb * Xb).mean(dim=-1, keepdim=True) + 1e-6)
        h = F.silu(xn @ w1.T + b1)
        pred = Xb + rscale * (h @ w2.T + b2)
        nm = pred.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        pred = pred * (nm.clamp(min=0.5, max=2.0) / nm)
        return (1.0 - F.cosine_similarity(pred, Yb, dim=-1)).mean()

    fisher = compute_diagonal_fisher(params, _base_loss, samples=1)
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.01)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        xn = X * torch.rsqrt((X * X).mean(dim=-1, keepdim=True) + 1e-6)
        h = F.silu(xn @ w1.T + b1)
        pred = X + rscale * (h @ w2.T + b2)
        nm = pred.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        pred = pred * (nm.clamp(min=0.5, max=2.0) / nm)
        loss = (1.0 - F.cosine_similarity(pred, Y, dim=-1)).mean() + ewc_lambda * ewc_penalty(params, anchors, fisher)
        loss.backward()
        opt.step()

    cand = src.with_suffix(".cand.bin")
    write_module_bin(
        path=cand,
        mod_id=hdr["mod_id"],
        domain_id=hdr["domain_id"],
        name=hdr["name"],
        bus_contract_hash=hdr["bus_contract_hash"],
        w1=w1.detach().numpy(),
        b1=b1.detach().numpy(),
        w2=w2.detach().numpy(),
        b2=b2.detach().numpy(),
        halt_w=t["halt_w"],
        halt_bias=hdr["halt_bias"],
        residual_scale=rscale,
        signature=hdr["signature"],
    )
    after_eval = evaluate_module_on_disk(cand, base_eval_ds, bus_io)
    promoted = after_eval["int8_eval_cosine"] >= (before_eval["int8_eval_cosine"] - max_regression)
    if promoted:
        bak = src.with_suffix(".bak")
        shutil.copy2(src, bak)
        cand.replace(src)
    else:
        cand.unlink(missing_ok=True)

    return {
        "module": hdr["name"],
        "promoted": promoted,
        "before_cosine": before_eval["int8_eval_cosine"],
        "after_cosine": after_eval["int8_eval_cosine"],
        "new_traces_distilled": len(new_verified_ds),
    }
