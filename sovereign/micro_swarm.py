"""Laptop Micro-Testbed: 10,000 INDEPENDENT trained models x 200 int8 params = 2M params (~2 MB, L3 cache).

Each model m in [0..9999] is its own 200-parameter MLP:
  W1[10, 16] (160) + B1[10] (10) + W2[3, 10] (30) = 200 parameters exact.
Models are trained independently in RAM-safe chunks with ZERO cross-model weight sharing
(0.0% catastrophic forgetting between models) on 10,000 distinct held-out micro-tasks.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np


class MicroSwarm10K:
    """10,000 separate 200-parameter int8 models packed into ~2.0 MB contiguous RAM."""

    def __init__(self, num_units: int = 10_000, params_per_unit: int = 200, in_dim: int = 16, seed: int = 7) -> None:
        if in_dim != 16 or params_per_unit != 200:
            raise ValueError("MicroSwarm10K uses fixed 16-dim IO with exact 200 params per unit.")
        rng = np.random.default_rng(seed)
        self.num_units = num_units
        self.params_per_unit = params_per_unit
        self.in_dim = in_dim

        self.weights = rng.integers(-64, 65, size=(num_units, params_per_unit), dtype=np.int8)
        self.scales = np.full(num_units, 1.0 / 127.0, dtype=np.float32)
        sigs = rng.normal(0, 1, size=(num_units, in_dim)).astype(np.float32)
        sigs /= np.linalg.norm(sigs, axis=1, keepdims=True)
        self.sigs = sigs

    def memory_bytes(self) -> int:
        return int(self.weights.nbytes)

    def predict_unit(self, unit_id: int, x: np.ndarray) -> np.ndarray:
        """Run one specific 200-param specialist model by ID."""
        xv = np.asarray(x, dtype=np.float32).reshape(self.in_dim)
        raw = self.weights[unit_id].astype(np.float32) * self.scales[unit_id]
        w1 = raw[:160].reshape(10, 16)
        b1 = raw[160:170]
        w2 = raw[170:200].reshape(3, 10)
        return w2 @ np.tanh(w1 @ xv + b1)

    def step(self, x: np.ndarray, top_k: int = 5) -> dict[str, Any]:
        t0 = time.perf_counter()
        xv = np.asarray(x, dtype=np.float32).reshape(self.in_dim)
        scores = self.sigs @ xv
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

        out = np.zeros(3, dtype=np.float32)
        for idx in top_idx:
            out += self.predict_unit(int(idx), xv)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "num_units": self.num_units,
            "total_params": self.num_units * self.params_per_unit,
            "weight_bytes_int8": self.memory_bytes(),
            "active_units": [int(i) for i in top_idx],
            "output": [round(float(v), 5) for v in out],
            "elapsed_ms": round(elapsed_ms, 4),
        }

    def save(self, path: Path | str) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dest, weights=self.weights, scales=self.scales, sigs=self.sigs)
        return dest

    @classmethod
    def load(cls, path: Path | str) -> "MicroSwarm10K":
        data = np.load(Path(path))
        w = data["weights"]
        obj = cls(num_units=int(w.shape[0]), params_per_unit=int(w.shape[1]), in_dim=int(data["sigs"].shape[1]))
        obj.weights = w.astype(np.int8)
        obj.scales = data["scales"].astype(np.float32)
        obj.sigs = data["sigs"].astype(np.float32)
        return obj


def _make_distinct_targets(
    u_start: int,
    u_end: int,
    x_data: np.ndarray,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate unique grounded nonlinear micro-task targets Y[U, N, 3] per model u."""
    n_u = u_end - u_start
    n_s = x_data.shape[0]
    rng = np.random.default_rng(seed + u_start)

    # Every model gets its own unique task weights across linear + nonlinear basis terms
    a = rng.uniform(-0.8, 0.8, size=(n_u, 16, 3)).astype(np.float32)
    b = rng.uniform(-0.4, 0.4, size=(n_u, 3)).astype(np.float32)
    idx_nl = rng.integers(0, 16, size=(n_u, 3))

    # Linear component: [U, N, 3]
    y = np.einsum("nd,udc->unc", x_data, a)
    # Add distinct per-model nonlinear term (tanh/square) so units must learn nonlinear MLPs
    for c in range(3):
        selected = x_data[:, idx_nl[:, c]].T  # [U, N]
        y[:, :, c] += b[:, c : c + 1] * np.tanh(selected * 1.5)
    # Normalize target scale cleanly so int8 quantization stays sharp
    y = np.tanh(y * 0.5).astype(np.float32)
    return y, a[:, :, 0]  # second return used as natural domain signature


def train_all_10k_models(
    num_units: int = 10_000,
    chunk_size: int = 1000,
    steps: int = 100,
    n_train: int = 24,
    n_test: int = 12,
    lr: float = 0.04,
    out_path: Path | str = "sovereign/artifacts/swarm_10k_trained.npz",
    seed: int = 123,
) -> tuple[MicroSwarm10K, dict[str, Any]]:
    """Train ALL 10,000 independent 200-param models in RAM-safe chunks and quantize to int8."""
    import torch

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    X_train_np = rng.normal(0, 0.6, size=(n_train, 16)).astype(np.float32)
    X_test_np = rng.normal(0, 0.6, size=(n_test, 16)).astype(np.float32)
    X_tr = torch.from_numpy(X_train_np)  # [N, 16]
    X_te = torch.from_numpy(X_test_np)   # [M, 16]

    swarm = MicroSwarm10K(num_units=num_units, params_per_unit=200, in_dim=16, seed=seed)

    mse_before_all = []
    mse_after_fp32_all = []
    mse_after_int8_all = []

    for start in range(0, num_units, chunk_size):
        end = min(start + chunk_size, num_units)
        u = end - start

        Y_tr_np, sig_np = _make_distinct_targets(start, end, X_train_np, seed=seed)
        Y_te_np, _ = _make_distinct_targets(start, end, X_test_np, seed=seed)
        Y_tr = torch.from_numpy(Y_tr_np)  # [U, N, 3]
        Y_te = torch.from_numpy(Y_te_np)  # [U, M, 3]

        torch.manual_seed(seed + start)
        w1 = torch.nn.Parameter(torch.randn(u, 10, 16) * 0.25)
        b1 = torch.nn.Parameter(torch.zeros(u, 1, 10))
        w2 = torch.nn.Parameter(torch.randn(u, 3, 10) * 0.25)

        with torch.no_grad():
            h0 = torch.tanh(torch.einsum("nd,uhd->unh", X_te, w1) + b1)
            p0 = torch.einsum("unh,uch->unc", h0, w2)
            mse_before_all.append(((p0 - Y_te) ** 2).mean(dim=(1, 2)).numpy())

        opt = torch.optim.Adam([w1, b1, w2], lr=lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            h = torch.tanh(torch.einsum("nd,uhd->unh", X_tr, w1) + b1)
            pred = torch.einsum("unh,uch->unc", h, w2)
            loss = ((pred - Y_tr) ** 2).mean()
            loss.backward()
            opt.step()

        with torch.no_grad():
            h_fp = torch.tanh(torch.einsum("nd,uhd->unh", X_te, w1) + b1)
            p_fp = torch.einsum("unh,uch->unc", h_fp, w2)
            mse_after_fp32_all.append(((p_fp - Y_te) ** 2).mean(dim=(1, 2)).numpy())

            # Pack exact 200 params per unit: W1[160] + B1[10] + W2[30]
            flat = torch.cat(
                [w1.reshape(u, 160), b1.reshape(u, 10), w2.reshape(u, 30)], dim=1
            ).numpy().astype(np.float32)

        # Per-unit symmetric int8 quantization
        max_abs = np.max(np.abs(flat), axis=1)
        scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.round(flat / scales[:, None]), -127, 127).astype(np.int8)

        swarm.weights[start:end] = q
        swarm.scales[start:end] = scales
        sn = np.linalg.norm(sig_np, axis=1, keepdims=True)
        swarm.sigs[start:end] = (sig_np / np.maximum(sn, 1e-8)).astype(np.float32)

        # Evaluate REAL int8 quantized weights on unseen X_test
        dq = q.astype(np.float32) * scales[:, None]
        w1_q = dq[:, :160].reshape(u, 10, 16)
        b1_q = dq[:, 160:170].reshape(u, 1, 10)
        w2_q = dq[:, 170:200].reshape(u, 3, 10)
        h_q = np.tanh(np.einsum("nd,uhd->unh", X_test_np, w1_q) + b1_q)
        p_q = np.einsum("unh,uch->unc", h_q, w2_q)
        mse_after_int8_all.append(((p_q - Y_te_np) ** 2).mean(axis=(1, 2)))

    mb = np.concatenate(mse_before_all)
    mf = np.concatenate(mse_after_fp32_all)
    mi = np.concatenate(mse_after_int8_all)
    pass_rate = float(np.mean(mi < 0.05))
    elapsed = time.perf_counter() - t0

    saved_path = swarm.save(out_path)
    report = {
        "num_models_trained": num_units,
        "params_per_model": 200,
        "total_params": num_units * 200,
        "int8_weight_bytes": swarm.memory_bytes(),
        "saved_file": str(saved_path),
        "saved_file_bytes": saved_path.stat().st_size,
        "held_out_mse_before": round(float(mb.mean()), 5),
        "held_out_mse_after_fp32": round(float(mf.mean()), 5),
        "held_out_mse_after_int8": round(float(mi.mean()), 5),
        "mse_reduction_pct": round(float((1.0 - mi.mean() / mb.mean()) * 100.0), 2),
        "models_passing_mse_lt_0_05": int(np.sum(mi < 0.05)),
        "pass_rate_pct": round(pass_rate * 100.0, 2),
        "train_time_s": round(elapsed, 2),
        "sample_route": swarm.step(X_test_np[0], top_k=5),
    }
    Path(str(saved_path) + ".report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return swarm, report


if __name__ == "__main__":
    _, rep = train_all_10k_models()
    print(json.dumps(rep, indent=2))
