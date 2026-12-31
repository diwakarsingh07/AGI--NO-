"""Laptop Micro-Testbed from PDF Page 1: 10,000 tiny units x 200 int8 params = 2M params (~2 MB, L3 cache)."""
from __future__ import annotations

import time
from typing import Any

import numpy as np


class MicroSwarm10K:
    """Real sparse micro-swarm of 10,000 int8 units (200 params each = 2,000,000 total params)."""

    def __init__(self, num_units: int = 10_000, params_per_unit: int = 200, in_dim: int = 16, seed: int = 7) -> None:
        # 200 params/unit split as W1[10,16]=160 + B1[10]=10 + W2[3,10]=30 (total = 200 exact)
        if in_dim != 16 or params_per_unit != 200:
            raise ValueError("MicroSwarm10K uses fixed 16-dim IO with exact 200 params per unit.")
        rng = np.random.default_rng(seed)
        self.num_units = num_units
        self.params_per_unit = params_per_unit
        self.in_dim = in_dim

        # Packed contiguous int8 tensor (~2.0 MB total — fits right inside L3 CPU cache!)
        self.weights = rng.integers(-64, 65, size=(num_units, params_per_unit), dtype=np.int8)
        self.scales = np.full(num_units, 1.0 / 127.0, dtype=np.float32)
        # Lightweight unit signatures [num_units, 16] for fast sparse top-K dispatch
        sigs = rng.normal(0, 1, size=(num_units, in_dim)).astype(np.float32)
        sigs /= np.linalg.norm(sigs, axis=1, keepdims=True)
        self.sigs = sigs

    def memory_bytes(self) -> int:
        return int(self.weights.nbytes)

    def step(self, x: np.ndarray, top_k: int = 5) -> dict[str, Any]:
        t0 = time.perf_counter()
        xv = np.asarray(x, dtype=np.float32).reshape(self.in_dim)
        scores = self.sigs @ xv
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

        out = np.zeros(3, dtype=np.float32)
        for idx in top_idx:
            raw = self.weights[idx].astype(np.float32) * self.scales[idx]
            w1 = raw[:160].reshape(10, 16)
            b1 = raw[160:170]
            w2 = raw[170:200].reshape(3, 10)
            h = np.tanh(w1 @ xv + b1)
            out += w2 @ h
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "num_units": self.num_units,
            "total_params": self.num_units * self.params_per_unit,
            "weight_bytes_int8": self.memory_bytes(),
            "active_units": [int(i) for i in top_idx],
            "output": [round(float(v), 5) for v in out],
            "elapsed_ms": round(elapsed_ms, 4),
        }


if __name__ == "__main__":
    import json
    swarm = MicroSwarm10K()
    x = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
    print(json.dumps(swarm.step(x, top_k=5), indent=2))
