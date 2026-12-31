"""6 CARA Cognitive Architecture Upgrades (from ssrn-6873342.pdf) for Sovereign Modular AGI.

1. Entropy-Gated System 1 / System 2 Arbitration (Sec 4.6, Eq 24)
2. Fixed-Point Convergence Check (Sec 3.3.3, Alg 1)
3. Surprise-Prioritized Experience Replay (Sec 4.5, Alg 2)
4. Online EWC Fisher Regularization (Sec 4.8, Eq 29)
5. Epistemic Self-Model (mu, sigma^2) + Duplicate Module Merge Check (Sec 4.4 & 4.8)
6. Vector Quantization (VQ) Discrete Codebook + Global Workspace Broadcast (Sec 4.1 & 4.2)
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .format_io import read_module_header


# --- 1. Entropy-Gated System 1 / System 2 Arbitration ---

def entropy_arbitrate(scores: list[float] | np.ndarray, temperature: float = 4.0, tau_action: float = 0.55) -> dict[str, Any]:
    """Compute Shannon entropy over router softmax distribution to pick fast vs slow path."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return {"mode": "sys2_slow", "entropy": 0.0, "probs": []}
    if arr.size == 1:
        return {"mode": "sys1_fast", "entropy": 0.0, "probs": [1.0]}
    logits = (arr - np.max(arr)) * temperature
    exp_l = np.exp(logits)
    probs = exp_l / np.sum(exp_l)
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    norm_ent = entropy / math.log(arr.size)
    mode = "sys2_slow" if norm_ent > tau_action else "sys1_fast"
    return {
        "mode": mode,
        "entropy": round(entropy, 5),
        "normalized_entropy": round(norm_ent, 5),
        "probs": [round(float(p), 5) for p in probs],
    }


# --- 2. Fixed-Point Convergence Check ---

def fixed_point_halt(prev_bus: np.ndarray, next_bus: np.ndarray, eps: float = 1e-3) -> tuple[bool, float]:
    """Banach fixed-point approximation: halt when ||r_{k+1} - r_k||_2 < eps."""
    delta = float(np.linalg.norm(np.asarray(next_bus, dtype=np.float32) - np.asarray(prev_bus, dtype=np.float32)))
    return delta < eps, delta


# --- 3. Surprise-Prioritized Replay Buffer ---

class SurpriseReplayBuffer:
    """Stores experience tuples and samples proportional to surprise delta^omega."""

    def __init__(self, capacity: int = 2000, omega: float = 0.7, seed: int = 42) -> None:
        self.capacity = capacity
        self.omega = omega
        self._rng = random.Random(seed)
        self._items: list[tuple[float, dict[str, Any]]] = []

    def add(self, item: dict[str, Any], surprise: float) -> None:
        priority = max(1e-3, float(surprise)) ** self.omega
        if len(self._items) >= self.capacity:
            # Drop lowest-priority oldest entry
            min_idx = min(range(len(self._items)), key=lambda i: self._items[i][0])
            if priority >= self._items[min_idx][0]:
                self._items[min_idx] = (priority, item)
        else:
            self._items.append((priority, item))

    def sample(self, k: int) -> list[dict[str, Any]]:
        if not self._items:
            return []
        weights = [p for p, _ in self._items]
        count = min(k, len(self._items))
        chosen = self._rng.choices(self._items, weights=weights, k=count)
        return [it for _, it in chosen]

    def __len__(self) -> int:
        return len(self._items)


# --- 4. Online EWC Fisher Penalty ---

def compute_diagonal_fisher(
    params: list[torch.Tensor],
    loss_fn,
    samples: int = 1,
) -> list[torch.Tensor]:
    """Estimate diagonal Fisher information F_i = E[(dL/dtheta_i)^2]."""
    fisher = [torch.zeros_like(p) for p in params]
    for _ in range(samples):
        for p in params:
            if p.grad is not None:
                p.grad.zero_()
        loss = loss_fn()
        loss.backward()
        with torch.no_grad():
            for f, p in zip(fisher, params):
                if p.grad is not None:
                    f.add_(p.grad.detach() ** 2)
    return [f / max(1, samples) for f in fisher]


def online_ewc_update(
    old_fisher: list[torch.Tensor],
    new_fisher: list[torch.Tensor],
    alpha: float = 0.5,
) -> list[torch.Tensor]:
    return [(1.0 - alpha) * o + alpha * n for o, n in zip(old_fisher, new_fisher)]


def ewc_penalty(
    params: list[torch.Tensor],
    anchor_params: list[torch.Tensor],
    fisher: list[torch.Tensor],
) -> torch.Tensor:
    total = torch.tensor(0.0, device=params[0].device)
    for p, a, f in zip(params, anchor_params, fisher):
        total = total + (f * (p - a).pow(2)).sum()
    return 0.5 * total


# --- 5. Epistemic Self-Model & Duplicate Module Merge Check ---

class EpistemicSelfModel(nn.Module):
    """Outputs calibrated mean and positive variance (mu, sigma^2) over latent belief nodes."""

    def __init__(self, in_dim: int = 1024, n_nodes: int = 64, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_nodes * 2),
        )

    def forward(self, bus: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_var = self.net(bus).chunk(2, dim=-1)
        sigma2 = F.softplus(log_var) + 1e-6
        mean_unc = sigma2.mean(dim=-1, keepdim=True)
        return mu, sigma2, mean_unc


def check_duplicate_modules(mod_paths: list[Path | str], tau_merge: float = 0.95) -> list[dict[str, Any]]:
    """Detect pairs of .bin modules whose router signatures exceed cosine similarity tau_merge."""
    hdrs = [read_module_header(p) for p in mod_paths]
    duplicates: list[dict[str, Any]] = []
    for i in range(len(hdrs)):
        si = hdrs[i]["signature"]
        ni = float(np.linalg.norm(si))
        for j in range(i + 1, len(hdrs)):
            sj = hdrs[j]["signature"]
            nj = float(np.linalg.norm(sj))
            if ni < 1e-8 or nj < 1e-8:
                continue
            sim = float(np.dot(si, sj) / (ni * nj))
            if sim >= tau_merge:
                duplicates.append({
                    "mod_a": hdrs[i]["name"],
                    "mod_b": hdrs[j]["name"],
                    "cosine_similarity": round(sim, 4),
                    "recommend_merge": True,
                })
    return duplicates


# --- 6. Vector Quantization Discrete Codebook & Global Workspace ---

class VectorQuantizer(nn.Module):
    """Learned discrete codebook bridging continuous bus vectors to symbolic concept IDs."""

    def __init__(self, num_codes: int = 512, dim: int = 64, beta_commit: float = 0.25) -> None:
        super().__init__()
        self.codebook = nn.Embedding(num_codes, dim)
        self.beta = beta_commit
        nn.init.uniform_(self.codebook.weight, -1.0 / num_codes, 1.0 / num_codes)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = z.shape
        flat = z.reshape(-1, orig_shape[-1])
        dists = (
            flat.pow(2).sum(1, keepdim=True)
            - 2.0 * (flat @ self.codebook.weight.T)
            + self.codebook.weight.pow(2).sum(1)
        )
        codes = dists.argmin(dim=1)
        z_q = self.codebook(codes).reshape(orig_shape)
        z_q_st = z + (z_q - z).detach()
        loss_vq = F.mse_loss(z_q, z.detach())
        loss_com = F.mse_loss(z, z_q.detach())
        return z_q_st, codes.reshape(orig_shape[:-1]), loss_vq + self.beta * loss_com


class GlobalWorkspace(nn.Module):
    """Competition-broadcast bottleneck integrating multiple specialist module states."""

    def __init__(self, n_modules: int = 3, d_h: int = 128, gw_slots: int = 8, n_heads: int = 4) -> None:
        super().__init__()
        self.gw_queries = nn.Parameter(torch.randn(gw_slots, d_h) * 0.02)
        self.salience_v = nn.Parameter(torch.randn(d_h) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_h, n_heads, batch_first=True)
        self.bc_projs = nn.ModuleList([nn.Linear(gw_slots * d_h, d_h) for _ in range(n_modules)])

    def forward(self, module_states: list[torch.Tensor]) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        stacked = torch.stack(module_states, dim=1)  # (B, M, d_h)
        batch_sz = stacked.size(0)
        sal = torch.softmax((stacked @ self.salience_v) / math.sqrt(stacked.size(-1)), dim=1)
        q = self.gw_queries.unsqueeze(0).expand(batch_sz, -1, -1)
        z_gw, _ = self.cross_attn(q, stacked, stacked)
        z_flat = z_gw.reshape(batch_sz, -1)
        updated = [s + proj(z_flat) for s, proj in zip(module_states, self.bc_projs)]
        return updated, z_gw, sal
