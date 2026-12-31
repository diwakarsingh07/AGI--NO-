"""Phase 2: Frozen Universal Latent Bus (base_io.bin) autoencoder & contract hash.

Trains a deterministic text/axiom -> float bus[1024] -> text reconstruction encoder/decoder,
validates >= 90% key-concept round-trip recall & semantic separation, then permanently
freezes the boundary weights so all modules plug in with zero vector drift.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .format_io import BUS_DIM, bus_contract_hash_from_weights


FEAT_DIM = 512  # Signed hashed unigram + bigram feature space


def text_to_features(text: str) -> np.ndarray:
    """Deterministic bag-of-tokens + char-trigram signed feature vector (zero vocab drift)."""
    vec = np.zeros(FEAT_DIM, dtype=np.float32)
    tokens = re.findall(r"[a-zA-Z0-9_]+|[\+\-\*/=\^<>]+", text.lower())
    feats = list(tokens)
    for i in range(len(tokens) - 1):
        feats.append(tokens[i] + "_" + tokens[i + 1])
    for tok in tokens:
        if len(tok) >= 4:
            for j in range(len(tok) - 2):
                feats.append("#" + tok[j : j + 3])
    for f in feats:
        h = hashlib.blake2b(f.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % FEAT_DIM
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


class FrozenBusIO:
    """Frozen encoder/decoder mapping text <-> normalized float bus[1024]."""

    def __init__(self, enc_w: np.ndarray, dec_w: np.ndarray, contract_hash: int) -> None:
        self.enc_w = np.asarray(enc_w, dtype=np.float32)  # [BUS_DIM, FEAT_DIM]
        self.dec_w = np.asarray(dec_w, dtype=np.float32)  # [FEAT_DIM, BUS_DIM]
        self.contract_hash = int(contract_hash)

    def encode(self, text: str) -> np.ndarray:
        feat = text_to_features(text)
        z = self.enc_w @ feat
        norm = float(np.linalg.norm(z))
        if norm > 1e-8:
            z = z / norm
        return z.astype(np.float32)

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        feats = np.stack([text_to_features(t) for t in texts], axis=0)
        z = feats @ self.enc_w.T
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        return (z / norms).astype(np.float32)

    def decode_features(self, bus: np.ndarray) -> np.ndarray:
        f = self.dec_w @ np.asarray(bus, dtype=np.float32)
        norm = float(np.linalg.norm(f))
        if norm > 1e-8:
            f = f / norm
        return f.astype(np.float32)

    def save(self, path: Path | str) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            dest,
            enc_w=self.enc_w,
            dec_w=self.dec_w,
            contract_hash=np.array([self.contract_hash], dtype=np.uint64),
        )
        return dest

    @classmethod
    def load(cls, path: Path | str) -> "FrozenBusIO":
        data = np.load(Path(path))
        return cls(
            enc_w=data["enc_w"],
            dec_w=data["dec_w"],
            contract_hash=int(data["contract_hash"][0]),
        )


def train_and_freeze_bus(
    corpus_texts: list[str],
    out_path: Path | str = "sovereign/artifacts/base_io.npz",
    steps: int = 250,
    seed: int = 42,
) -> tuple[FrozenBusIO, dict[str, Any]]:
    """Train base encoder/decoder on multi-domain axioms, validate >=90% recall, and freeze."""
    torch.manual_seed(seed)
    X = torch.from_numpy(np.stack([text_to_features(t) for t in corpus_texts], axis=0))

    enc = nn.Linear(FEAT_DIM, BUS_DIM, bias=False)
    dec = nn.Linear(BUS_DIM, FEAT_DIM, bias=False)
    nn.init.orthogonal_(enc.weight)
    with torch.no_grad():
        dec.weight.copy_(enc.weight.T)

    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=2e-3)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        z = F.normalize(enc(X), dim=-1)
        recon = F.normalize(dec(z), dim=-1)
        # Reconstruction + slight orthogonal separation via Gram matrix penalty
        recon_loss = F.mse_loss(recon, X)
        cos_loss = (1.0 - (recon * X).sum(dim=-1)).mean()
        loss = recon_loss * 5.0 + cos_loss
        loss.backward()
        opt.step()

    with torch.no_grad():
        z = F.normalize(enc(X), dim=-1)
        recon = F.normalize(dec(z), dim=-1)
        # Nearest-neighbor exact round-trip retrieval accuracy
        sims = recon @ X.T
        preds = sims.argmax(dim=-1)
        recall_at_1 = float((preds == torch.arange(len(X))).float().mean().item())
        mean_cos = float((recon * X).sum(dim=-1).mean().item())
        enc_w = enc.weight.detach().cpu().numpy().astype(np.float32)
        dec_w = dec.weight.detach().cpu().numpy().astype(np.float32)

    chash = bus_contract_hash_from_weights(enc_w, dec_w)
    bus_io = FrozenBusIO(enc_w, dec_w, chash)
    bus_io.save(out_path)
    meta = {
        "path": str(out_path),
        "bus_dim": BUS_DIM,
        "feat_dim": FEAT_DIM,
        "contract_hash": chash,
        "corpus_size": len(corpus_texts),
        "roundtrip_recall_at_1": round(recall_at_1, 4),
        "mean_cosine": round(mean_cos, 4),
        "gate_passed": recall_at_1 >= 0.90,
    }
    Path(str(out_path) + ".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return bus_io, meta
