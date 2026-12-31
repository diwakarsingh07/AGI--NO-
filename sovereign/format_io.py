"""Byte-exact Python reader/writer matching sovereign/bus.h (4KB aligned, int8 per-row)."""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Optional

import numpy as np


BUS_DIM = 1024
SIG_DIM = 64
NAME_LEN = 64
PAGE_ALIGN = 4096

MOD_MAGIC = 0x534F564D
MOD_VERSION = 1
ROUTER_MAGIC = 0x534F5652
ROUTER_VERSION = 1
QUANT_INT8_ROW = 1

# Exact C layout of ModuleHeader: <IIIIII BBBB ffI Q 64f 64s + pad to 4096
_MOD_HDR_PREFIX = struct.Struct("<IIIIIIBBBBffIQ64f64s")
_ROUTER_HDR_PREFIX = struct.Struct("<IIIIQff")


def bus_contract_hash_from_weights(enc_w: np.ndarray, dec_w: np.ndarray) -> int:
    """Compute a stable 64-bit contract hash from frozen base encoder/decoder matrices."""
    h = hashlib.sha256()
    h.update(np.asarray(enc_w, dtype=np.float32).tobytes())
    h.update(np.asarray(dec_w, dtype=np.float32).tobytes())
    return int.from_bytes(h.digest()[:8], "little", signed=False)


def quantize_int8_per_row(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization: W ≈ W_q.astype(float32) * scales[:, None]."""
    w = np.asarray(weights, dtype=np.float32)
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def write_module_bin(
    path: Path | str,
    mod_id: int,
    domain_id: int,
    name: str,
    bus_contract_hash: int,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    halt_w: np.ndarray,
    halt_bias: float,
    residual_scale: float,
    signature: np.ndarray,
    lora_a: Optional[np.ndarray] = None,
    lora_b: Optional[np.ndarray] = None,
    lora_scale: float = 1.0,
) -> Path:
    """Write a 4KB-aligned int8 quantized mod_XXXX.bin consumable by kernel_bus.c."""
    w1 = np.asarray(w1, dtype=np.float32)
    b1 = np.asarray(b1, dtype=np.float32)
    w2 = np.asarray(w2, dtype=np.float32)
    b2 = np.asarray(b2, dtype=np.float32)
    halt_w = np.asarray(halt_w, dtype=np.float32)
    sig = np.asarray(signature, dtype=np.float32).reshape(SIG_DIM)

    hidden_dim, in_dim = w1.shape
    out_dim, hid2 = w2.shape
    if in_dim != BUS_DIM or out_dim != BUS_DIM or hid2 != hidden_dim:
        raise ValueError(f"Invalid module shapes: w1={w1.shape}, w2={w2.shape}")

    has_lora = 1 if (lora_a is not None and lora_b is not None) else 0
    lora_rank = int(lora_a.shape[0]) if has_lora else 0

    w1_q, s1 = quantize_int8_per_row(w1)
    w2_q, s2 = quantize_int8_per_row(w2)

    name_bytes = name.encode("ascii", errors="ignore")[: NAME_LEN - 1].ljust(NAME_LEN, b"\x00")
    prefix = _MOD_HDR_PREFIX.pack(
        MOD_MAGIC, MOD_VERSION, int(mod_id), in_dim, out_dim, hidden_dim,
        QUANT_INT8_ROW, int(domain_id), has_lora, lora_rank,
        float(halt_bias), float(residual_scale), 0, int(bus_contract_hash),
        *sig.tolist(), name_bytes,
    )
    if len(prefix) > PAGE_ALIGN:
        raise RuntimeError("Header exceeded 4KB page size")
    header = prefix + b"\x00" * (PAGE_ALIGN - len(prefix))

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        fh.write(header)
        fh.write(w1_q.tobytes())
        fh.write(s1.tobytes())
        fh.write(b1.tobytes())
        fh.write(w2_q.tobytes())
        fh.write(s2.tobytes())
        fh.write(b2.tobytes())
        fh.write(halt_w.tobytes())
        if has_lora:
            fh.write(struct.pack("<f", float(lora_scale)))
            fh.write(np.asarray(lora_a, dtype=np.float32).tobytes())
            fh.write(np.asarray(lora_b, dtype=np.float32).tobytes())
    tmp.replace(dest)
    return dest


def read_module_header(path: Path | str) -> dict:
    p = Path(path)
    with p.open("rb") as fh:
        raw = fh.read(_MOD_HDR_PREFIX.size)
    vals = _MOD_HDR_PREFIX.unpack(raw)
    name = vals[-1].split(b"\x00", 1)[0].decode("ascii", errors="ignore")
    sig = np.asarray(vals[14 : 14 + SIG_DIM], dtype=np.float32)
    return {
        "magic": vals[0],
        "version": vals[1],
        "mod_id": vals[2],
        "in_dim": vals[3],
        "out_dim": vals[4],
        "hidden_dim": vals[5],
        "quant_type": vals[6],
        "domain_id": vals[7],
        "has_lora": vals[8],
        "lora_rank": vals[9],
        "halt_bias": vals[10],
        "residual_scale": vals[11],
        "bus_contract_hash": vals[13],
        "signature": sig,
        "name": name,
        "file_bytes": p.stat().st_size,
    }


def write_router_bin(
    path: Path | str,
    bus_contract_hash: int,
    proj_w: np.ndarray,
    proj_b: np.ndarray,
    halt_threshold: float = 0.85,
) -> Path:
    """Write a 4KB-aligned router.bin consumable by kernel_bus.c."""
    w = np.asarray(proj_w, dtype=np.float32)
    b = np.asarray(proj_b, dtype=np.float32)
    if w.shape != (SIG_DIM, BUS_DIM) or b.shape != (SIG_DIM,):
        raise ValueError(f"Invalid router shapes: w={w.shape}, b={b.shape}")
    prefix = _ROUTER_HDR_PREFIX.pack(
        ROUTER_MAGIC, ROUTER_VERSION, BUS_DIM, SIG_DIM,
        int(bus_contract_hash), float(halt_threshold), 0,
    )
    header = prefix + b"\x00" * (PAGE_ALIGN - len(prefix))
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        fh.write(header)
        fh.write(w.tobytes())
        fh.write(b.tobytes())
    tmp.replace(dest)
    return dest
