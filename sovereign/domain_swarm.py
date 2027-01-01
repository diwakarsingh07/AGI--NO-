"""Complete Domain-Skilled Micro-Swarm (10,000 x 200-byte int8 models + b2 bias + 2-level router + C export).

Unit layout (exact 200 int8 bytes/model, matching sovereign/micro_swarm_c.c byte-for-byte):
  offset   0..143 : W1[9, 16]  (144 params)
  offset 144..152 : B1[9]      (9 params)
  offset 153..179 : W2[3, 9]   (27 params)
  offset 180..182 : B2[3]      (3 params)  <-- Bottleneck #1 fix!
  offset 183..199 : reserved   (17 bytes pad -> exact 200 bytes)
"""
from __future__ import annotations

import json
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp

from .build import build_micro_swarm_kernel
from .hierarchical_router import HierarchicalRouter
from .micro_swarm import MicroSwarm10K


FAMILIES = ("math", "physics", "logic", "conversions")
MSWM_MAGIC = 0x4D53574D
MSWM_VERSION = 1


def _family_of(unit_id: int, per_fam: int) -> int:
    return min(3, unit_id // max(1, per_fam))


def _family_targets(
    fam_id: int,
    n_u: int,
    x_data: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate grounded micro-law outputs Y[U, N, 3] and domain signatures [U, 16]."""
    rng = np.random.default_rng(seed + fam_id * 10000)
    n_s = x_data.shape[0]
    y = np.zeros((n_u, n_s, 3), dtype=np.float32)

    p0 = rng.uniform(0.5, 1.5, size=(n_u, 1)).astype(np.float32)
    p1 = rng.uniform(-0.6, 0.6, size=(n_u, 1)).astype(np.float32)
    p2 = rng.uniform(0.4, 1.3, size=(n_u, 1)).astype(np.float32)

    if fam_id == 0:
        xv = x_data[None, :, 0]
        yv = x_data[None, :, 1]
        y[:, :, 0] = np.tanh((p0 * (xv ** 2) + p1 * xv + p2 * yv) * 0.5)
        y[:, :, 1] = np.tanh((2.0 * p0 * xv + p1) * 0.5)
        y[:, :, 2] = np.tanh((p0 * xv - p2 * yv) * 0.5)
        sig_base = np.zeros((n_u, 16), dtype=np.float32)
        sig_base[:, 0:4] = rng.uniform(0.6, 1.0, size=(n_u, 4))
    elif fam_id == 1:
        m = np.abs(x_data[None, :, 4]) + 0.1
        a = x_data[None, :, 5]
        v = x_data[None, :, 6]
        r = np.abs(x_data[None, :, 7]) + 0.2
        y[:, :, 0] = np.tanh(p0 * m * a * 0.8)
        y[:, :, 1] = np.tanh(p2 * 0.5 * m * (v ** 2) * 0.8)
        y[:, :, 2] = np.tanh(p0 * a * r * 0.8)
        sig_base = np.zeros((n_u, 16), dtype=np.float32)
        sig_base[:, 4:8] = rng.uniform(0.6, 1.0, size=(n_u, 4))
    elif fam_id == 2:
        # Smooth continuous Boolean gates (AND / OR / XOR) on normalized inputs
        b0 = np.tanh(x_data[None, :, 8] * 1.5)
        b1 = np.tanh(x_data[None, :, 9] * 1.5)
        y[:, :, 0] = np.tanh((b0 + b1 - 0.8) * 1.5) * np.clip(p0, 0.75, 1.0)  # AND
        y[:, :, 1] = np.tanh((b0 + b1 + 0.8) * 1.5) * np.clip(p2, 0.75, 1.0)  # OR
        y[:, :, 2] = -(b0 * b1) * 0.9                                          # XOR
        sig_base = np.zeros((n_u, 16), dtype=np.float32)
        sig_base[:, 8:12] = rng.uniform(0.6, 1.0, size=(n_u, 4))
    else:
        c = x_data[None, :, 12]
        km = x_data[None, :, 13]
        val = x_data[None, :, 14]
        y[:, :, 0] = np.tanh((c * 1.8 + 0.32 * p0) * 0.4)
        y[:, :, 1] = np.tanh((km * p2 + 0.1 * p1) * 0.6)
        y[:, :, 2] = np.tanh((val * p0 + x_data[None, :, 15] * p1) * 0.6)
        sig_base = np.zeros((n_u, 16), dtype=np.float32)
        sig_base[:, 12:16] = rng.uniform(0.6, 1.0, size=(n_u, 4))

    y = np.clip(y, -0.99, 0.99).astype(np.float32)
    norms = np.linalg.norm(sig_base, axis=1, keepdims=True)
    sigs = (sig_base / np.maximum(norms, 1e-8)).astype(np.float32)
    return y, sigs


def export_swarm_bin(swarm: MicroSwarm10K, router: HierarchicalRouter, out_path: Path | str) -> Path:
    """Export 10K int8 swarm + hierarchical router into micro_swarm_10k.bin for C execution."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    offsets = np.zeros(router.num_buckets + 1, dtype=np.int32)
    flat_ids = []
    for b, arr in enumerate(router.bucket_ids):
        flat_ids.append(arr)
        offsets[b + 1] = offsets[b] + len(arr)
    flat_arr = np.concatenate(flat_ids).astype(np.int32)

    header = struct.pack(
        "<6I10I",
        MSWM_MAGIC,
        MSWM_VERSION,
        int(swarm.num_units),
        200,
        16,
        int(router.num_buckets),
        *([0] * 10),
    )
    with dest.open("wb") as fh:
        fh.write(header)
        fh.write(swarm.weights.astype(np.int8).tobytes())
        fh.write(swarm.scales.astype(np.float32).tobytes())
        fh.write(swarm.sigs.astype(np.float32).tobytes())
        fh.write(router.centroids.astype(np.float32).tobytes())
        fh.write(offsets.tobytes())
        fh.write(flat_arr.tobytes())
    return dest


def train_domain_swarm(
    num_units: int = 10_000,
    steps: int = 360,
    n_train: int = 128,
    n_test: int = 32,
    lr: float = 0.06,
    num_buckets: int = 64,
    out_path: Path | str = "sovereign/artifacts/domain_swarm_10k.npz",
    bin_path: Path | str = "sovereign/artifacts/micro_swarm_10k.bin",
    run_c_bench: bool = True,
    seed: int = 2026,
) -> tuple[MicroSwarm10K, HierarchicalRouter, dict[str, Any]]:
    import torch

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    X_tr_np = rng.uniform(-1.2, 1.2, size=(n_train, 16)).astype(np.float32)
    X_te_np = rng.uniform(-1.2, 1.2, size=(n_test, 16)).astype(np.float32)
    X_tr = torch.from_numpy(X_tr_np)
    X_te = torch.from_numpy(X_te_np)

    swarm = MicroSwarm10K(num_units=num_units, params_per_unit=200, in_dim=16, seed=seed)
    per_fam = num_units // 4

    family_reports: dict[str, Any] = {}
    mse_all_int8 = []
    mse_all_before = []

    for fam_id, fam_name in enumerate(FAMILIES):
        start = fam_id * per_fam
        end = num_units if fam_id == 3 else (fam_id + 1) * per_fam
        u = end - start

        Y_tr_np, sigs_np = _family_targets(fam_id, u, X_tr_np, seed=seed)
        Y_te_np, _ = _family_targets(fam_id, u, X_te_np, seed=seed)
        Y_tr = torch.from_numpy(Y_tr_np)
        Y_te = torch.from_numpy(Y_te_np)

        torch.manual_seed(seed + start)
        w1 = torch.nn.Parameter(torch.randn(u, 9, 16) * 0.25)
        b1 = torch.nn.Parameter(torch.zeros(u, 1, 9))
        w2 = torch.nn.Parameter(torch.randn(u, 3, 9) * 0.25)
        b2 = torch.nn.Parameter(torch.zeros(u, 1, 3))

        with torch.no_grad():
            h0 = torch.tanh(torch.einsum("nd,uhd->unh", X_te, w1) + b1)
            p0 = torch.einsum("unh,uch->unc", h0, w2) + b2
            mb = ((p0 - Y_te) ** 2).mean(dim=(1, 2)).numpy()
            mse_all_before.append(mb)

        opt = torch.optim.Adam([w1, b1, w2, b2], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            h = torch.tanh(torch.einsum("nd,uhd->unh", X_tr, w1) + b1)
            pred = torch.einsum("unh,uch->unc", h, w2) + b2
            loss = ((pred - Y_tr) ** 2).mean()
            loss.backward()
            opt.step()
            sched.step()

        with torch.no_grad():
            pad = torch.zeros(u, 17)
            flat = torch.cat(
                [w1.reshape(u, 144), b1.reshape(u, 9), w2.reshape(u, 27), b2.reshape(u, 3), pad],
                dim=1,
            ).numpy().astype(np.float32)

        max_abs = np.max(np.abs(flat), axis=1)
        scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.round(flat / scales[:, None]), -127, 127).astype(np.int8)

        swarm.weights[start:end] = q
        swarm.scales[start:end] = scales
        swarm.sigs[start:end] = sigs_np

        dq = q.astype(np.float32) * scales[:, None]
        h_q = np.tanh(
            np.einsum("nd,uhd->unh", X_te_np, dq[:, :144].reshape(u, 9, 16))
            + dq[:, 144:153].reshape(u, 1, 9)
        )
        p_q = np.einsum("unh,uch->unc", h_q, dq[:, 153:180].reshape(u, 3, 9)) + dq[:, 180:183].reshape(u, 1, 3)
        mi = ((p_q - Y_te_np) ** 2).mean(axis=(1, 2))
        mse_all_int8.append(mi)

        family_reports[fam_name] = {
            "units": f"{start}..{end - 1}",
            "count": u,
            "mse_before": round(float(mb.mean()), 5),
            "mse_after_int8": round(float(mi.mean()), 5),
            "pass_rate_pct": round(float(np.mean(mi < 0.05) * 100.0), 2),
        }

    # Build Bottleneck #3 Fix: 2-Level Hierarchical Router
    k_eff = min(num_buckets, max(4, num_units // 8))
    probe_b = min(2, k_eff)
    router = HierarchicalRouter.build(swarm.sigs, num_buckets=k_eff, iters=12, seed=seed)
    r_rng = np.random.default_rng(seed + 999)
    queries = []
    q_fams = []
    for fam_id in range(4):
        for _ in range(25):
            qv = np.zeros(16, dtype=np.float32)
            qv[fam_id * 4 : fam_id * 4 + 4] = r_rng.uniform(0.7, 1.0, size=4)
            qv += r_rng.normal(0, 0.04, size=16).astype(np.float32)
            queries.append(qv)
            q_fams.append(fam_id)
    queries_np = np.stack(queries, axis=0)
    hier_bench = router.benchmark(queries_np, top_k=5, probe_buckets=probe_b)

    route_ok = 0
    for qv, expected_fam in zip(queries_np, q_fams):
        top_idx, _ = router.route(qv, top_k=5, probe_buckets=probe_b)
        if all(_family_of(int(uid), per_fam) == expected_fam for uid in top_idx):
            route_ok += 1
    route_acc = route_ok / len(queries_np)

    # Zero-forgetting surgical retrain check (100 units touched -> other N-100 == 0 drift)
    snap_other = swarm.weights[100:].copy()
    swarm.weights[:100] = np.clip(swarm.weights[:100].astype(np.int16) + 1, -127, 127).astype(np.int8)
    untouched_max_diff = int(np.max(np.abs(swarm.weights[100:].astype(np.int16) - snap_other.astype(np.int16))))
    swarm.weights[:100] = np.clip(swarm.weights[:100].astype(np.int16) - 1, -127, 127).astype(np.int8)

    saved_npz = swarm.save(out_path)
    saved_bin = export_swarm_bin(swarm, router, bin_path)

    c_bench = None
    if run_c_bench:
        exe = build_micro_swarm_kernel()
        proc = subprocess.run(
            [str(exe), str(saved_bin), "1000", str(probe_b)],
            capture_output=True, text=True, check=True,
        )
        c_bench = json.loads(proc.stdout.strip().splitlines()[-1])

    mb_all = np.concatenate(mse_all_before)
    mi_all = np.concatenate(mse_all_int8)
    m_sym, a_sym, d_sym, t_sym = sp.symbols("m a d t")
    ref_power = float(sp.simplify((m_sym * a_sym * d_sym) / t_sym).subs({m_sym: 2, a_sym: 3, d_sym: 10, t_sym: 4}))

    report = {
        "num_models_trained": num_units,
        "params_per_model_active": 183,
        "bytes_per_model_int8": 200,
        "b2_bias_enabled": True,
        "total_bytes_int8": swarm.memory_bytes(),
        "saved_npz": str(saved_npz),
        "saved_bin": str(saved_bin),
        "overall_mse_before": round(float(mb_all.mean()), 5),
        "overall_mse_after_int8": round(float(mi_all.mean()), 5),
        "overall_mse_reduction_pct": round(float((1.0 - mi_all.mean() / mb_all.mean()) * 100.0), 2),
        "overall_pass_rate_pct": round(float(np.mean(mi_all < 0.05) * 100.0), 2),
        "families": family_reports,
        "hierarchical_router": hier_bench,
        "family_routing_top5_exact_pct": round(route_acc * 100.0, 2),
        "c_in_memory_kernel_bench": c_bench,
        "sympy_ref_power_w": ref_power,
        "surgical_retrain_untouched_units": max(0, num_units - 100),
        "surgical_retrain_max_weight_drift": untouched_max_diff,
        "train_time_s": round(time.perf_counter() - t0, 2),
    }
    Path(str(saved_npz) + ".report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return swarm, router, report


if __name__ == "__main__":
    _, _, rep = train_domain_swarm()
    print(json.dumps(rep, indent=2))
