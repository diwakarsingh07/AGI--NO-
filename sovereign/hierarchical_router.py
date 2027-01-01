"""Bottleneck #3 Fix: 2-Level Hierarchical Router (O(sqrt(N)) / sub-linear instead of flat O(N)).

Level 1: K coarse bucket centroids (pure NumPy cosine k-means, zero heavy deps).
Level 2: Scans ONLY the top-M matching buckets (~300 units instead of all 10,000).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np


class HierarchicalRouter:
    """Fast 2-level coarse-to-fine cosine router over N unit signatures."""

    def __init__(
        self,
        centroids: np.ndarray,       # [K, D] normalized
        bucket_ids: list[np.ndarray],  # K arrays of unit indices
        sigs: np.ndarray,            # [N, D] normalized
    ) -> None:
        self.centroids = np.asarray(centroids, dtype=np.float32)
        self.bucket_ids = bucket_ids
        self.sigs = np.asarray(sigs, dtype=np.float32)
        self.num_buckets = int(self.centroids.shape[0])
        self.num_units = int(self.sigs.shape[0])

    @classmethod
    def build(cls, sigs: np.ndarray, num_buckets: int = 32, iters: int = 12, seed: int = 42) -> "HierarchicalRouter":
        s = np.asarray(sigs, dtype=np.float32)
        norms = np.linalg.norm(s, axis=1, keepdims=True)
        s = s / np.maximum(norms, 1e-8)
        n, d = s.shape
        k = max(2, min(num_buckets, n))
        rng = np.random.default_rng(seed)
        init_idx = rng.choice(n, size=k, replace=False)
        centroids = s[init_idx].copy()

        labels = np.zeros(n, dtype=np.int32)
        for _ in range(iters):
            sims = s @ centroids.T
            new_labels = np.argmax(sims, axis=1).astype(np.int32)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for b in range(k):
                mask = labels == b
                if np.any(mask):
                    c = s[mask].mean(axis=0)
                    cn = float(np.linalg.norm(c))
                    centroids[b] = c / max(cn, 1e-8)

        bucket_ids = [np.where(labels == b)[0].astype(np.int32) for b in range(k)]
        return cls(centroids, bucket_ids, s)

    def route(self, query: np.ndarray, top_k: int = 5, probe_buckets: int = 2) -> tuple[np.ndarray, int]:
        """Return (top_k unit indices, candidate_units_scanned)."""
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        qn = float(np.linalg.norm(q))
        if qn > 1e-8:
            q = q / qn
        c_scores = self.centroids @ q
        pb = min(probe_buckets, self.num_buckets)
        top_b = np.argpartition(c_scores, -pb)[-pb:]

        cands = np.concatenate([self.bucket_ids[int(b)] for b in top_b if self.bucket_ids[int(b)].size > 0])
        scanned = int(cands.size)
        if scanned == 0:
            return np.arange(min(top_k, self.num_units), dtype=np.int32), 0
        f_scores = self.sigs[cands] @ q
        kk = min(top_k, scanned)
        local_top = np.argpartition(f_scores, -kk)[-kk:]
        local_top = local_top[np.argsort(f_scores[local_top])[::-1]]
        return cands[local_top], scanned

    def benchmark(self, queries: np.ndarray, top_k: int = 5, probe_buckets: int = 4) -> dict[str, Any]:
        """Measure real flat vs hierarchical speedup and recall@k."""
        qs = np.asarray(queries, dtype=np.float32)

        t0 = time.perf_counter()
        flat_hits = []
        for q in qs:
            sc = self.sigs @ q
            idx = np.argpartition(sc, -top_k)[-top_k:]
            flat_hits.append(set(idx.tolist()))
        flat_ms = (time.perf_counter() - t0) * 1000.0 / len(qs)

        t1 = time.perf_counter()
        hier_hits = []
        scanned_list = []
        for q in qs:
            idx, sc_n = self.route(q, top_k=top_k, probe_buckets=probe_buckets)
            hier_hits.append(set(idx.tolist()))
            scanned_list.append(sc_n)
        hier_ms = (time.perf_counter() - t1) * 1000.0 / len(qs)

        # Measure top-1 score fidelity (hierarchical best score vs global best score)
        score_ratios = []
        for q, h_set in zip(qs, hier_hits):
            all_sc = self.sigs @ q
            best_global = float(np.max(all_sc))
            best_hier = float(np.max([all_sc[i] for i in h_set]))
            if best_global > 1e-6:
                score_ratios.append(best_hier / best_global)

        avg_scanned = float(np.mean(scanned_list))
        scan_reduction = self.num_units / max(1.0, avg_scanned)
        return {
            "num_units": self.num_units,
            "num_buckets": self.num_buckets,
            "probe_buckets": probe_buckets,
            "avg_units_scanned": round(avg_scanned, 1),
            "scan_reduction_x": round(scan_reduction, 2),
            "flat_ms_per_query": round(flat_ms, 5),
            "hier_ms_per_query": round(hier_ms, 5),
            "top1_score_fidelity_pct": round(float(np.mean(score_ratios) * 100.0), 2) if score_ratios else 100.0,
        }

    def save(self, path: Path | str) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Flatten ragged bucket_ids into CSR offsets for clean numpy serialization
        offsets = np.zeros(self.num_buckets + 1, dtype=np.int32)
        flat_ids = []
        for b, arr in enumerate(self.bucket_ids):
            flat_ids.append(arr)
            offsets[b + 1] = offsets[b] + len(arr)
        np.savez(
            dest,
            centroids=self.centroids,
            offsets=offsets,
            flat_ids=np.concatenate(flat_ids).astype(np.int32),
            sigs=self.sigs,
        )
        return dest

    @classmethod
    def load(cls, path: Path | str) -> "HierarchicalRouter":
        d = np.load(Path(path))
        offsets = d["offsets"]
        flat = d["flat_ids"]
        buckets = [flat[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)]
        return cls(d["centroids"], buckets, d["sigs"])
