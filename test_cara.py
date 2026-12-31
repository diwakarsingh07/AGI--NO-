"""Unit tests for the 6 CARA cognitive upgrades + 10,000-unit MicroSwarm10K."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from sovereign.cara_upgrades import (
    EpistemicSelfModel,
    GlobalWorkspace,
    SurpriseReplayBuffer,
    VectorQuantizer,
    check_duplicate_modules,
    compute_diagonal_fisher,
    entropy_arbitrate,
    ewc_penalty,
    fixed_point_halt,
)
from sovereign.format_io import write_module_bin
from sovereign.micro_swarm import MicroSwarm10K, train_all_10k_models
from sovereign.plasticity import SkillLibrary


class CaraAndSwarmTests(unittest.TestCase):
    def test_entropy_arbitration(self):
        sharp = entropy_arbitrate([1.0, 0.0, 0.0])
        flat = entropy_arbitrate([0.5, 0.5, 0.5])
        self.assertEqual(sharp["mode"], "sys1_fast")
        self.assertEqual(flat["mode"], "sys2_slow")
        self.assertLess(sharp["entropy"], flat["entropy"])

    def test_fixed_point_halt(self):
        a = np.ones(1024, dtype=np.float32)
        b = a + 1e-5
        halted, delta = fixed_point_halt(a, b, eps=1e-2)
        self.assertTrue(halted)
        self.assertLess(delta, 1e-2)

    def test_surprise_replay_and_skill_priority(self):
        buf = SurpriseReplayBuffer(capacity=10, omega=1.0, seed=1)
        buf.add({"id": "easy"}, surprise=0.01)
        buf.add({"id": "hard"}, surprise=10.0)
        samples = [buf.sample(1)[0] for _ in range(50)]
        self.assertGreater(sum(1 for s in samples if s["id"] == "hard"), 40)

        with tempfile.TemporaryDirectory() as tmp:
            lib = SkillLibrary(Path(tmp) / "skills.db")
            lib.cache_verified("math", "q1", "a1", "sympy", surprise=0.2)
            lib.cache_verified("math", "q2", "a2", "sympy", surprise=5.0)
            ordered = lib.pending_for_sleep("math")
            self.assertEqual(ordered[0]["query"], "q2")

    def test_ewc_epistemic_vq_and_global_workspace(self):
        p = torch.nn.Parameter(torch.ones(8))
        anchor = p.detach().clone()
        f = compute_diagonal_fisher([p], lambda: (p ** 2).sum())
        self.assertEqual(float(ewc_penalty([p], [anchor], f)), 0.0)
        with torch.no_grad():
            p.add_(1.0)
        self.assertGreater(float(ewc_penalty([p], [anchor], f)), 0.0)

        esm = EpistemicSelfModel(in_dim=1024, n_nodes=32)
        mu, sigma2, mean_unc = esm(torch.randn(2, 1024))
        self.assertEqual(mu.shape, (2, 32))
        self.assertTrue((sigma2 > 0).all())
        self.assertEqual(mean_unc.shape, (2, 1))

        vq = VectorQuantizer(num_codes=64, dim=16)
        z_q, codes, vq_loss = vq(torch.randn(2, 4, 16))
        self.assertEqual(z_q.shape, (2, 4, 16))
        self.assertEqual(codes.shape, (2, 4))
        self.assertTrue(torch.isfinite(vq_loss))

        gw = GlobalWorkspace(n_modules=3, d_h=32, gw_slots=4, n_heads=4)
        updated, z_gw, sal = gw([torch.randn(2, 32) for _ in range(3)])
        self.assertEqual(len(updated), 3)
        self.assertEqual(z_gw.shape, (2, 4, 32))
        self.assertEqual(sal.shape, (2, 3))

    def test_duplicate_module_detector(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1, p2 = Path(tmp) / "m1.bin", Path(tmp) / "m2.bin"
            sig = np.ones(64, dtype=np.float32)
            for idx, path in enumerate((p1, p2), 1):
                write_module_bin(
                    path, idx, 1, f"m{idx}", 123,
                    np.zeros((16, 1024), dtype=np.float32), np.zeros(16, dtype=np.float32),
                    np.zeros((1024, 16), dtype=np.float32), np.zeros(1024, dtype=np.float32),
                    np.zeros(1024, dtype=np.float32), 0.0, 0.1, sig,
                )
            dups = check_duplicate_modules([p1, p2], tau_merge=0.95)
            self.assertEqual(len(dups), 1)
            self.assertTrue(dups[0]["recommend_merge"])

    def test_micro_swarm_10k_200_params(self):
        swarm = MicroSwarm10K(num_units=10_000, params_per_unit=200)
        res = swarm.step(np.linspace(-1.0, 1.0, 16, dtype=np.float32), top_k=5)
        self.assertEqual(res["total_params"], 2_000_000)
        self.assertEqual(res["weight_bytes_int8"], 2_000_000)
        self.assertEqual(len(res["active_units"]), 5)

        with tempfile.TemporaryDirectory() as tmp:
            trained, rep = train_all_10k_models(
                num_units=200,
                chunk_size=200,
                steps=60,
                out_path=Path(tmp) / "swarm.npz",
            )
            self.assertGreater(rep["mse_reduction_pct"], 50.0)
            reloaded = MicroSwarm10K.load(rep["saved_file"])
            self.assertEqual(reloaded.num_units, 200)
            self.assertTrue(np.allclose(trained.predict_unit(0, np.ones(16)), reloaded.predict_unit(0, np.ones(16))))


if __name__ == "__main__":
    unittest.main()
