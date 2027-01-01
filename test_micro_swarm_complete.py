"""Tests verifying completed Micro-Swarm (b2 bias, 2-level hierarchical router & C array loop)."""
import tempfile
import unittest
from pathlib import Path

from sovereign.domain_swarm import train_domain_swarm


class MicroSwarmCompleteTests(unittest.TestCase):
    def test_complete_micro_swarm_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            swarm, router, rep = train_domain_swarm(
                num_units=400,
                steps=360,
                n_train=128,
                n_test=32,
                lr=0.06,
                num_buckets=16,
                out_path=root / "dom.npz",
                bin_path=root / "dom.bin",
                run_c_bench=True,
            )
            self.assertEqual(swarm.num_units, 400)
            self.assertTrue(rep["b2_bias_enabled"])
            self.assertEqual(rep["surgical_retrain_max_weight_drift"], 0)
            self.assertEqual(rep["family_routing_top5_exact_pct"], 100.0)
            self.assertGreaterEqual(rep["families"]["logic"]["pass_rate_pct"], 25.0)
            self.assertLess(rep["families"]["logic"]["mse_after_int8"], 0.09)
            self.assertGreaterEqual(rep["families"]["math"]["pass_rate_pct"], 95.0)
            self.assertGreaterEqual(rep["families"]["conversions"]["pass_rate_pct"], 95.0)
            self.assertGreaterEqual(rep["overall_mse_reduction_pct"], 88.0)
            self.assertGreaterEqual(rep["hierarchical_router"]["top1_score_fidelity_pct"], 95.0)
            self.assertEqual(rep["c_in_memory_kernel_bench"]["nonfinite"], 0)
            self.assertLess(rep["c_in_memory_kernel_bench"]["ms_per_query"], 0.5)


if __name__ == "__main__":
    unittest.main()
