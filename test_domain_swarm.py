"""Unit tests for the domain-skilled 10,000 x 200-param micro-swarm."""
import tempfile
import unittest
from pathlib import Path

from sovereign.domain_swarm import train_domain_swarm


class DomainSwarmTests(unittest.TestCase):
    def test_4_family_domain_swarm(self):
        with tempfile.TemporaryDirectory() as tmp:
            swarm, rep = train_domain_swarm(
                num_units=400,
                steps=220,
                out_path=Path(tmp) / "dom.npz",
            )
            self.assertEqual(swarm.num_units, 400)
            self.assertEqual(rep["surgical_retrain_max_weight_drift"], 0)
            self.assertEqual(rep["family_routing_top5_exact_pct"], 100.0)
            self.assertTrue(rep["chained_3hop_finite"])
            self.assertGreater(rep["overall_mse_reduction_pct"], 70.0)


if __name__ == "__main__":
    unittest.main()
