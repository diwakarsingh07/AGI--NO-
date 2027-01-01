"""Tests for Sovereign Symbolic Math Engine (mod_001a..d.bin, DAG curriculum & step verifier)."""
import tempfile
import unittest
from pathlib import Path

from sovereign.math_engine import EXCLUDED_WORKFLOWS, build_math_engine, topological_curriculum_order
from sovereign.step_verifier import verify_derivation_steps


class MathEngineTests(unittest.TestCase):
    def test_step_verifier_rejects_bad_leap_and_keeps_backtracks(self):
        good = verify_derivation_steps([
            {"lhs": "x**2 - 4", "rhs": "(x - 1)*(x - 4)", "tag": "backtrack_deadend"},
            {"lhs": "x**2 - 4", "rhs": "(x - 2)*(x + 2)"},
        ])
        self.assertTrue(good["accepted"])
        self.assertEqual(good["backtracks"], 1)

        bad = verify_derivation_steps([{"lhs": "x**2 - 4", "rhs": "(x - 1)*(x + 4)"}])
        self.assertFalse(bad["accepted"])

    def test_dag_order_and_excluded_workflows(self):
        order = topological_curriculum_order()
        self.assertLess(order.index("axioms"), order.index("algebra_core"))
        self.assertLess(order.index("algebra_core"), order.index("limits"))
        self.assertLess(order.index("limits"), order.index("derivatives"))
        self.assertLess(order.index("derivatives"), order.index("integrals_odes"))
        self.assertIn("motivate-learning", EXCLUDED_WORKFLOWS)

    def test_full_4_module_cluster_mvp(self):
        with tempfile.TemporaryDirectory() as tmp:
            rep = build_math_engine(out_dir=Path(tmp) / "me", hidden_dim=128, steps=150)
            self.assertEqual(len(rep["modules"]), 4)
            self.assertEqual(rep["zero_forgetting_algebra_drift"], 0.0)
            self.assertEqual(rep["c_mmap_20hop_bench"]["nonfinite_hops"], 0)
            self.assertEqual(rep["live_route_exact"], 4)


if __name__ == "__main__":
    unittest.main()
