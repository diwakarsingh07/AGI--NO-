"""Unit tests for JARVIS V148 modules and CLI."""
import math
import unittest

from v148.solver import (
    safe_eval_arith,
    verify_and_fix_annotations,
    parse_final_number,
    solve_math_prompt,
    format_number,
)
from v148.runtime import route_prompt, answer_query
from v148.eval import wilson_ci, sem, synthetic_math_suite, eval_symbolic_baseline
from v148.train import STAGE_PROFILES, cosine_warmup_lr, should_promote
import jarvis


class SolverTests(unittest.TestCase):
    def test_safe_arithmetic(self):
        self.assertEqual(format_number(safe_eval_arith("(12 + 8) * 3")), "60")
        self.assertEqual(format_number(safe_eval_arith("15 ÷ 3 + 2^3")), "13")
        self.assertEqual(format_number(safe_eval_arith("1,000 - 250")), "750")

    def test_blocks_unsafe_syntax(self):
        with self.assertRaises(ValueError):
            safe_eval_arith("__import__('os').system('echo hi')")
        with self.assertRaises(ValueError):
            safe_eval_arith("2 ** 5000")
        with self.assertRaises(ZeroDivisionError):
            safe_eval_arith("10 / 0")

    def test_verify_and_fix_annotations(self):
        raw = "First <<12+8=99>>99, then <<20*3=60>>60."
        fixed, verified, n_fixed = verify_and_fix_annotations(raw)
        self.assertEqual(verified, 2)
        self.assertEqual(n_fixed, 1)
        self.assertIn("<<12+8=20>>", fixed)
        self.assertIn("<<20*3=60>>", fixed)

    def test_equations_and_percentages(self):
        eq = solve_math_prompt("Solve 3*x + 5 = 20 for x")
        self.assertTrue(eq.ok)
        self.assertEqual(eq.answer, "5")
        self.assertEqual(parse_final_number(eq.format_worked()), 5)

        pct = solve_math_prompt("What is 25% of 240?")
        self.assertTrue(pct.ok)
        self.assertEqual(pct.answer, "60")
        self.assertEqual(parse_final_number(pct.format_worked()), 60)


class RouterTests(unittest.TestCase):
    def test_routing(self):
        self.assertEqual(route_prompt("Solve 2x + 3 = 11 for x"), "symbolic_math")
        self.assertEqual(route_prompt("What is 15% of 200?"), "symbolic_math")
        self.assertEqual(route_prompt("K before M. M before R. Is K before R?"), "relation")
        self.assertEqual(route_prompt("Explain photosynthesis simply."), "general")

    def test_answer_query_offline_math(self):
        res = answer_query("Calculate (7 + 5) * 4", weights_path="does_not_exist.pt")
        self.assertEqual(res.route, "symbolic_math")
        self.assertTrue(res.verified)
        self.assertEqual(res.answer, "48")
        self.assertEqual(res.stop, "eos")
        self.assertEqual(res.tool_calls, 1)

    def test_answer_query_missing_weights_graceful(self):
        res = answer_query("Explain gravity.", weights_path="does_not_exist.pt")
        self.assertEqual(res.route, "general")
        self.assertEqual(res.stop, "no_weights")
        self.assertFalse(res.weights_loaded)


class EvalTests(unittest.TestCase):
    def test_wilson_ci(self):
        lo, hi = wilson_ci(50, 50)
        self.assertGreater(lo, 0.90)
        self.assertLessEqual(hi, 1.0)
        lo2, hi2 = wilson_ci(2, 4)
        self.assertLess(lo2, 0.2)
        self.assertGreater(hi2, 0.8)
        self.assertEqual(wilson_ci(0, 0), (0.0, 0.0))

    def test_sem(self):
        self.assertEqual(sem([5.0]), 0.0)
        self.assertAlmostEqual(sem([1.0, 3.0]), 1.0)

    def test_offline_50_item_math_suite(self):
        suite = synthetic_math_suite()
        self.assertEqual(len(suite), 50)
        report = eval_symbolic_baseline()
        self.assertEqual(report["n"], 50)
        self.assertEqual(report["correct"], 50)
        self.assertEqual(report["eos_rate"], 1.0)
        self.assertEqual(report["parsed_rate"], 1.0)
        self.assertTrue(report["sufficient_sample"])


class TrainTests(unittest.TestCase):
    def test_stages_and_lr_schedule(self):
        for name, mix in STAGE_PROFILES.items():
            self.assertEqual(sum(mix.values()), 100, f"{name} mix must sum to 100")
        self.assertAlmostEqual(cosine_warmup_lr(5, 100, 3e-4, 10), 1.5e-4)
        self.assertAlmostEqual(cosine_warmup_lr(10, 100, 3e-4, 10), 3e-4)
        self.assertAlmostEqual(cosine_warmup_lr(100, 100, 3e-4, 10), 3e-5)
        self.assertTrue(math.isfinite(cosine_warmup_lr(50, 100, 3e-4, 10)))

    def test_retention_gate_blocks_novel_regression(self):
        base = {"relation_first": 32, "novel_exact": 4, "mean": 6.5}
        regressed_novel = {"relation_first": 32, "novel_exact": 3, "mean": 5.0}
        regressed_fam = {"relation_first": 31, "novel_exact": 5, "mean": 5.0}
        improved = {"relation_first": 32, "novel_exact": 4, "mean": 5.8}
        self.assertFalse(should_promote(regressed_novel, base, 6.5))
        self.assertFalse(should_promote(regressed_fam, base, 6.5))
        self.assertTrue(should_promote(improved, base, 6.5))


class CliTests(unittest.TestCase):
    def test_cli_info(self):
        self.assertEqual(jarvis.main(["info"]), 0)


if __name__ == "__main__":
    unittest.main()
