import unittest

from agi_engine import GraphModel
from benchmarks.dynamics import jobs
from benchmarks.revision import run
from cognition.dynamics import Dynamics
from learning.revision import audit


class RevisionTest(unittest.TestCase):
    def setUp(self):
        graph = GraphModel(":memory:")
        self.addCleanup(graph.db.close)
        self.lab = Dynamics(graph)
        self.lab.learn("base", ["s", "a", "b"], jobs)

    def test_restart_and_forecasts(self):
        result = run()
        self.assertEqual(result["after_restart"], 100)
        self.assertEqual(result["revised_correct"], 480)
        self.assertLess(result["old_correct"], 480)

    def test_boundaries(self):
        for cap in (0, 7, 31, 64, 99, 100, 103, 127, 200, 255, 300):

            def limited(s, a, b, c=cap):
                return min(c, jobs(s, a, b))

            name = str(cap)
            result = audit(self.lab, "base", name, limited)
            self.assertEqual(result["status"], "revised")
            self.assertEqual(self.lab.rollout(name, 12, [[330, 5]])[-1], cap)
        self.assertEqual(self.lab.rollout("base", 90, [[30, 0]])[-1], 120)
        self.assertIsNone(self.lab.plan("100", 90, 120, [[30, 0]]))

    def test_floor_and_offset(self):
        for name, fn in [
            ("floor", lambda s, a, b: max(9, jobs(s, a, b))),
            ("offset", lambda s, a, b: jobs(s, a, b) + 7),
        ]:
            self.assertEqual(audit(self.lab, "base", name, fn)["status"], "revised")
            self.assertEqual(self.lab.rollout(name, 0, [[40, 5]])[-1], fn(0, 40, 5))

    def test_refuses_unverified_rules(self):
        for fn, status in [
            (jobs, "no_mismatch"),
            (lambda s, a, b: 2 * jobs(s, a, b), "unsupported"),
            (
                lambda s, a, b: (
                    min(100, jobs(s, a, b)) + int(a > 0 and b > 0 and a != b)
                ),
                "failed_validation",
            ),
        ]:
            self.assertEqual(audit(self.lab, "base", "bad", fn)["status"], status)
            with self.assertRaises(ValueError):
                self.lab.read("bad")

    def test_guardrails(self):
        with self.assertRaises(ValueError):
            audit(self.lab, "base", "base", jobs)
        with self.assertRaises(ValueError):
            audit(self.lab, "base", "bad", lambda *x: False)
        with self.assertRaises(ValueError):
            audit(self.lab, "base", "bad", jobs, maximum=10**8)
        self.assertEqual(
            audit(
                self.lab,
                "base",
                "bad",
                lambda s, a, b: min(100, jobs(s, a, b)),
                maximum=32,
            )["status"],
            "no_mismatch",
        )
