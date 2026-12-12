import tempfile
import unittest
from pathlib import Path

from agi_engine import GraphModel
from benchmarks.dynamics import jobs, run, unread
from cognition.dynamics import CHECK, POOL, Dynamics


class DynamicsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name) / "trial.db")
        self.open()

    def open(self):
        self.graph = GraphModel(self.path)
        self.addCleanup(self.graph.db.close)
        self.lab = Dynamics(self.graph)

    def test_transfer_and_negative_control(self):
        results = run(self.graph)
        cold, warm = results["trial_cold"], results["trial_transfer"]
        self.assertEqual(warm["reused_from"], "trial_queue")
        self.assertLess(warm["calls"], cold["calls"])
        self.assertEqual(warm["calls"] - warm["probes"], cold["calls"] - cold["probes"])
        self.assertTrue(results["trial_changed"]["rejected_prior"])
        self.assertIsNone(results["trial_changed"]["reused_from"])
        for name in ("trial_queue", "trial_cold", "trial_transfer", "trial_changed"):
            self.assertEqual(results[name]["test"]["exact_paths"], 32)
        self.assertEqual(results["plan"]["observed"], results["plan"]["predicted"])
        self.assertTrue(results["plan"]["goal_met"])

    def test_restart_and_planning(self):
        self.lab.learn("queue", list("xyz"), jobs)
        self.graph.db.close()
        self.open()
        self.lab.learn("file", list("xyz"), unread, prior="queue")
        self.assertEqual(self.lab.rollout("file", 9, [[6, 1], [8, 1]]), [9, 4, 0])
        self.assertEqual(self.lab.plan("file", 9, 0, [[6, 1]]), [[6, 1]] * 2)
        self.assertIsNone(self.lab.plan("file", 9, 0, [[6, 1]], horizon=1))
        self.assertEqual(self.lab.plan("file", 9, 9, [[1, 1]]), [])

    def test_no_publication_on_failed_checks(self):
        self.assertFalse(set(POOL).intersection(CHECK))

        def liar(*x):
            return jobs(*x) + int(x in CHECK)

        r = self.lab.learn("bad", list("abc"), liar)
        self.assertEqual(r["status"], "validation")
        with self.assertRaises(ValueError):
            self.lab.read("bad")

    def test_automatic_retrieval(self):
        self.lab.learn("jobs", list("xyz"), jobs)
        self.lab.learn("decoy", list("xyz"), lambda s, a, b: min(s + a, b), prior=None)
        result = self.lab.learn("file", list("abc"), unread)
        self.assertEqual(result["reused_from"], "jobs")

    def test_abstention(self):
        result = self.lab.learn("small", list("abc"), jobs, budget=1)
        self.assertEqual(result["status"], "budget")
        self.assertEqual(result["calls"], 1)
        result = self.lab.learn("unsupported", list("abc"), lambda s, u, v: s * u + v)
        self.assertFalse(result["accepted"])

    def test_immutability_and_invalid_inputs(self):
        self.lab.learn("queue", list("abc"), jobs)
        with self.assertRaises(ValueError):
            self.lab.learn("queue", list("abc"), unread)
        with self.assertRaises(ValueError):
            self.lab.learn("wrong", list("abc"), lambda *_: True)
        for actions in ([[1]], [[True, 1]], [[-1, 0]], [[1, 2]] * 257):
            with self.assertRaises(ValueError):
                self.lab.rollout("queue", 0, actions)
        self.assertEqual(self.lab.rollout("queue", 0, [[1, 0]]), [0, 1])
