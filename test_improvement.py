import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agi_engine import GraphModel
from benchmarks.local_transfer import evaluate
from cognition.numeric import calculate, discover
from learning.improvement import Improvement, passes
from learning.local_trials import FIELDS, measure, observations
from learning.measured_rules import MeasuredRules


class LearningTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "graph.db"
        self.open()

    def open(self):
        self.graph = GraphModel(self.path)
        self.addCleanup(self.graph.db.close)
        self.learner = Improvement(self.graph)

    def test_sealed_measurements(self):
        for task in FIELDS:
            train, gate, test = [
                observations(task, split, 3, 48) for split in ("train", "gate", "test")
            ]
            self.assertEqual(len(dict(train + gate + test)), 144)
            tree = discover(train)
            self.assertIsNotNone(tree)
            for x, y in gate + test:
                self.assertEqual(calculate(tree, x), y)
        self.assertEqual(measure("write", (100, 200, 1)), 201)
        self.assertEqual(measure("page", (10, 12, 7)), 0)
        self.assertEqual(measure("pcm", (0, 2, 2)), 0)

    def test_new_domain(self):
        rules = MeasuredRules(self.learner)
        rows = [
            [[a, b], a * b]
            for a, b in [(1, 4), (3, 2), (7, 5), (0, 9), (2, 3), (2, 9), (4, 4), (5, 6)]
        ]
        data = {
            "fields": ["height", "width"],
            "source": "demo",
            "train": rows[:4],
            "check": rows[4:],
        }
        rules.learn("area", data)
        self.graph.db.close()
        self.open()
        rules = MeasuredRules(self.learner)
        self.assertEqual(rules.predict("area", [50, 32])["prediction"], 1600)
        self.assertEqual(rules.learn("surface", data)["reused_from"], "area")
        data["check"][1][1] = 17
        with self.assertRaisesRegex(ValueError, "validated"):
            rules.learn("bad", data)
        data["check"][1] = rows[0]
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            rules.learn("leak", data)

    def test_acceptance(self):
        prior = {"mae": 4, "worst": 8}
        self.assertFalse(passes(prior, {"mae": 2, "worst": 10}))
        self.assertFalse(passes(prior, {"mae": 4, "worst": 7}))
        self.assertTrue(passes(prior, {"mae": 3, "worst": 7}))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch optional")
    def test_real_training_rejection_restart_and_rollback(self):
        import torch

        saved_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, saved_threads)
        torch.set_num_threads(1)
        first = self.learner.cycle(100)
        self.assertTrue(any(row["promoted"] for row in first["tasks"].values()))
        self.assertEqual(evaluate(self.learner)["correct"], 128)
        outside = self.learner.estimate("write", [1200, 100, 25])
        self.assertTrue(outside["outside_trial_range"])
        self.assertEqual(outside["prediction"], 1200)
        self.assertIsNone(outside["neural_estimate"])
        self.graph.db.close()
        self.open()
        self.assertEqual(self.learner.head(), (1, 1))
        with patch("learning.improvement.passes", return_value=False):
            second = self.learner.cycle(1)
        self.assertFalse(any(row["promoted"] for row in second["tasks"].values()))
        for task in FIELDS:
            self.assertEqual(
                self.learner._read(1, task)[0], self.learner._read(2, task)[0]
            )
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.learner.rollback(1)
        self.learner.rollback(2)
        self.assertEqual(self.learner.head(), (1, 3))
        with (
            patch.object(self.graph, "_append", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            self.learner.cycle(1)
        self.assertEqual(self.learner.head(), (1, 3))
        self.assertEqual(
            self.graph.db.execute("SELECT count(*) FROM improvement_run").fetchone()[0],
            2,
        )
