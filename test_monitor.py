import tempfile
import unittest
from pathlib import Path

from agi_engine import GraphModel


class MonitorTest(unittest.TestCase):
    def test_correction(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.db"
            model = GraphModel(path)
            model.observe("A", "fast", "C")
            self.assertEqual(model.decide("A", "C")["status"], "need evidence")
            for _ in range(3):
                model.observe("A", "fast", "C")
                model.observe("A", "walk", "B")
                model.observe("B", "finish", "C")
            first = model.decide("A", "C")
            self.assertEqual(first["action"], "fast")
            model.db.close()
            model = GraphModel(path)
            self.addCleanup(model.db.close)
            self.assertEqual(model.report("A", "C"), [])
            for _ in range(2):
                self.assertFalse(model.resolve(first["id"], "A", "sim"))
            self.assertEqual(model.assess("A", "fast", "C")["support"], 5)
            with self.assertRaises(ValueError):
                model.resolve(first["id"], "C", "sim")
            retry = model.decide("A", "C", correction_of=first["id"])
            self.assertEqual(retry["action"], "walk")
            self.assertTrue(model.resolve(retry["id"], "B", "sim"))
            failure, correction = model.report("A", "C")
            self.assertAlmostEqual(failure["brier"], (5/6)**2)
            self.assertEqual(correction["corrected_steps"], 1)
            with self.assertRaises(ValueError):
                model.decide("A", "C", correction_of=first["id"])

    def test_weak_second_step(self):
        model = GraphModel(":memory:")
        self.addCleanup(model.db.close)
        for _ in range(3):
            model.observe("A", "walk", "B")
        model.observe("B", "finish", "C")
        self.assertEqual(model.decide("A", "C")["status"], "need evidence")
        self.assertEqual(model.plan("A", "C")[0], "found")
