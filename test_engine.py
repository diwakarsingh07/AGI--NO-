import tempfile
import unittest
from pathlib import Path
from agi_engine import GraphModel


class ModelTest(unittest.TestCase):
    def test_feedback_changes_plan_after_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "memory.db"
            model = GraphModel(path)
            model.observe("A", "shortcut", "C")
            model.observe("A", "walk", "B")
            model.observe("B", "finish", "C")
            self.assertEqual(model.plan("A", "C")[1], [("shortcut", "C")])
            for _ in range(4):
                model.observe("A", "shortcut", "D")
            model.db.close()
            model = GraphModel(path)
            self.addCleanup(model.db.close)
            self.assertEqual(model.plan("A", "C"), ("found", [("walk", "B"), ("finish", "C")]))
            self.assertEqual(model.plan("D", "C")[0], "no known path")
            self.assertEqual(model.plan("A", "C", 0)[0], "search limit")
            self.assertEqual(model.plan("A", "?")[0], "unknown state")
