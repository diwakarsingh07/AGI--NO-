import json
import tempfile
import unittest
from pathlib import Path

from agi_engine import GraphModel
from benchmarks.v9 import ROOT, measure
from cognition.analogies import programs, transfer
from cognition.nesting import teach
from cognition.research import Library


class Analogies(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "v9/transfer.json").read_text())

    def test_transfer(self):
        self.assertEqual(transfer(self.data)["answer"], 1)
        self.assertEqual(len(programs(4)), 845)

    def test_ambiguity(self):
        self.data.update(support=[], checks=[])
        self.data["query"] = {"cached": 1, "online": 0, "verified": 0}
        result = transfer(self.data)
        self.assertEqual(result["status"], "ambiguous")
        self.assertIn("next_example", result)

    def test_inconsistent(self):
        self.data["checks"] = [[{"cached": 0, "online": 0, "verified": 0}, 1]]
        self.assertEqual(transfer(self.data)["status"], "inconsistent")

    def test_bad_rows(self):
        for row in [
            self.data["support"][0][0],
            {},
            {"cached": 2, "online": 0, "verified": 0},
        ]:
            with self.assertRaises(ValueError):
                transfer(dict(self.data, query=row))
        with self.assertRaises(ValueError):
            transfer(dict(self.data, checks=self.data["support"]))

    def test_generated(self):
        s = measure(seed=221, count=15)["scores"]
        self.assertEqual(s["matched_transfer"]["wrong"], 0)
        self.assertGreater(
            s["matched_transfer"]["correct"], s["matched_target_only"]["correct"]
        )
        self.assertEqual(s["changed_target_only"]["wrong"], 0)


class Nesting(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = str(Path(tmp.name) / "v9.db")
        self.connect()
        self.lib.ingest(ROOT / "v8/facts.txt")
        self.lesson = json.loads((ROOT / "v9/nest.json").read_text())
        self.assertEqual(teach(self.lib, self.lesson)["status"], "learned")

    def connect(self):
        g = GraphModel(self.db)
        self.addCleanup(g.db.close)
        self.lib = Library(g, "demo")

    def test_restart(self):
        self.lib.db.close()
        self.connect()
        q = "Where does the boss of River work?"
        result = self.lib.ask(q, nested=True)
        self.assertEqual(result["answer"], "Annex")
        self.assertEqual(len(result["steps"]), 2)
        self.assertEqual(self.lib.ask(q, nested=True, budget=1)["status"], "budget")

    def test_rollback(self):
        self.lesson["checks"][0][1] = "False"
        self.assertEqual(teach(self.lib, self.lesson)["status"], "failed_check")
        self.assertEqual(
            self.lib.ask("Who manages River's office?", nested=True)["answer"], "Luca"
        )

    def test_reject(self):
        for q in [
            "Who does not manage River?",
            "Who manages River and Vega?",
            "What is the city of the office of River's boss?",
        ]:
            self.assertEqual(self.lib.ask(q, nested=True)["answer"], "UNKNOWN")

    def test_stale(self):
        with self.lib.db:
            self.lib.db.execute("DELETE FROM research_fact WHERE subject='Aria'")
        self.assertEqual(
            self.lib.ask("Who manages River?", nested=True)["status"], "stale_lesson"
        )
