import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agi_engine import GraphModel
from benchmarks.v8 import run
from cognition.grounded import induce
from cognition.research import Library
from neural.pair_order import sort_cues


class V8(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = str(Path(temp.name) / "v8.db")
        self.connect()
        self.root = Path(__file__).parent / "examples/v8"
        self.lesson = json.loads((self.root / "lesson.json").read_text())
        self.lib.ingest(self.root / "facts.txt")

    def connect(self):
        self.g = GraphModel(self.db)
        self.addCleanup(self.g.db.close)
        self.lib = Library(self.g, "test")

    def ask(self, q, **options):
        return self.lib.ask(q, induced=True, **options)

    def test_discovery(self):
        q = "Please find the city of the office of the boss of River."
        self.assertEqual(self.ask(q)["status"], "untrained")
        report = induce(self.lib, self.lesson)
        self.assertEqual(report["meanings"]["city"], ["building", "town"])
        self.g.db.close()
        self.connect()
        with (
            patch("cognition.paths.plan", side_effect=AssertionError),
            patch("cognition.research.resolve", side_effect=AssertionError),
        ):
            r = self.ask(q)
        self.assertEqual(r["answer"], "Oslo")
        self.assertEqual(
            [s["relation"] for s in r["steps"]],
            ["supervisor", "location", "building", "town"],
        )
        self.assertEqual(sum(e["used"] for e in r["evidence"]), 4)
        self.assertEqual(self.ask(q, budget=3)["status"], "budget")
        self.assertEqual(self.ask("Find River's office's boss.")["answer"], "Luca")
        self.assertEqual(self.ask("Find River's boss's office.")["answer"], "Annex")
        self.assertEqual(
            Library(self.g, "other").ask(q, induced=True)["status"], "untrained"
        )

    def test_uncertainty(self):
        induce(self.lib, self.lesson)
        for q, status in [
            ("Find River's previous boss.", "unseen_word"),
            ("Office of River's boss?", "uncertain_order"),
            ("Find River's boss and Aria's boss.", "need_one_subject"),
            ("Find River's city.", "missing"),
            ("River?", "no_concept"),
            ("Find River's city city city city.", "budget"),
        ]:
            self.assertEqual(self.ask(q)["status"], status)
        self.lib.store("new", ["The supervisor of River is Other."])
        self.assertEqual(self.ask("River's boss?")["answer"], "CONFLICT")

    def test_rollback_and_rejection(self):
        induce(self.lib, self.lesson)
        self.lesson["checks"][0][1] = "Wrong"
        self.assertEqual(induce(self.lib, self.lesson)["status"], "failed_check")
        self.assertEqual(self.ask("Find River's boss.")["answer"], "Jade")
        rev = self.lib.store("source", ["The supervisor of Aria is Bea."])["revision"]
        self.lib.store("source", ["The supervisor of Aria is Other."])
        self.assertEqual(self.ask("River's boss?")["status"], "stale_lesson")
        self.lib.rollback(rev)
        self.assertEqual(self.ask("River's boss?")["answer"], "Jade")

    def test_probe_separates_alternatives(self):
        self.lib.store(
            "extra",
            [
                "The friend of Aria is Bea.",
                "The friend of Cyra is Dion.",
                "The friend of River is Dani.",
            ],
        )
        r = induce(self.lib, self.lesson)
        self.assertEqual(r["status"], "ambiguous_words")
        self.assertEqual(r["probe"]["subject"], "River")
        self.assertEqual(set(r["probe"]["alternatives"]), {"Dani", "Jade"})
        self.lesson["examples"].append(["Find River's boss.", "Jade"])
        self.assertEqual(induce(self.lib, self.lesson)["status"], "learned")

    def test_leakage(self):
        self.lesson["checks"] = [["Find Aria's boss.", "Bea"]]
        with self.assertRaises(ValueError):
            induce(self.lib, self.lesson)

    def test_random_conventions(self):
        r = run(502, 2)
        self.assertEqual(r["exact_lexicons"], 2)
        self.assertEqual(r["error_count"], 0)
        self.assertEqual(r["scores"]["concepts_4"]["fixed_anchor_answer"], 12)
        self.assertEqual(r["unknown_word_abstentions"], 20)

    def test_cycles_and_low_margin(self):
        cues = [(1, ["r"]), (2, ["s"]), (3, ["t"])]
        with patch(
            "neural.pair_order.predict", side_effect=[([], 3), ([], -2), ([], 4)]
        ):
            self.assertIsNone(sort_cues({}, cues, 0, 5, [[0.0, 0.0]]))
        with patch("neural.pair_order.predict", return_value=([], 0.1)):
            self.assertIsNone(sort_cues({}, cues, 0, 5, [[0.0, 0.0]]))

    def test_extend_replays_and_rejects(self):
        induce(self.lib, self.lesson)
        extra = json.loads((self.root / "more.json").read_text())
        self.assertEqual(self.ask("Who supervises River?")["answer"], "UNKNOWN")
        self.assertEqual(induce(self.lib, extra, extend=True)["status"], "learned")
        self.assertEqual(self.ask("Who supervises River?")["answer"], "Jade")
        self.assertEqual(self.ask("Find River's office's boss.")["answer"], "Luca")
        bad = {"checks": [["What is the boss of Vega?", "Bad"]]}
        self.assertEqual(induce(self.lib, bad, extend=True)["status"], "failed_check")
        self.assertEqual(self.ask("Who supervises River?")["answer"], "Jade")

    def test_mixed_order_requires_grounding(self):
        induce(self.lib, self.lesson)
        extra = json.loads((self.root / "more.json").read_text())
        induce(self.lib, extra, extend=True)
        r = self.ask("Where does the boss of River work?")
        self.assertEqual(r["status"], "uncertain_order")
        self.assertIn("clarification", r)
        self.assertEqual(self.ask("Where does River's boss work?")["answer"], "Annex")
