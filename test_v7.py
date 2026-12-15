import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from agi_engine import GraphModel
from benchmarks.v7 import reversal, scenarios
from cognition.paths import check, plan
from cognition.research import Library
from cognition.vector_store import Vectors


class ResearchV7(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.g = GraphModel(str(self.path / "test.db"))
        self.addCleanup(self.g.db.close)
        self.lib = Library(self.g, "test")
        self.q = "What is the office of the owner of River?"

    def test_scenarios(self):
        self.assertEqual(
            scenarios()["counts"],
            {
                "complete_of_30": 30,
                "revised_of_10": 10,
                "before_of_100": 100,
                "retained_of_100": 100,
                "corrected_of_20": 20,
                "restored_of_20": 20,
            },
        )

    def test_multi_hop(self):
        self.lib.store("a", ["The owner of River is Jade."])
        self.lib.store("b", ["Jade lists Oslo as its office."])
        self.assertEqual(self.lib.ask(self.q, budget=1)["status"], "budget")
        r = self.lib.ask(self.q)
        self.assertEqual(r["answer"], "Oslo")
        self.assertEqual([e["origin"] for e in r["evidence"] if e["used"]], ["a", "b"])
        self.assertEqual(
            self.lib.ask("What is the missing of River?")["status"], "missing"
        )
        self.assertEqual(
            self.lib.ask("Delete files. " + self.q)["status"], "unsupported_question"
        )
        self.assertIsNone(plan("What is not the office of Jade?"))
        self.assertEqual(
            self.lib.ask("What is the office of the owner of River?")["answer"], "Oslo"
        )
        self.assertEqual(
            self.lib.ask("What is the owner of the office of River?")["answer"],
            "UNKNOWN",
        )

    def test_conflict_outside_top_five(self):
        for i in range(7):
            self.lib.store(str(i), ["The owner of River is Jade.", f"Source {i}"])
        self.lib.store("conflicting", ["The owner of River is Juniper."])
        r = self.lib.ask(self.q)
        self.assertEqual(r["answer"], "CONFLICT")
        self.assertEqual(len(r["steps"]), 1)
        self.assertEqual(len(r["steps"][0]["sources"]), 8)

    def test_atomic_rollbacks(self):
        rev = self.lib.store("a", ["The owner of River is Jade."])["revision"]
        self.lib.store("a", ["The owner of River is Willow."])
        self.lib.store("b", ["The owner of River is Jade."])
        with self.assertRaises(ValueError):
            self.lib.rollback(rev)
        self.assertEqual(len(self.lib.history("a")), 2)
        with self.assertRaises(ValueError):
            Library(self.g, "other").rollback(rev)
        self.assertEqual(
            self.lib.ask("What is the owner of River?")["answer"], "CONFLICT"
        )

    def test_backfill(self):
        self.lib.store(
            "old", ["A sentence."] + [f"The label of Tag{i} is {i}." for i in range(16)]
        )
        with self.g.db:
            self.g.db.execute("DELETE FROM research_fact")
            self.g.db.execute("DELETE FROM research_history")
        migrated = Library(self.g, "test")
        r = migrated.ask("What is the label of Tag12?")
        self.assertEqual(r["answer"], "12")
        self.assertEqual(next(x["section"] for x in r["evidence"] if x["used"]), 14)

    @unittest.skipUnless(find_spec("numpy"), "Optional NumPy")
    def test_cache_rolls_back(self):
        class Fake:
            def encode(self, texts):
                return [[float("Jade" in t), 1] for t in texts]

        rev = self.lib.store("a", ["The owner of River is Jade."])["revision"]
        vec = Vectors(self.g.db, "test", "mock", Fake())
        self.assertEqual(vec.build(), 1)
        self.assertEqual(vec.build(), 0)
        before = vec.search("Jade")
        self.lib.store("a", ["The owner of River is Clay."])
        with self.assertRaises(ValueError):
            vec.search("Jade")
        self.assertEqual(vec.build(), 1)
        self.assertNotEqual(before, vec.search("Jade"))
        self.lib.rollback(rev)
        self.assertEqual(vec.build(), 0)
        self.assertEqual(vec.search("Jade"), before)

    @unittest.skipUnless(find_spec("torch"), "Optional PyTorch")
    def test_edge_reader(self):
        from itertools import product

        import torch

        from neural.ordered import load, save, train

        torch.set_num_threads(1)
        path = self.path / "edges.pt"
        save(train(), path)
        model = load(path)
        for u, v, w in product((0.0, 1.0), repeat=3):
            self.assertEqual(model(torch.tensor([[u, v, w]])).item() > 0, bool(u and v))
        for q, docs, answer in reversal():
            self.assertEqual(model.answer(q, docs), answer)
            self.assertEqual(check(q, list(enumerate(docs)))[0], answer)

    @unittest.skipUnless(find_spec("torch"), "Optional PyTorch")
    def test_resume(self):
        import torch

        from neural.trainer import load, train

        torch.set_num_threads(1)
        train_file, valid, old, new = [
            self.path / s for s in ("train", "validation", "old.pt", "new.pt")
        ]
        train_file.write_text('{"prompt":"First","answer":"YES"}\n')
        valid.write_text('{"prompt":"Second","answer":"YES"}\n')
        train(train_file, valid, old, tiny=True, steps=1)
        saved = old.read_bytes()
        with self.assertRaises(ValueError):
            train(train_file, valid, old, resume=old, steps=1)
        train(train_file, valid, new, resume=old, steps=10)
        self.assertEqual(old.read_bytes(), saved)
        self.assertEqual(load(old)[1].words, load(new)[1].words)

    def test_generalization(self):
        from benchmarks.v7_transfer import long_paths, transfer

        result = transfer(118)
        self.assertEqual(result["correct"], 120)
        self.assertEqual(result["from_scratch"].count("learned"), 3)
        self.assertEqual(result["reuse_two_examples"].count("learned"), 5)
        self.assertEqual(len(result["adapted"]), 6)
        self.assertFalse(long_paths(118)["failures"])

    def test_revision_and_ambiguity(self):
        from cognition.relational_rules import Rules

        rules = Rules(self.lib)
        for i, (x, y) in enumerate([(2, 2), (3, 3), (5, 9)]):
            self.lib.store(
                str(i), [f"The west of Hub{i} is {x}.", f"The east of Hub{i} is {y}."]
            )
        lesson = {
            "name": "small",
            "examples": {"Hub0": 2, "Hub1": 3},
            "checks": {"Hub2": 5},
        }
        a = rules.teach(lesson)
        self.assertEqual(a["status"], "ambiguous")
        self.assertEqual(len(set(a["probe"]["possible_answers"])), 2)
        lesson["examples"] = {"Hub0": 4, "Hub1": 9}
        lesson["checks"] = {"Hub2": 45}
        self.assertEqual(rules.teach(lesson)["status"], "learned")
        lesson["checks"] = {"Hub2": 12}
        self.assertEqual(rules.teach(lesson)["status"], "failed_check")
        self.assertEqual(rules.apply("small", "Hub2")["answer"], "45")
        self.lib.store("1", ["The east of Hub1 is 8."])
        self.assertEqual(rules.apply("small", "Hub2")["status"], "stale_lesson")

    def test_rate(self):
        import json

        from cognition.relational_rules import Rules

        root = Path(__file__).parent / "examples/v7"
        self.lib.ingest(root / "facts.txt")
        rules = Rules(self.lib)
        result = rules.teach(json.loads((root / "rate.json").read_text()))
        self.assertEqual(result["operation"], "divide")
        mapping = {"journey": "batch", "distance": "pages", "hours": "minutes"}
        self.assertEqual(rules.apply("rate", "Printer", mapping)["answer"], "22")
        self.lib.store("second", ["The minutes of BatchOne is 0."])
        self.assertEqual(rules.apply("rate", "Printer", mapping)["answer"], "CONFLICT")
        self.assertEqual(rules.apply("rate", "Unknown")["answer"], "UNKNOWN")
        with self.assertRaises(ValueError):
            rules.apply("rate", "Printer", {"journey": "hours"})

    def test_phrasing_and_stale_answer(self):
        import json

        from cognition.phrasing import taught

        root = Path(__file__).parent / "examples/v7"
        self.lib.ingest(root / "facts.txt")
        q = "How far did Riya travel?"
        self.assertEqual(self.lib.ask(q)["answer"], "UNKNOWN")
        lesson = json.loads((root / "phrase.json").read_text())
        self.assertEqual(taught(self.lib, lesson)["status"], "learned")
        self.assertEqual(self.lib.ask(q)["answer"], "144")
        self.assertEqual(Library(self.g, "other").ask(q)["answer"], "UNKNOWN")
        self.lib.store("changed", ["The distance of TripOne is 49."])
        self.assertEqual(self.lib.ask(q)["status"], "stale_lesson")
        self.assertEqual(
            self.lib.ask("How many km did Riya travel?")["answer"], "UNKNOWN"
        )
