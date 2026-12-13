import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from agi_engine import GraphModel
from benchmarks.knowledge import demo
from cognition.knowledge import Knowledge


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name) / "demo.db")
        self.open()

    def open(self):
        self.g = GraphModel(self.path)
        self.addCleanup(self.g.db.close)
        self.k = Knowledge(self.g, "art")

    def test_corrections(self):
        result = demo(self.k)
        self.assertEqual(result["test"]["answer"], "Summit")
        self.g.db.close()
        self.open()
        self.k.record("Studio Four", "based in", "Ridge", "revised", replace="Summit")
        answer = self.k.ask("Which city produced Delta?")
        self.assertEqual(answer["answer"], "Ridge")
        self.assertEqual(answer["evidence"][1][3], "revised")
        self.k.record("Studio One", "based in", "Ocean", "revised", replace="Harbor")
        self.assertEqual(self.k.ask("Which city produced Delta?")["status"], "stale")

    def test_ambiguity(self):
        demo(self.k)
        self.k.record("Studio Four", "based in", "West", "directory")
        self.assertEqual(
            self.k.ask("Which city produced Delta?")["status"], "ambiguous"
        )
        self.assertEqual(
            Knowledge(self.g, "else").ask("Which city produced Delta?")["status"],
            "unknown",
        )

    def test_checks(self):
        rows = []
        for a, b in zip("abc", "xyz"):
            self.k.record(a, "r", b, "data")
            rows.append([f"Locate {a}", a, b])
        self.assertEqual(
            self.k.learn("r", rows[:2], [["Locate c", "c", "wrong"]])["status"],
            "failed_check",
        )
        with self.assertRaises(ValueError):
            self.k.learn("r", rows[:2], [rows[0]])
        self.assertEqual(self.k.ask("Locate a")["status"], "unknown")
        for a, b in zip("abc", "xyz"):
            self.k.record(a, "another", b, "data")
        self.assertEqual(self.k.learn("r", rows[:2], rows[2:])["status"], "ambiguous")

    def test_reading(self):
        self.k.ingest("notes", "The amber sun.")
        self.assertEqual(self.k.ask("What is amber?")["sources"][0][0], "notes")
        self.k.ingest("notes", "Fresh entry.")
        self.assertEqual(self.k.ask("amber")["status"], "unknown")
        self.assertEqual(Knowledge(self.g, "other").ask("Fresh")["status"], "unknown")
        self.k.dialogue.turn("art", "Earth is larger than Moon.")
        self.assertEqual(self.k.ask("Is Moon smaller than Earth?")["verdict"], "YES")

    @unittest.skipUnless(find_spec("torch"), "Optional PyTorch")
    def test_training(self):
        import torch

        from neural.reading import fit
        from neural.trainer import load

        torch.set_num_threads(1)
        folder = Path(self.path).parent
        root = Path(__file__).parent / "examples/reading"
        output = folder / "reading.pt"
        with self.assertRaises(ValueError):
            fit(root / "train", root / "train", output, steps=1, tiny=True)
        result = fit(root / "train", root / "validation", output, steps=10, tiny=True)
        self.assertTrue(result["saved"])
        model, tok = load(output)
        self.assertEqual(model.config["width"], 64)
        self.assertEqual(tok.decode(tok.encode("Δ")), "Δ")
        with self.assertRaises(ValueError):
            fit(root / "train", root / "validation", output, steps=1, tiny=True)
