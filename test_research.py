import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from agi_engine import GraphModel
from benchmarks.dossiers import build, fingerprint, validate
from benchmarks.research import run
from cognition.evidence import read
from cognition.research import Library


class ResearchTests(unittest.TestCase):
    def test_holdout_separation(self):
        self.assertEqual(validate()["final"], 100)
        self.assertEqual(fingerprint(*build("dev")), fingerprint(*build("dev")))
        self.assertNotEqual(fingerprint(*build("dev")), fingerprint(*build("final")))

    def test_dev(self):
        result = run()
        self.assertEqual(len(result["rows"]), 400)
        self.assertEqual(result["stats"]["none"]["rule_total"], 15)
        self.assertGreaterEqual(result["stats"]["expanded"]["evidence_of_70"], 63)
        self.assertGreater(
            result["stats"]["expanded"]["rule_total"],
            result["stats"]["lexical"]["rule_total"],
        )
        for r in result["rows"]:
            if r["supported"]:
                self.assertTrue(
                    set(r["required"])
                    <= set(r["citations"])
                    <= set(dict(r["passages"]))
                )

    def test_refuse_unrelated(self):
        self.assertEqual(
            read("Who owns Delta?", [("d", "Delta lists Alice as its owner.")])[0],
            "UNKNOWN",
        )
        self.assertEqual(read("What is the owner of Delta?", [])[0], "UNKNOWN")

    def test_local_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            g = GraphModel(str(Path(tmp) / "memory.db"))
            self.addCleanup(g.db.close)
            lib = Library(g, "lab")
            f = Path(tmp) / "notes.html"
            f.write_text(
                "<script>The owner of River is Wrong.</script><p>The owner of River is Jade.</p><p>Jade lists Oslo as its office.</p>"
            )
            lib.ingest(f, "https://example.org/demo")
            q = "What is the office of the owner of River?"
            self.assertEqual(lib.ask(q)["answer"], "Oslo")
            self.assertEqual(Library(g, "other").ask(q)["answer"], "UNKNOWN")
            with self.assertRaises(ValueError):
                lib.ingest(f, "https://example.org/copy")
            f.write_text("<p>Jade lists Bonn as its office.</p>")
            lib.ingest(f)
            self.assertEqual(lib.ask(q)["answer"], "CONFLICT")
            f.write_text("<p>The owner of River is Jade.</p>")
            lib.ingest(f, "https://example.org/demo")
            self.assertEqual(lib.ask(q)["answer"], "Bonn")

    @unittest.skipUnless(find_spec("torch"), "Optional PyTorch")
    def test_cache_matches_decoder(self):
        import torch

        from neural.cached import greedy
        from neural.tokenizer import Tokenizer
        from neural.transformer import Decoder

        torch.manual_seed(92)
        torch.set_num_threads(1)
        model = Decoder(vocab=259, width=32, layers=2, heads=4, context=48).eval()
        rows = [[1, 45, 99, 10], [1], [1, 201, 190, 202, 78, 5]]
        actual = greedy(model, Tokenizer(), rows, 8)
        for row, answer in zip(rows, actual):
            expected = []
            with torch.no_grad():
                for _ in range(8):
                    token = (
                        model(torch.tensor([row + expected]))[0, -1, 2:].argmax().item()
                        + 2
                    )
                    if token == 2:
                        break
                    expected.append(token)
            self.assertEqual(answer, expected)

    @unittest.skipUnless(find_spec("torch"), "Optional PyTorch")
    def test_save_reload(self):
        import torch

        from benchmarks.perturb import evaluate
        from neural.selector import load, save, train

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "select.pt"
            save(train(), path)
            result = evaluate(load(path))
            self.assertGreaterEqual(sum(r["selector"] for r in result.values()), 100)
