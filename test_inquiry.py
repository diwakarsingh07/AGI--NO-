import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agi_engine import GraphModel
from cognition.investigator import Investigator


class InquiryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.graph = GraphModel(self.root / "lab.db")
        self.addCleanup(self.graph.db.close)
        self.agent = Investigator(self.graph)

    def test_revision_and_isolation(self):
        self.agent.teach("build", "order", [("A", "B"), ("B", "C")], "user")
        result = self.agent.investigate("build", "Is C after A?")
        self.assertEqual(result["verdict"], "YES")
        self.assertEqual(len(result["evidence"]), 2)
        self.assertEqual(
            self.agent.investigate("other", "Is C after A?")["verdict"], "UNKNOWN"
        )
        self.agent.teach("build", "order", [("C", "A")], "user")
        self.assertEqual(
            self.agent.investigate("build", "Is C after A?")["verdict"], "CONTRADICTION"
        )
        self.agent.teach("build", "order", [("C", "B")], "correction")
        self.assertEqual(
            self.agent.investigate("build", "Is C after A?")["verdict"], "NO"
        )

    def test_tie_retracts_old_evidence(self):
        for name, content in [("A", "a"), ("B", "bb")]:
            (self.root / name).write_text(content)
        self.agent.measure("x", self.root, "A", "B")
        self.assertEqual(
            self.agent.investigate("x", "Is A smaller than B?")["verdict"], "YES"
        )
        (self.root / "A").write_text("aa")
        self.agent.measure("x", self.root, "A", "B")
        self.assertEqual(
            self.agent.investigate("x", "Is A smaller than B?")["verdict"], "UNKNOWN"
        )

    def test_probes_and_limits(self):
        self.agent.teach("lab", "order", [("A", "B"), ("C", "D")], "sim")
        attempts = []

        def probe(left, right):
            attempts.append((left, right))
            return left, right, "measured"

        self.agent.investigate("lab", "Is A before D?", probe=probe, budget=0)
        self.assertFalse(attempts)
        result = self.agent.investigate("lab", "Is A before D?", probe=probe, budget=1)
        self.assertEqual(attempts, [("B", "C")])
        self.assertEqual(result["verdict"], "YES")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch optional")
    def test_verification_and_replay(self):
        import torch

        from neural.relations import save_relations
        from neural.replay import adapt

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.agent.teach("task", "order", [("A", "B"), ("B", "C")], "demo")
        with patch("neural.relations.propose", return_value="NO"):
            result = self.agent.investigate("task", "Is A before C?", model=object())
        self.assertEqual(result["verdict"], "YES")
        self.assertTrue(result["corrected"])
        base = self.root / "base.pt"
        save_relations(base, steps=2)
        snapshot = base.read_bytes()
        output = self.root / "candidate.pt"
        report = adapt(self.agent, base, output, steps=2)
        self.assertEqual(report["cases"], 1)
        self.assertEqual(report["accepted"], output.exists())
        self.assertEqual(base.read_bytes(), snapshot)
