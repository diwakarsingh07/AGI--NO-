import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from agi_engine import AxiomGraph, GraphModel
from cognition.reasoning import solve
from cognition.world_model import rollout
from learning.acquisition import acquire, apply
from learning.consolidation import consolidate
from neural.tokenizer import Tokenizer


class CoreTest(unittest.TestCase):
    def test_checked_derivations(self):
        graph = AxiomGraph(":memory:")
        self.addCleanup(graph.db.close)
        for prompt, expected in [
            ("The sum of n terms of two arithmetic series are in the ratio of (7n + 1) : (4n + 27). Find the ratio of their nth term.", "(14n-6):(8n+23)"),
            ("AP sum ratio (3n-7):(6n+1)", "(6n-10):(12n-5)"),
            ("A before B. C before D. Is A before C?", "UNKNOWN"),
            ("A before B. B before A. Is A before B?", "CONTRADICTION"),
            ("A before B. B before C. Is C before A?", "NO")]:
            first = solve(graph, prompt)
            self.assertEqual(first["answer"], expected)
            self.assertEqual(solve(graph,prompt), first)
        with self.assertRaises(ValueError):
            solve(graph, "AP sum ratio (3n-7):(6n-12)")

    def test_induction(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"data.json"
            db = Path(folder)/"graph.db"
            data = dict(name="map", source="fixture", train=[[0,1],[1,3],[2,5]],
                        check=[[4,9],[5,11]])
            path.write_text(json.dumps(data))
            graph = AxiomGraph(db)
            node = acquire(graph,path)["node"]
            graph.db.close()
            graph = AxiomGraph(db)
            self.assertEqual(apply(graph,node,10), "21")
            data["check"][1][1] = 0
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                acquire(graph,path)
            graph.db.close()

    def test_world(self):
        graph = GraphModel(":memory:")
        self.addCleanup(graph.db.close)
        for _ in range(3):
            graph.observe("A","go","B")
        graph.observe("A","go","C")
        graph.observe("B","end","D")
        self.assertEqual(rollout(graph,"A",["go","end"])["unknown_mass"], 0.25)
        self.assertEqual(consolidate(graph)[0]["support"],3)

    def test_unicode(self):
        tok = Tokenizer.fit(["a a"])
        self.assertEqual(tok.decode(tok.encode("a गति Ω")), "a गति Ω")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch")
    def test_causality(self):
        import torch
        from neural.transformer import Decoder
        model = Decoder(width=16, layers=1, heads=2, context=4, vocab=259).eval()
        with torch.no_grad():
            logits = model(torch.tensor([[1,5,6],[1,5,7]]))
        torch.testing.assert_close(logits[0,:2], logits[1,:2])
