import tempfile
import unittest
from pathlib import Path

from agi_engine import AxiomGraph, GraphModel


class MemoryTests(unittest.TestCase):
    def test_restart_replay_and_routine_revision(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.db"
            g = GraphModel(path)
            g.focus("C", ["A"], ["stay offline"])
            g.observe("A", "jump", "C")
            g.observe("A", "walk", "B")
            g.observe("B", "finish", "C")
            g.learn_routine("route", "A", "C")
            for _ in range(4):
                g.observe("A", "jump", "D", expected="C", source="sim")
            g.db.close()
            g = GraphModel(path)
            self.assertEqual(g.context, {})
            event = g.recall("jump")[0]
            self.assertEqual(event["source"], "sim")
            self.assertIsNotNone(event["previous"])
            self.assertTrue(g.review_routine("route")["changed"])
            self.assertEqual(g.replay_episode(event["id"])[1], [("walk","B"),("finish","C")])
            self.assertEqual(g.reflect("jump")[0], ("A","C","D",4))
            self.assertEqual(g.db.execute("SELECT sum(count) FROM edge").fetchone()[0], 7)
            g.db.close()

    def test_retention_and_trust(self):
        g = GraphModel(":memory:")
        self.addCleanup(g.db.close)
        for _ in range(20):
            g.remember("AP", "assumed", source="guess")
        self.assertEqual(len(g.working), 16)
        self.assertEqual(g.reflect("AP"), [])
        g.remember("AP", "failed", expected="pass", source="review")
        self.assertEqual(g.forget(0), 20)
        self.assertIsNone(g.recall("AP")[0]["previous"])
        self.assertEqual(g.recall("assumed"), [])

    def test_duplicate_verdict(self):
        g = AxiomGraph(":memory:")
        self.addCleanup(g.db.close)
        a = g.node("axiom", "a", "test")
        b = g.node("conclusion", "b", "test")
        bridge = g.bridge("IMPLIES", [a], [], b, "test")
        for _ in range(2):
            g.feedback("case1", bridge, False)
        self.assertEqual(len(g.recall("bridge")), 1)
        self.assertEqual(g.reflect(f"bridge {bridge}"), [("case1","pass","fail",1)])
