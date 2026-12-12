import tempfile
import unittest
from pathlib import Path

from agi_engine import GraphModel
from benchmarks.filesystem import run as run_files
from benchmarks.foundations import discover, run
from learning.discovery import Discovery


class FoundationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "lab.db"
        self.open_graph()
        self.lab.register("unit", ["x", "y", "z"])

    def open_graph(self):
        self.graph = GraphModel(self.path)
        self.addCleanup(self.graph.db.close)
        self.lab = Discovery(self.graph)

    def test_revision_and_restart(self):
        result, _ = discover(self.lab, "unit", "switch", (1,0), True)
        self.assertEqual(result["rule"], {"set":"y", "value":1, "when":{"x":1}})
        self.assertEqual(self.lab.predict("unit", "switch", "100"), "110")
        self.graph.db.close()
        self.open_graph()
        change = self.lab.observe("unit", "switch", "100", "100", "100", "test", version=1)
        self.assertEqual(change, {"status":"revised", "version":2})
        self.assertIsNone(self.lab.plan("unit", "100", "110")["steps"])
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.lab.observe("unit", "switch", "100", "100", "110", "test", version=1)
        result, _ = discover(self.lab, "unit", "switch", (1,2), True)
        self.assertEqual(result["rule"]["when"], {"z":1})
        self.assertEqual(self.lab.predict("unit", "switch", "001"), "011")
        self.assertEqual({r["version"] for r in self.lab.history("unit","switch")}, {1,2})
        self.assertTrue(any(e["reason"] == "counterexample" for e in self.graph.recall("switch")))

    def test_controls_and_abstention(self):
        self.assertIsNone(self.lab.predict("unit","go","000"))
        with self.assertRaisesRegex(ValueError,"Unstable"):
            self.lab.observe("unit","go","000","001","001","test")
        self.assertFalse(self.lab.history("unit","go"))
        for _ in range(2):
            self.lab.observe("unit","go","000","000","001","test")
        self.assertEqual(len(self.lab.history("unit","go")), 1)
        self.assertFalse(self.lab.plan("unit","000","001")["steps"])
        self.lab.observe("unit","go","000","000","110","test")
        self.assertEqual(self.lab.inspect("unit","go")["status"],"unsupported")
        self.assertIsNone(self.lab.predict("unit","go","000"))

    def test_negative_and_conjoined_conditions(self):
        for _ in range(9):
            info = self.lab.inspect("unit","erase")
            if info["status"] == "identified":
                break
            state = info["probe"]
            actual = "010" if state[:2] == "01" else state
            self.lab.observe("unit","erase",state,state,actual,"test")
        self.assertEqual(info["rule"], {"set":"z", "value":0, "when":{"x":0,"y":1}})

    def test_transfer(self):
        for transfer in (True,False):
            stats = run(42, transfer)
            self.assertGreater(stats["unseen"], 0)
            self.assertEqual(stats["correct"], stats["unseen"])
            self.assertEqual(stats["reached"], 7)

    def test_real_files(self):
        result = run_files(self.graph)
        self.assertTrue(result["reached"])
        self.assertEqual(result["observed"], ["100","110","111"])
