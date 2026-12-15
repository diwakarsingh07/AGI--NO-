import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from benchmarks.v30 import ROOT, run
from cognition.experiment_lab import Lab, simulator
from cognition.mechanisms import InconsistentEvidence, World, concept, records, space


def lesson(name):
    return json.loads((ROOT / (name + ".json")).read_text())


class StructuralTests(unittest.TestCase):
    def test_all_ternary_functions(self):
        self.assertEqual(len(space(3, 3).functions), 256)
        for t in range(256):
            w = World(["x", "y", "z"], ["w"], 1, ceiling=3)
            for i in range(8):
                w.observe(records(w.controls, i), {}, {"w": t >> i & 1})
            self.assertEqual(w.live["w"].bit_count(), 1)
            for i in range(8):
                self.assertEqual(
                    w.predict(records(w.controls, i))["local"]["w"], t >> i & 1
                )

    def test_five_probes_can_mislead(self):
        w = World(["light", "water", "shade"], ["growth", "bloom"], 1, ceiling=2)
        oracle = simulator(w, lesson("garden")["simulator"])
        w.investigate(oracle, 5, joint=False)
        self.assertIsNotNone(w.experiment())
        w.investigate(oracle, 40)
        self.assertEqual(w.explain()["growth"]["parents"], ["light", "water"])
        self.assertEqual(w.degree, 2)
        self.assertIsNone(w.experiment())

    def test_clamps_and_atomic_observations(self):
        w = World(["x"], ["a", "b"])
        before = w.live.copy()
        w.observe({"x": 0}, {"a": 1}, {"a": 1, "b": 0})
        self.assertEqual(before["a"], w.live["a"])
        saved = w.live.copy()
        with self.assertRaises(InconsistentEvidence):
            w.observe({"x": 0}, {}, {"a": 1, "b": 1})
        self.assertEqual(w.live, saved)
        self.assertEqual(len(w.events), 1)

    def test_shared_mechanism_effect(self):
        w = World(["x"], ["before", "after"])
        self.assertEqual(w.effect({"x": 1}, "after", "before")["possible_deltas"], [0])
        self.assertEqual(
            w.effect({"x": 1}, "before", "after")["possible_deltas"], [-1, 0, 1]
        )

    def test_prior_cannot_plan(self):
        w = World(["x", "y"], ["out"], 2, {"out": concept(8, 2)})
        x = {"x": 1, "y": 1}
        self.assertEqual(w.predict(x)["local"]["out"], "UNKNOWN")
        self.assertEqual(w.predict(x)["conditional_on_import"]["out"], 1)
        self.assertEqual(w.plan(x, {"out": 1})["status"], "uncertain")
        w.observe(x, {}, {"out": 0})
        self.assertEqual(w.predict(x)["conditional_on_import"], "refuted")

    def test_minimum_changes(self):
        w = World(["x", "y"], ["out"])
        w.investigate(simulator(w, {"out": [["x", "y"], "0001"]}), 4)
        self.assertEqual(w.plan({"x": 0, "y": 1}, {"out": 1})["change"], ["x"])
        with self.assertRaises(ValueError):
            w.investigate(None, 129)
        with self.assertRaises(ValueError):
            w.observe({"x": True, "y": 1}, {}, {"out": 1})

    def test_benchmark(self):
        report = run(seed=4423, count=6)
        self.assertEqual(report["systems"]["identified"], 6)
        self.assertEqual(report["systems"]["optimal_or_unreachable"], 6)
        self.assertEqual(report["transfer"]["scores"]["changed/6/import"]["wrong"], 0)
        self.assertEqual(len(report["local_transfer"]["unseen"]), 5)


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "state.db"
        self.connect()
        self.garden.commit(lesson("garden"))

    def connect(self):
        self.db = sqlite3.connect(self.path)
        self.addCleanup(self.db.close)
        self.garden = Lab(self.db, "garden")
        self.cache = Lab(self.db, "cache")

    def test_restart_and_restore(self):
        self.cache.commit(lesson("cache"))
        self.db.close()
        self.connect()
        q = {"task": "predict", "inputs": {"fresh": 1, "local": 1}}
        self.assertEqual(self.cache.query(q)["local"]["hit"], "UNKNOWN")
        self.cache.commit(lesson("continue"))
        self.assertEqual(self.cache.query(q)["local"]["hit"], 1)
        self.assertEqual(
            self.cache.query({**q, "revision": 1})["local"]["hit"], "UNKNOWN"
        )
        self.cache.commit({"base": 2, "restore": 1})
        self.assertEqual(self.cache.query(q)["local"]["hit"], "UNKNOWN")
        self.assertEqual(self.cache.query({})["parent"], 1)
        self.assertEqual(self.garden.query({})["revision"], 1)

    def test_failure_preserves_snapshot(self):
        old = self.garden.query({})
        for request in [
            {"base": 0},
            {"base": 1, "checks": [[{}, {}, {"bloom": 0}]]},
            {"base": 1, "events": [[{}, {}, {}]]},
            {"base": 1, "restore": 4},
        ]:
            with self.assertRaises(ValueError):
                self.garden.commit(request)
            self.assertEqual(old, self.garden.query({}))

    def test_unknown_words_and_interventions(self):
        def ask(s):
            return self.garden.query({"task": "ask", "text": s})

        self.assertEqual(
            ask("With water on, with light on, with shade off, will bloom happen?")[
                "answer"
            ],
            "YES",
        )
        self.assertEqual(ask("Hold growth low, will bloom happen?")["answer"], "NO")
        self.assertEqual(ask("With shade on, will growth happen?")["answer"], "UNKNOWN")
        self.assertEqual(ask("Will growth not happen?")["status"], "unknown_phrase")
        self.assertEqual(
            ask("With water off and with water on, will growth happen?")["status"],
            "conflicting_roles",
        )

    def test_effect(self):
        q = {
            "task": "effect",
            "cause": "growth",
            "outcome": "bloom",
            "inputs": {"light": 1, "water": 1, "shade": 0},
        }
        self.assertEqual(self.garden.query(q)["possible_deltas"], [1])
        q["inputs"]["shade"] = 1
        self.assertEqual(self.garden.query(q)["possible_deltas"], [0])

    def test_unresolved_source(self):
        self.cache.commit(lesson("cache"))
        with self.assertRaises(ValueError):
            Lab(self.db, "bad").commit(
                {**lesson("cache"), "imports": {"hit": ["cache", 1, "hit"]}}
            )
