import tempfile
import unittest
from itertools import product
from pathlib import Path

from agi_engine import GraphModel
from benchmarks.hidden_states import dataset, run
from benchmarks.invention import evaluate, split
from cognition.predictive_states import fit_machine, load_machine
from cognition.synthesis import SearchLimit
from learning.programs import Programs


class InventionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "memory.db"
        self.open()

    def open(self):
        self.graph = GraphModel(self.path)
        self.addCleanup(self.graph.db.close)
        self.lab = Programs(self.graph)

    def test_composition(self):
        cases = evaluate(0)
        for case in (cases["history"], cases["parity"], cases["compound"]):
            self.assertEqual(case["old_fits"], 0)
            self.assertEqual(case["correct"], case["test"])
        self.assertFalse(cases["compound"]["cold_fit"])
        self.assertGreater(cases["compound"]["reused"], 0)
        self.assertEqual(cases["history"]["depth"], 2)

    def test_factorized_multi_output(self):
        rows = []
        for bits in product("01", repeat=5):
            a, b, c, d, e = bits
            rows.append(["".join(bits), (b if a == "0" else c) + d + e + a + b])
        # Keep one independent axis in the checks without hiding it during training.
        checks = rows[::5]
        data = {
            "source": "mux",
            "fields": list("abcde"),
            "train": [row for row in rows if row not in checks],
            "check": checks,
        }
        report = self.lab.fit("projection", "choose", data, factor=True)
        self.assertEqual(report["max_projection"], 3)
        for state, expected in rows:
            self.assertEqual(
                self.lab.forecast("projection", "choose", state)["predicted"], expected
            )
        with self.assertRaises(SearchLimit):
            self.lab.fit("projection", "choose", data, factor=True, budget=1)

    def test_failed_replacement_does_not_clobber(self):
        data, test = split(7, "parity")
        first = self.lab.fit("rack", "cycle", data)
        self.assertEqual(self.lab.fit("rack", "cycle", data)["id"], first["id"])
        with self.assertRaises(SearchLimit):
            self.lab.fit("rack", "cycle", data, budget=2)
        data["check"][0][1] = "101010" if data["check"][0][1] != "101010" else "000000"
        with self.assertRaisesRegex(ValueError, "check failures"):
            self.lab.fit("rack", "cycle", data)
        data["check"][0] = data["train"][0]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.lab.fit("rack", "cycle", data)
        self.graph.db.close()
        self.open()
        self.assertEqual(self.lab.describe("rack", "cycle"), first)
        x, y = test[0]
        self.assertEqual(self.lab.forecast("rack", "cycle", x)["predicted"], y)

    def test_history_and_revision(self):
        data, test = split(2, "history")
        version = self.lab.fit("room", "toggle", data)["id"]
        x, y = test[0]
        with self.assertRaisesRegex(ValueError, "frames"):
            self.lab.forecast("room", "toggle", x.split("/")[-1])
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.lab.audit("room", "toggle", x, y, "meter", version + 1)
        for _ in range(2):
            self.assertTrue(
                self.lab.audit("room", "toggle", x, y, "meter", version)["matched"]
            )
        self.assertEqual(
            self.graph.db.execute("SELECT count(*) FROM program_check").fetchone()[0], 1
        )
        x, y = test[1]
        changed = y.translate(str.maketrans("01", "10"))
        self.assertFalse(
            self.lab.audit("room", "toggle", x, changed, "meter", version)["active"]
        )
        with self.assertRaisesRegex(ValueError, "No active"):
            self.lab.forecast("room", "toggle", x)
        with self.assertRaisesRegex(ValueError, "audit evidence"):
            self.lab.fit("room", "toggle", data)

    def test_route_uses_simultaneous_updates(self):
        examples = {
            "fields": ["x", "y", "z"],
            "source": "rotation",
            "train": [["100", "001"], ["010", "100"], ["001", "010"]],
            "check": [["011", "110"], ["101", "011"]],
        }
        self.lab.fit("robot", "rotate", examples)
        route = self.lab.route("robot", "100", "010")
        self.assertEqual([row["expected"] for row in route["steps"]], ["001", "010"])
        self.assertEqual(
            self.lab.route("robot", "100", "010", limit=1)["status"], "search limit"
        )
        self.assertFalse(self.lab.route("robot", "000", "010")["steps"])

    def test_inferred_memory_survives_restart(self):
        too_short = dataset()
        too_short["train"] = {
            seq: str(seq.count("b") % 4 == 0) for seq in too_short["train"]
        }
        with self.assertRaisesRegex(ValueError, "Need more observations"):
            fit_machine(self.graph, "too_short", too_short)
        for length in (2, 3, 4):
            data = {
                "source": "period test",
                "train": {
                    "".join(seq): None
                    for n in range(7)
                    for seq in product("ab", repeat=n)
                },
                "check": {"baaaaab": None, "bbbbbbbb": None, "abaababb": None},
            }
            for group in ("train", "check"):
                data[group] = {
                    key: str(int(key.count("b") % length == 0)) for key in data[group]
                }
            record = fit_machine(self.graph, "signal", data)
            self.assertEqual(len(record["machine"]["labels"]), length)
        self.graph.db.close()
        self.open()
        machine = load_machine(self.graph, "signal")
        self.assertEqual(machine.predict("bbb" + "a" * 1000 + "b")["label"], "1")
        self.assertEqual(machine.predict("bb" + "a" * 1000 + "b")["label"], "0")
        with self.assertRaisesRegex(ValueError, "Unseen"):
            machine.predict("c")
        self.assertEqual(run()["correct"], 200)

    def test_reject_corrupt_sequences(self):
        data = dataset()
        data["check"]["aaaaaa"] = "wrong"
        with self.assertRaisesRegex(ValueError, "check failed"):
            fit_machine(self.graph, "broken", data)
        del data["train"]["a"]
        with self.assertRaisesRegex(ValueError, "all strings"):
            fit_machine(self.graph, "broken", data)
