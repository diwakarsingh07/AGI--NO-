"""Unit tests for JARVIS V150: Phase 3 autonomous loop, Phase 4 LoRA gate, Phase 5 JSON report."""
import json
import tempfile
import unittest
from pathlib import Path

from v149.consolidate import consolidate_lora
from v149.dispatcher import dispatch
from v150.benchmark import run_full_report
import jarvis


class AutonomousLoopTests(unittest.TestCase):
    def test_auto_evolve_cold_then_warm_reflex(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_path = root / "specialists.json"
            specs_dir = root / "specs"
            traces_path = root / "traces.jsonl"

            def fake_brain(_s: str, _u: str) -> str:
                return (
                    "NAME: feet_to_inches\n"
                    "DOMAIN: length\n"
                    "DESCRIPTION: Convert feet to inches.\n"
                    "PATTERNS:\n- feet\\s+to\\s+inches\n"
                    "TESTS:\n- 2 feet to inches => 24\n- 5 feet to inches => 60\n"
                    "```python\nimport re\n\ndef solve(query: str):\n"
                    "    m = re.search(r'(\\d+)\\s*feet\\s+to\\s+inches', query, re.I)\n"
                    "    return str(int(m.group(1))*12) if m else None\n```\n"
                )

            cold = dispatch(
                "convert 3 feet to inches",
                weights_path="missing.pt",
                auto_evolve=True,
                generate_fn=fake_brain,
                registry_path=reg_path,
                specialists_dir=specs_dir,
                traces_path=traces_path,
            )
            self.assertEqual(cold["route"], "evolved:feet_to_inches")
            self.assertEqual(cold["answer"], "36")
            self.assertTrue(cold["verified"])

            warm = dispatch(
                "convert 4 feet to inches",
                weights_path="missing.pt",
                auto_evolve=False,
                registry_path=reg_path,
                specialists_dir=specs_dir,
                traces_path=traces_path,
            )
            self.assertEqual(warm["route"], "specialist:feet_to_inches")
            self.assertEqual(warm["answer"], "48")
            self.assertTrue(warm["verified"])


class LoraAndReportTests(unittest.TestCase):
    def test_lora_graceful_when_queued(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res = consolidate_lora(
                traces_path=root / "missing.jsonl",
                notes_path=root / "missing.json",
                min_examples=5,
            )
            self.assertEqual(res["status"], "queued")
            self.assertFalse(res["adapter_saved"])

    def test_full_report_json_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            rep = run_full_report(
                out_path=out,
                live_brain=False,
                run_lora=False,
                offline_research=True,
                include_unit_tests=False,
            )
            self.assertTrue(out.is_file())
            loaded = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(loaded["version"], "Jack-01")
            self.assertEqual(loaded["phase_0_foundation"]["symbolic_math_50"]["correct"], 50)
            self.assertTrue(loaded["phase_2_research"]["target_met"])
            self.assertTrue(loaded["phase_3_autonomous_loop"]["reflex_speed_target_met"])
            self.assertIn("phase_4_consolidation", loaded)

    def test_cli_info(self):
        self.assertEqual(jarvis.main(["info"]), 0)


if __name__ == "__main__":
    unittest.main()
