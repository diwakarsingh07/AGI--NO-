"""Unit tests for JARVIS V149: registry, factory, research, consolidation, and dispatcher."""
import tempfile
import unittest
from pathlib import Path

from v149.registry import SpecialistRegistry
from v149.factory import audit_code, build_and_register
from v149.research import plan_subqueries, conduct_research, list_notes
from v149.consolidate import log_verified_trace, build_consolidation_dataset, consolidate
from v149.dispatcher import dispatch
from v149.brain import extract_json_payload, extract_specialist_spec, extract_python_code, evolve_specialist, research_and_synthesize
import jarvis


UNIT_CONV_CODE = '''
import re

def solve(query: str):
    m = re.search(r"(\\d+(?:\\.\\d+)?)\\s*km\\s+to\\s+m", query, flags=re.I)
    if not m:
        return None
    val = float(m.group(1)) * 1000.0
    return str(int(val)) if val.is_integer() else str(val)
'''


class FactoryTests(unittest.TestCase):
    def test_audit_blocks_unsafe_code(self):
        self.assertFalse(audit_code("import os\ndef solve(q): return os.getcwd()").safe)
        self.assertFalse(audit_code("def solve(q): return eval(q)").safe)
        self.assertFalse(audit_code("def helper(q): return q").safe)
        self.assertTrue(audit_code(UNIT_CONV_CODE).safe)

    def test_build_and_register_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = SpecialistRegistry(root / "specialists.json")
            bad = build_and_register(
                name="bad_conv",
                domain="units",
                patterns=[r"km\s+to\s+m"],
                source=UNIT_CONV_CODE,
                tests=[{"input": "2 km to m", "expected": "9999"}],
                registry=reg,
                specialists_dir=root / "specs",
            )
            self.assertFalse(bad["registered"])

            good = build_and_register(
                name="km_to_m",
                domain="units",
                patterns=[r"km\s+to\s+m"],
                source=UNIT_CONV_CODE,
                tests=[
                    {"input": "2 km to m", "expected": "2000"},
                    {"input": "0.5 km to m", "expected": "500"},
                ],
                registry=reg,
                specialists_dir=root / "specs",
            )
            self.assertTrue(good["registered"])
            self.assertEqual(good["entry"]["tests_passed"], 2)

            # Fast reflex dispatch hits the newly registered specialist
            res = dispatch(
                "convert 3 km to m",
                weights_path="missing.pt",
                log_traces=True,
                registry_path=root / "specialists.json",
                traces_path=root / "traces.jsonl",
            )
            self.assertEqual(res["route"], "specialist:km_to_m")
            self.assertEqual(res["answer"], "3000")
            self.assertTrue(res["verified"])


class ResearchTests(unittest.TestCase):
    def test_subquery_planning(self):
        qs = plan_subqueries("How does quantum entanglement work?")
        self.assertGreaterEqual(len(qs), 2)
        self.assertTrue(any("quantum" in q.lower() for q in qs))

    def test_offline_research_and_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "physics_note.md").write_text(
                "# Thermodynamics\n\nEntropy measures disorder in an isolated thermodynamic system.",
                encoding="utf-8",
            )
            notes_file = root / "research_notes.json"
            brief = conduct_research(
                "entropy thermodynamic system",
                offline=True,
                local_root=root,
                notes_path=notes_file,
                save=True,
            )
            self.assertEqual(len(brief.findings), 1)
            self.assertEqual(brief.findings[0]["grounding"], "local")
            saved = list_notes("entropy", notes_path=notes_file)
            self.assertEqual(len(saved), 1)

            # Auto-research fallback when no weights present
            res = dispatch(
                "entropy thermodynamic system",
                weights_path="missing.pt",
                auto_research=True,
                offline=True,
                registry_path=root / "specialists.json",
                notes_path=notes_file,
                local_root=root,
            )
            self.assertEqual(res["route"], "research")
            self.assertTrue(res["verified"])


class ConsolidationTests(unittest.TestCase):
    def test_trace_logging_and_consolidation_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traces = root / "traces.jsonl"
            notes = root / "notes.json"
            log_verified_trace("Calculate 2+2", "#### 4", "symbolic_math", traces_path=traces)
            log_verified_trace("Calculate 2+2", "#### 4", "symbolic_math", traces_path=traces)  # dup
            ds = build_consolidation_dataset(traces_path=traces, notes_path=notes)
            self.assertEqual(len(ds), 1)

            out = consolidate(
                traces_path=traces,
                notes_path=notes,
                weights_path="missing.pt",
                out_dir=root / "out",
                min_examples=5,
            )
            self.assertEqual(out["status"], "queued")
            self.assertFalse(out["weights_updated"])


class BrainTests(unittest.TestCase):
    def test_extract_json_fenced(self):
        raw = 'Here you go:\n```json\n{"name": "demo", "ok": true}\n```'
        data = extract_json_payload(raw)
        self.assertEqual(data["name"], "demo")
        self.assertIsNone(extract_json_payload("no json here"))

    def test_extract_tagged_specialist(self):
        raw = (
            "NAME: celsius_to_fahrenheit\n"
            "DOMAIN: temperature\n"
            "DESCRIPTION: Convert C to F.\n"
            "PATTERNS:\n"
            "- C\\s+to\\s+F\n"
            "TESTS:\n"
            "- 0 C to F => 32\n"
            "- 100 C to F => 212\n"
            "```python\n"
            "import re\n\n"
            "def solve(query: str):\n"
            "    m = re.search(r'(-?\\d+)\\s*C\\s+to\\s+F', query, re.I)\n"
            "    return str(int(round(int(m.group(1))*9/5+32))) if m else None\n"
            "```\n"
        )
        spec = extract_specialist_spec(raw)
        self.assertIsNotNone(spec)
        self.assertEqual(spec["name"], "celsius_to_fahrenheit")
        self.assertEqual(len(spec["tests"]), 2)
        self.assertEqual(spec["tests"][0], {"input": "0 C to F", "expected": "32"})

    def test_extract_python_code_auto_imports(self):
        raw = "```python\ndef solve(query: str):\n    m = re.search(r'(\\d+)', query)\n    return str(int(math.sqrt(int(m.group(1))))) if m else None\n```"
        src = extract_python_code(raw)
        self.assertIsNotNone(src)
        self.assertIn("import re", src)
        self.assertIn("import math", src)

    def test_code_only_evolve_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = SpecialistRegistry(root / "specialists.json")
            res = evolve_specialist(
                task="Double a number",
                generate_fn=lambda _s, _u: "```python\ndef solve(query: str):\n    m = re.search(r'(\\d+)', query)\n    return str(int(m.group(1))*2) if m else None\n```",
                registry=reg,
                specialists_dir=root / "specs",
                name="double_num",
                domain="math",
                patterns=[r"double\s+\d+"],
                tests=[{"input": "double 4", "expected": "8"}],
            )
            self.assertTrue(res["registered"])

    def test_evolve_specialist_retries_and_registers(self):
        calls = []
        bad_reply = "not json"
        good_reply = (
            '```json\n'
            '{"name": "km_to_m_auto", "domain": "units", "patterns": ["km\\\\s+to\\\\s+m"], '
            '"description": "Convert km to m", '
            '"source": "import re\\ndef solve(query: str):\\n'
            '    m = re.search(r\\\"(\\\\d+)\\\\s*km\\\\s+to\\\\s+m\\\", query, re.I)\\n'
            '    return str(int(m.group(1))*1000) if m else None\\n", '
            '"tests": [{"input": "2 km to m", "expected": "2000"}, {"input": "5 km to m", "expected": "5000"}]}\n'
            '```'
        )

        def fake_gen(_sys: str, _usr: str) -> str:
            calls.append(1)
            return bad_reply if len(calls) == 1 else good_reply

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = SpecialistRegistry(root / "specialists.json")
            res = evolve_specialist("convert km to m", fake_gen, registry=reg, max_attempts=2)
            self.assertTrue(res["registered"])
            self.assertEqual(res["attempt"], 2)

    def test_research_and_synthesize(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "note.md").write_text("Gravity attracts masses together in spacetime.", encoding="utf-8")
            out = research_and_synthesize(
                "gravity spacetime",
                generate_fn=lambda _s, _u: "- Gravity attracts masses (local note).",
                offline=True,
                notes_path=str(root / "notes.json"),
            )
            self.assertIn("synthesis", out)


class CliV149Tests(unittest.TestCase):
    def test_cli_info_and_specialists(self):
        self.assertEqual(jarvis.main(["info"]), 0)
        self.assertEqual(jarvis.main(["specialists"]), 0)


if __name__ == "__main__":
    unittest.main()
