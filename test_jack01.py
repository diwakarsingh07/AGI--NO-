"""Unit tests for JARVIS Jack-01 across Tracks 3-10."""
import tempfile
import unittest
from pathlib import Path

from v151.memory import WorldMemory
from v149.registry import SpecialistRegistry
from jack01.memory_graph import resolve_fact, infer_chain, extract_user_facts, compact_episodes
from jack01.reasoning import analyze_file_sandbox, decompose_problem, promote_codeact_skill
from jack01.web_research import check_citation_fidelity, cross_verify_findings
from jack01.os_tools import run_command_gated, TaskReminderStore
from jack01.brains import check_ram_headroom, select_best_brain
from jack01.consolidation import build_replay_mixed_dataset, post_lora_regression_gate, load_hf_with_optional_lora
from jack01.voice_vision import speak_text
from jack01.autonomy import scan_memory_gaps, critic_verify, BudgetGuard, AuditLog, snapshot_and_rollback
from jack01.word_math import word_problem_suite_50, solve_word_problem
from jack01.codeact_bench import CODEACT_BENCHMARK_20, eval_codeact_20
from jack01.consolidation import extract_failure_repair_pairs
import jarvis


class MemoryGraphTests(unittest.TestCase):
    def test_multi_hop_contradiction_extract_and_compact(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem = WorldMemory(Path(tmp) / "g.db")
            mem.add_fact("Earth", "orbits", "Sun")
            mem.add_fact("Sun", "is_in", "Milky Way")
            chains = infer_chain(mem, "Earth", max_hops=3)
            self.assertEqual(len(chains), 1)
            self.assertEqual(chains[0]["end"], "Milky Way")

            res = resolve_fact(mem, "user", "location", "Delhi")
            self.assertEqual(res["superseded_count"], 0)
            res2 = resolve_fact(mem, "user", "location", "Mumbai")
            self.assertEqual(res2["superseded_count"], 1)

            extracted = extract_user_facts(mem, "My name is Diwakar and I prefer Python")
            self.assertGreaterEqual(len(extracted), 2)

            for i in range(5):
                mem.remember_episode(f"q{i}", "a", "chat", verified=False)
            deleted = compact_episodes(mem, keep_last=2)
            self.assertEqual(deleted, 3)


class ReasoningAndWebTests(unittest.TestCase):
    def test_sandbox_decompose_and_promote(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_p = root / "data.csv"
            csv_p.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
            info = analyze_file_sandbox(csv_p)
            self.assertTrue(info["ok"])
            self.assertEqual(info["rows"], 2)

            steps = decompose_problem("Read data.csv, then compute average then print result")
            self.assertEqual(len(steps), 3)

            reg = SpecialistRegistry(root / "specs.json")
            promo = promote_codeact_skill(
                name="triple_n",
                domain="math",
                patterns=[r"triple\s+\d+"],
                code_body="import re\ndef solve(q):\n    m=re.search(r'(\\d+)', q)\n    return str(int(m.group(1))*3) if m else None",
                tests=[{"input": "triple 4", "expected": "12"}],
                registry=reg,
            )
            self.assertTrue(promo["registered"])

    def test_citation_fidelity_and_cross_verify(self):
        findings = [
            {"title": "A", "summary": "Quantum stabilizer codes protect fragile qubits against decoherence noise."},
            {"title": "B", "summary": "Stabilizer error correction protects quantum qubits from noise."},
        ]
        cross = cross_verify_findings(findings)
        self.assertTrue(cross["multi_source_agreement"])
        fid = check_citation_fidelity("Quantum stabilizer codes protect qubits from noise.", findings)
        self.assertGreaterEqual(fid["grounded_ratio"], 0.8)


class OsBrainConsolidationAutonomyTests(unittest.TestCase):
    def test_os_tools_and_reminders(self):
        self.assertFalse(run_command_gated("rm -rf /", confirm_fn=lambda _: True)["ok"])
        self.assertFalse(run_command_gated("echo hi", confirm_fn=lambda _: False)["ok"])
        with tempfile.TemporaryDirectory() as tmp:
            store = TaskReminderStore(Path(tmp) / "rem.db")
            rid = store.add("Test Jack-01", "today")
            self.assertEqual(len(store.list_open()), 1)
            self.assertTrue(store.complete(rid))
            self.assertEqual(len(store.list_open()), 0)

    def test_brain_ram_guard_and_lora_helpers(self):
        self.assertIn("ok", check_ram_headroom())
        name, _ = select_best_brain(prefer_offline=True)
        self.assertIn(name, {"ollama_local", "hybrid_api", "deterministic_offline"})

        mixed = build_replay_mixed_dataset([{"q": "1", "a": "1"}], [{"q": "r", "a": "r"}], replay_ratio=0.5)
        self.assertEqual(len(mixed), 2)
        self.assertFalse(post_lora_regression_gate({"math": 1.0}, {"math": 0.9})["promoted"])
        self.assertTrue(post_lora_regression_gate({"math": 1.0}, {"math": 1.0})["promoted"])
        self.assertFalse(load_hf_with_optional_lora("Qwen/Qwen2.5-1.5B-Instruct", "missing_dir")["loaded_adapter"])

    def test_voice_autonomy_and_cli(self):
        self.assertFalse(speak_text("Hello", dry_run=True)["spoke"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem = WorldMemory(root / "m.db")
            mem.remember_episode("failed", "", "codeact_failed", verified=False, error="err")
            self.assertEqual(len(scan_memory_gaps(mem)), 1)
            self.assertTrue(critic_verify("Answer is 42", ["42"])["accepted"])
            bg = BudgetGuard(max_steps=2, max_seconds=10.0)
            self.assertTrue(bg.allow_next())
            self.assertTrue(bg.allow_next())
            self.assertFalse(bg.allow_next())

            alog = AuditLog(root / "audit.jsonl")
            alog.record("test", {"ok": True})
            self.assertEqual(len(alog.read_all()), 1)

            f = root / "x.txt"
            f.write_text("hi", encoding="utf-8")
            snap = snapshot_and_rollback(f, root / "bak")
            self.assertTrue(Path(snap["snapshot"]).is_file())

        self.assertEqual(jarvis.main(["jack01"]), 0)


class WordMathAndCodeActBenchTests(unittest.TestCase):
    def test_word_problem_suite_and_translator(self):
        suite = word_problem_suite_50()
        self.assertEqual(len(suite), 50)
        res = solve_word_problem(
            "Ravi buys 3 notebooks at 12 each.",
            generate_fn=lambda _s, _u: "```python\nprint(3 * 12)\n```",
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["answer"], "36")

    def test_codeact_20_suite_structure(self):
        self.assertEqual(len(CODEACT_BENCHMARK_20), 20)
        rep = eval_codeact_20(lambda _s, _u: "```python\nprint(50)\n```")
        self.assertEqual(rep["n"], 20)
        self.assertGreaterEqual(rep["passed"], 1)

    def test_failure_repair_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem = WorldMemory(Path(tmp) / "rep.db")
            mem.remember_episode("hard q", "", "codeact_failed", verified=False, error="err")
            mem.remember_episode("hard q", "42", "codeact", verified=True)
            pairs = extract_failure_repair_pairs(mem)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0]["answer"], "42")


if __name__ == "__main__":
    unittest.main()
