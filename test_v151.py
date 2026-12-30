"""Unit tests for JARVIS V151: 4-Pillar WorldMemory, Code-Act self-repair, OS Agency & LiveAgent."""
import tempfile
import unittest
from pathlib import Path

from v151.memory import WorldMemory
from v151.codeact import audit_script, solve_codeact
from v151.agency import system_health, list_files, read_text_file, open_url_safe
from v151.live import LiveAgent
import jarvis


class WorldMemoryTests(unittest.TestCase):
    def test_episodes_facts_recall_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem = WorldMemory(root / "world.db")
            mem.add_fact("JARVIS", "runs_on", "low-spec laptop and Colab", source="user")
            mem.remember_episode("Solve 2*x = 10", "#### 5", "symbolic_math", verified=True)
            mem.remember_episode("Broken query", "", "codeact_failed", verified=False, error="NameError")

            recalled = mem.recall("laptop Colab")
            self.assertEqual(len(recalled["facts"]), 1)
            self.assertEqual(recalled["facts"][0]["subject"], "JARVIS")

            stats = mem.stats()
            self.assertEqual(stats["episodes"], 2)
            self.assertEqual(stats["verified_episodes"], 1)
            self.assertEqual(stats["facts"], 1)

            exported = mem.export_verified_traces(root / "traces.jsonl")
            self.assertEqual(exported, 1)


class CodeActTests(unittest.TestCase):
    def test_ast_blocks_unsafe_scripts(self):
        ok, _ = audit_script("import os\nprint(os.getcwd())")
        self.assertFalse(ok)
        ok2, _ = audit_script("print(eval('1+1'))")
        self.assertFalse(ok2)

    def test_self_repair_on_runtime_error(self):
        calls = []

        def fake_brain(_sys: str, usr: str) -> str:
            calls.append(usr)
            if len(calls) == 1:
                return "```python\nprint(undefined_var + 1)\n```"
            return "```python\nimport math\nprint(math.factorial(6))\n```"

        res = solve_codeact("Compute 6!", fake_brain, max_attempts=3)
        self.assertTrue(res.ok)
        self.assertEqual(res.attempts, 2)
        self.assertEqual(res.answer, "720")
        self.assertIn("NameError", calls[1])


class AgencyAndLiveTests(unittest.TestCase):
    def test_health_files_and_url_gate(self):
        h = system_health(".")
        self.assertIn("cpu_cores", h)
        self.assertGreater(h["disk_free_gb"], 0)
        self.assertTrue(len(list_files(".")) > 0)
        rd = read_text_file("README.md", max_chars=200)
        self.assertTrue(rd["ok"])
        self.assertFalse(open_url_safe("file:///C:/Windows")["opened"])
        self.assertFalse(open_url_safe("https://example.com", confirm_fn=lambda _m: False)["opened"])

    def test_live_agent_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.db"

            def fake_brain(sys_p: str, usr_p: str) -> str:
                if "Code-Act" in sys_p:
                    return "```python\nprint(sum(range(1, 11)))\n```"
                return "Hello! I am JARVIS."

            agent = LiveAgent(db_path=db, generate_fn=fake_brain, offline=True)
            self.assertEqual(agent.handle("hello")["route"], "chat")
            self.assertEqual(agent.handle("i am your creator")["route"], "chat")
            self.assertEqual(agent.handle("health")["route"], "agency:health")
            self.assertEqual(agent.handle("remember Earth | orbits | Sun")["route"], "memory:fact")
            self.assertEqual(agent.handle("Solve 3*x + 2 = 14 for x")["answer"], "4")
            ca = agent.handle("Sum integers from 1 to 10")
            self.assertEqual(ca["route"], "codeact")
            self.assertEqual(ca["answer"], "55")
            self.assertGreaterEqual(agent.memory.stats()["verified_episodes"], 2)

    def test_cli_health(self):
        self.assertEqual(jarvis.main(["health"]), 0)


if __name__ == "__main__":
    unittest.main()
