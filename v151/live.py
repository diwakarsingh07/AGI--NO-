"""Pillar 1-4 Unified Interactive Agent (`jarvis.py live`)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Optional

from v148.solver import solve_math_prompt
from v149.research import conduct_research
from v149.consolidate import consolidate, consolidate_lora
from .memory import WorldMemory, DEFAULT_DB_PATH
from .codeact import solve_codeact
from .agency import system_health, list_files, read_text_file


_CODEACT_INTENT = re.compile(
    r"(?i)(^code\s+|\b(compute|calculate|factorial|fibonacci|prime|sort|sum|average|median|"
    r"convert|count|generate|simulate|python|script|algorithm|probability|matrix|gcd|lcm)\b)"
)
_CHAT_SYSTEM = (
    "You are JARVIS, a concise, honest, helpful AI assistant. "
    "Use any recalled memory facts/episodes provided, and never invent fake facts or numbers."
)


class LiveAgent:
    """Low-spec laptop + 1B Colab unified interactive JARVIS loop."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        generate_fn: Optional[Callable[[str, str], str]] = None,
        offline: bool = False,
    ) -> None:
        self.memory = WorldMemory(db_path=db_path)
        self.generate_fn = generate_fn
        self.offline = offline

    def handle(self, user_input: str) -> dict[str, Any]:
        text = user_input.strip()
        if not text:
            return {"route": "noop", "text": ""}

        low = text.lower()

        # Direct Pillar 3 OS sensors & file tools
        if low in {"health", "status", "sys", "system"} or "ram" in low and "check" in low:
            info = system_health(".")
            return {"route": "agency:health", "data": info, "text": json.dumps(info, indent=2)}

        if low.startswith("files"):
            target = text[5:].strip() or "."
            items = list_files(target)
            return {"route": "agency:files", "data": items, "text": json.dumps(items, indent=2)}

        if low.startswith("read "):
            res = read_text_file(text[5:].strip())
            return {"route": "agency:read", "data": res, "text": res.get("preview") or res.get("error", "")}

        # Direct Pillar 1 memory commands
        if low.startswith("remember "):
            body = text[9:].strip()
            parts = [p.strip() for p in body.split("|")]
            if len(parts) == 3:
                fid = self.memory.add_fact(parts[0], parts[1], parts[2], source="user")
                return {"route": "memory:fact", "text": f"Stored fact #{fid}: {parts[0]} --[{parts[1]}]--> {parts[2]}"}
            eid = self.memory.remember_episode(body, "noted", "memory:note", verified=True)
            return {"route": "memory:note", "text": f"Saved note #{eid}."}

        if low.startswith("recall "):
            q = text[7:].strip()
            recalled = self.memory.recall(q)
            return {"route": "memory:recall", "data": recalled, "text": json.dumps(recalled, indent=2)}

        # Direct Pillar 3/Research command
        if low.startswith("research "):
            topic = text[9:].strip()
            brief = conduct_research(topic, offline=self.offline, max_sources=3)
            for f in brief.findings:
                self.memory.add_fact(topic, "has_finding", f["summary"][:240], source=f["source"])
            self.memory.remember_episode(topic, json.dumps(brief.findings), "research", verified=bool(brief.findings))
            return {"route": "research", "data": brief.to_dict(), "text": json.dumps(brief.findings, indent=2)}

        # Direct Pillar 4 sleep consolidation
        if low == "consolidate":
            traces_file = Path("v149_data/live_traces.jsonl")
            n = self.memory.export_verified_traces(traces_file)
            res = consolidate(traces_path=traces_file, min_examples=5)
            return {"route": "consolidate", "exported_traces": n, "data": res, "text": json.dumps(res, indent=2)}

        # Recall prior context automatically before answering
        recalled = self.memory.recall(text, top_k=3)

        # Fast exact math path (SymPy / AST)
        math_res = solve_math_prompt(text)
        if math_res.ok:
            ans = math_res.format_worked()
            self.memory.remember_episode(text, ans, "symbolic_math", verified=True)
            return {"route": "symbolic_math", "answer": math_res.answer, "text": ans, "recalled": recalled}

        # Pillar 2 Universal Code-Act loop ONLY for computational/coding tasks
        if self.generate_fn is not None and _CODEACT_INTENT.search(text):
            problem = text[5:].strip() if low.startswith("code ") else text
            ca = solve_codeact(problem, self.generate_fn, max_attempts=3)
            if ca.ok:
                self.memory.remember_episode(text, ca.answer, "codeact", code=ca.code, verified=True)
                return {
                    "route": "codeact",
                    "answer": ca.answer,
                    "attempts": ca.attempts,
                    "elapsed_ms": ca.elapsed_ms,
                    "text": ca.answer,
                    "recalled": recalled,
                }
            self.memory.remember_episode(text, "", "codeact_failed", code=ca.code, verified=False, error=ca.error)

        # Conversational / general reasoning path with WorldMemory context
        if self.generate_fn is not None:
            ctx_lines = []
            for f in recalled.get("facts", []):
                ctx_lines.append(f"Fact: {f['subject']} {f['relation']} {f['object']}")
            for ep in recalled.get("episodes", []):
                ctx_lines.append(f"Past: Q='{ep['query']}' -> A='{ep['answer']}'")
            ctx = ("\nRecalled memory:\n" + "\n".join(ctx_lines) + "\n\n") if ctx_lines else ""
            reply = self.generate_fn(_CHAT_SYSTEM, f"{ctx}User: {text}")
            self.memory.remember_episode(text, reply, "chat", verified=False)
            return {
                "route": "chat",
                "text": reply,
                "recalled": recalled,
            }

        # Offline graceful fallback: return recalled memory + prompt guidance
        if recalled["episodes"] or recalled["facts"]:
            return {
                "route": "memory:hit",
                "recalled": recalled,
                "text": json.dumps(recalled, indent=2),
            }

        return {
            "route": "offline_idle",
            "text": (
                "No neural brain attached for open-ended reasoning. "
                "Try: math/equations, `health`, `files`, `read <file>`, `research <topic>`, `remember <s|r|o>`, `recall <q>`, or run with --live-brain."
            ),
        }


def run_interactive(
    db_path: Path | str = DEFAULT_DB_PATH,
    live_brain: bool = False,
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    offline: bool = False,
) -> int:
    gen_fn = None
    if live_brain:
        from v149.brain import HFLocalBrain

        brain = HFLocalBrain(model_id=model_id)
        brain.load()
        gen_fn = lambda s, u: brain.generate(s, u)

    agent = LiveAgent(db_path=db_path, generate_fn=gen_fn, offline=offline)
    print(f"JARVIS V151 Live Ready | Memory: {agent.memory.stats()} | Type 'quit' to exit.")
    while True:
        try:
            line = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nShutting down.")
            break
        if line.lower() in {"quit", "exit", "q"}:
            break
        out = agent.handle(line)
        print(f"[{out['route']}]\n{out['text']}")
    return 0
