"""Track 10 (T091, T095-T098): Curiosity scanner, critic split, budget guard, audit log & rollback."""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from v151.memory import WorldMemory


def scan_memory_gaps(mem: WorldMemory, limit: int = 10) -> list[dict[str, Any]]:
    """T091: Identify failed/unverified episodes so an idle daemon can research & repair them."""
    with mem._tx() as conn:
        rows = conn.execute(
            "SELECT id, query, route, error, created_at FROM episodes WHERE verified = 0 ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def critic_verify(proposer_answer: str, expected_constraints: list[str]) -> dict[str, Any]:
    """T095: Independent critic verifying proposed answers satisfy required invariants."""
    low = proposer_answer.lower()
    missing = [c for c in expected_constraints if c.lower() not in low]
    return {"accepted": len(missing) == 0 and bool(proposer_answer.strip()), "missing_constraints": missing}


@dataclass
class BudgetGuard:
    """T096: Hard resource/iteration/time cap for autonomous loops."""
    max_steps: int = 10
    max_seconds: float = 30.0
    steps_used: int = 0
    started_at: float = 0.0

    def start(self) -> None:
        self.started_at = time.monotonic()
        self.steps_used = 0

    def allow_next(self) -> bool:
        if self.started_at == 0.0:
            self.start()
        if self.steps_used >= self.max_steps:
            return False
        if (time.monotonic() - self.started_at) > self.max_seconds:
            return False
        self.steps_used += 1
        return True


class AuditLog:
    """T097: Append-only JSONL audit log of every autonomous decision & action."""

    def __init__(self, path: Path | str = "v149_data/audit_log.jsonl") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, action: str, detail: dict[str, Any]) -> None:
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "action": action,
            "detail": detail,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]


def snapshot_and_rollback(target_file: Path | str, backup_dir: Path | str) -> dict[str, str]:
    """T098: Create a reversible file snapshot before any autonomous edit."""
    src = Path(target_file)
    bdir = Path(backup_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    snap = bdir / f"{src.name}.bak"
    if src.is_file():
        shutil.copy2(src, snap)
    return {"source": str(src), "snapshot": str(snap)}
