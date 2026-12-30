"""Track 6 (T056, T059): Gated command runner & persistent SQLite task/reminder store."""
from __future__ import annotations

import sqlite3
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional


_BLOCKED_CMD_FRAGMENTS = ("rm -rf", "format ", "del /s", "rmdir /s", "shutdown", "reg delete")


def run_command_gated(
    cmd: str,
    confirm_fn: Optional[Callable[[str], bool]] = None,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """T056: Execute a local shell command only after safety check + explicit confirmation."""
    low = cmd.lower()
    if any(bad in low for bad in _BLOCKED_CMD_FRAGMENTS):
        return {"ok": False, "reason": "Blocked dangerous command pattern."}
    if confirm_fn is None or not confirm_fn(f"Run command: {cmd}?"):
        return {"ok": False, "reason": "Confirmation required or cancelled."}
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout_s, check=False)
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip()[:2000],
        "stderr": proc.stderr.strip()[:1000],
    }


class TaskReminderStore:
    """T059: Lightweight SQLite task & reminder manager."""

    def __init__(self, db_path: Path | str = "v149_data/world_memory.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    due TEXT DEFAULT '',
                    done INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def add(self, title: str, due: str = "") -> int:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._tx() as conn:
            cur = conn.execute("INSERT INTO reminders (title, due, created_at) VALUES (?, ?, ?)", (title.strip(), due.strip(), ts))
            return int(cur.lastrowid)

    def list_open(self) -> list[dict[str, Any]]:
        with self._tx() as conn:
            rows = conn.execute("SELECT id, title, due, created_at FROM reminders WHERE done = 0 ORDER BY id ASC").fetchall()
        return [dict(r) for r in rows]

    def complete(self, reminder_id: int) -> bool:
        with self._tx() as conn:
            cur = conn.execute("UPDATE reminders SET done = 1 WHERE id = ?", (reminder_id,))
            return cur.rowcount > 0
