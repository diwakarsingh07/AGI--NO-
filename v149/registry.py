"""Persistent JSON registry of verified domain specialists."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional


DEFAULT_REGISTRY_PATH = Path("v149_data/specialists.json")


@dataclass
class SpecialistEntry:
    name: str
    domain: str
    patterns: list[str]
    file_path: str
    tests_passed: int
    tests_total: int
    wilson_95: list[float]
    avg_ms: float
    created_at: str
    hits: int = 0
    description: str = ""

    def matches(self, query: str) -> bool:
        for pat in self.patterns:
            try:
                if re.search(pat, query, flags=re.IGNORECASE):
                    return True
            except re.error:
                if pat.lower() in query.lower():
                    return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SpecialistRegistry:
    """Thread-safe-ish file-backed index of verified specialist modules."""

    def __init__(self, path: Path | str = DEFAULT_REGISTRY_PATH) -> None:
        self.path = Path(path)
        self.entries: dict[str, SpecialistEntry] = {}
        self.load()

    def load(self) -> None:
        if not self.path.is_file():
            self.entries = {}
            return
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.entries = {
            name: SpecialistEntry(**data)
            for name, data in raw.get("specialists", {}).items()
        }

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "149.0.0",
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "specialists": {k: v.to_dict() for k, v in sorted(self.entries.items())},
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def register(self, entry: SpecialistEntry) -> None:
        self.entries[entry.name] = entry
        self.save()

    def find_match(self, query: str) -> Optional[SpecialistEntry]:
        for entry in self.entries.values():
            if entry.matches(query):
                return entry
        return None

    def record_hit(self, name: str, elapsed_ms: float) -> None:
        if name not in self.entries:
            return
        entry = self.entries[name]
        total = entry.avg_ms * entry.hits + elapsed_ms
        entry.hits += 1
        entry.avg_ms = round(total / entry.hits, 3)
        self.save()

    def list_all(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in sorted(self.entries.values(), key=lambda x: x.name)]
