"""Index selected local code without importing or executing it."""
import ast
from pathlib import Path


def document(path):
    path = Path(path)
    if path.stat().st_size > 1_000_000:
        raise ValueError("Use individual files of at most 1 MB")
    text = path.read_text(encoding="utf-8")
    if path.suffix != ".py":
        return {"notes":[text]}
    nodes = ast.parse(text).body
    facts, notes = [], []
    for obj in nodes:
        if not isinstance(obj, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        facts.append([obj.name, "defined_in", path.name])
        facts.append([obj.name, "starts_at", str(obj.lineno)])
        doc = ast.get_docstring(obj)
        if doc:
            notes.append(f"{obj.name} — {doc}")
    if not facts:
        raise ValueError("No top-level functions or classes")
    return dict(facts=facts, notes=notes,
                questions=[["Which file defines {a}?", ["defined_in"]],
                           ["Where is the implementation of {a}?", ["defined_in"]],
                           ["What file contains {a}?", ["defined_in"]],
                           ["What line does {a} start on?", ["starts_at"]],
                           ["Give the line number for {a}", ["starts_at"]]])
