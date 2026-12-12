"""Ground three learned actions in filesystem observations inside fresh scratch directories."""
from pathlib import Path
from tempfile import TemporaryDirectory

from agi_engine import GraphModel
from learning.discovery import Discovery

FIELDS = ["draft", "review", "release"]


def sense(root):
    return "".join(str(int((root / name).is_file())) for name in FIELDS)


def act(root, action):
    if action == "create":
        (root / "draft").touch()
    else:
        source, destination = {"stage": ("draft", "review"),
                               "publish": ("review", "release")}[action]
        try:
            (root / destination).hardlink_to(root / source)
        except (FileNotFoundError, FileExistsError):
            # The filesystem rejected the operation. Observe the resulting state.
            pass
    return sense(root)


def trial(state, action=None):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for name, bit in zip(FIELDS, state, strict=True):
            if bit == "1":
                (root / name).touch()
        return sense(root) if action is None else act(root, action)


def run(graph):
    lab = Discovery(graph)
    domain = "local-files-v1"
    lab.register(domain, FIELDS)
    concepts = {}
    for action in ("stage", "publish", "create"):
        for _ in range(9):
            report = lab.inspect(domain, action)
            if report["status"] != "ambiguous":
                break
            state = report["probe"]
            lab.observe(domain, action, state, trial(state), trial(state, action),
                        "tempfile", version=report["version"])
        if report["status"] != "identified":
            raise ValueError(f"Could not identify {action}")
        concepts[action] = report["rule"]
    with TemporaryDirectory() as folder:
        root = Path(folder)
        plan = lab.plan(domain, sense(root), "111")
        observed = []
        for step in plan["steps"] or []:
            outcome = act(root, step["action"])
            observed.append(outcome)
            if outcome != step["expected"]:
                raise ValueError("Observed filesystem state disagrees with plan")
        return {"rules": concepts, "plan": plan, "observed": observed,
                "reached": sense(root) == "111"}


if __name__ == "__main__":
    import json
    graph = GraphModel(":memory:")
    try:
        print(json.dumps(run(graph), indent=2))
    finally:
        graph.db.close()
