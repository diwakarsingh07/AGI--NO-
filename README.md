# JARVIS graph learning prototype

Python 3 and SQLite 3.25+ on Linux. Run offline from this directory.

```sh
python3 agi_engine.py observe idle open_editor editing
python3 agi_engine.py observe editing save saved
python3 agi_engine.py plan idle saved
python3 -m unittest -v
```

The two observations teach individual transitions. Planning composes them into a route to a goal. Each step includes its predicted outcome. A caller can record a different observed outcome and plan again from the actual state. No OS commands are executed.

SQLite interns labels as integer IDs and stores a count per distinct transition. Repeated observations update the same row. The database persists across runs. The SQLite page cache target is 512 KiB. This is not a total process RAM limit. Search expands at most 1024 states by default and its frontier also consumes memory.

The planner minimizes path length plus the negative log of the estimated path probability. Probabilities are empirical frequencies without smoothing. The planner only knows observed transitions. It does not infer missing causal laws or understand natural language. This is an experimental component for Staxr OS. Trained neural weights, Arduino firmware and OS integration are separate work.
