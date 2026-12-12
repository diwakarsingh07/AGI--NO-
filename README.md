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

## Local memory

Run in a new directory or choose a fresh database for this example.

```sh
python3 agi_engine.py --db demo.db observe idle open editing --expected ready --source simulator
python3 agi_engine.py --db demo.db recall open
python3 agi_engine.py --db demo.db reflect open
python3 agi_engine.py --db demo.db replay 1
```

Replay returns unknown state until a route to ready is learned. It replans from a saved transition and never repeats an OS action or increments training counts. Use the transition ID printed by recall for an existing database.

GraphModel and AxiomGraph share a journal when opened on the same file. Earlier counts remain usable. History starts when the journal is installed. Observations and proof verdicts are trusted inputs from the caller. Use remember(task, actual, source="hypothesis") for unverified notes. Recall ranks matching tokens by overlap, importance and recency. Reflect groups verified records by context, expectation and actual outcome on demand. Each result includes a support count.

GraphModel.learn_routine(name, start, goal) saves a plan. review_routine(name) compares it against the latest transition counts. Call learn_routine again to adopt the new plan. focus(goal, facts, constraints) stores volatile task context, keeping the first 64 items per category. The working deque holds the latest 16 local event IDs. Pass relevant facts explicitly to proof search.

Calling forget(keep=1000) deletes older journal rows with importance below 7. Prediction errors default to 8. Other events default to 3. Retention leaves aggregate transitions, saved procedures and proof evidence intact. The journal grows until retention runs. SQLite stores local data in plaintext.
