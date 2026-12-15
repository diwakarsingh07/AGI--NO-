# JARVIS V30 | Combined V10–V30 research prototype

One release tests the three roadmap blocks together. Python 3.11+ with SQLite is sufficient. Runtime uses CPU, local state and no network. All planning in this module returns proposals. It does not run OS commands. The notebook can fetch pinned code during setup.

| Roadmap | Implemented | Still open |
|---|---|---|
| V10–V15 | Rule search, learned clauses, automatic experiment selection, revision history, regression gates and planning | General language, lifelong neural learning and a unified general agent |
| V16–V20 | Discover direct inputs, compress a function to essential variables and recognize it under renaming | Open-ended invention of new representations |
| V21–V25 | Simulate interventions in ordered binary systems and compare paired outcomes | Unknown causal order, noise, hidden variables, feedback and continuous time |
| V26–V30 | Transfer a mechanism between scopes with few target probes and challenge its predictions | Reliable cross-domain learning when the analogy fails |

## Run

Use a fresh database in the repository root. The first lesson starts at revision zero. The examples below use a fictional garden and a cache simulator.

```bash
python3 agi_engine.py --db v30.db world garden learn examples/v30/garden.json
python3 agi_engine.py --db v30.db world garden ask "With water on and with light on, with shade off, will bloom happen?"
python3 agi_engine.py --db v30.db world garden query '{"task":"effect","inputs":{"light":1,"water":1,"shade":0},"cause":"growth","outcome":"bloom"}'
python3 agi_engine.py --db v30.db world garden query '{"task":"plan","start":{"light":0,"water":0,"shade":1},"goal":{"bloom":1}}'
python3 agi_engine.py --db v30.db world cache learn examples/v30/cache.json
python3 agi_engine.py --db v30.db world cache query '{"task":"predict","inputs":{"fresh":1,"local":1}}'
python3 agi_engine.py --db v30.db world cache learn examples/v30/continue.json
python3 agi_engine.py --db v30.db world cache query '{"task":"history"}'
python3 -m benchmarks.v30
python3 -m unittest test_v30
```

After three probes, the cache has a conditional answer of 1 and a local answer of UNKNOWN. After the continuation, local evidence supports 1. Add `"revision":1` to a query to replay the earlier state. Use `{"base":2,"restore":1}` in a lesson to append a restored snapshot. It branches from revision 1 and excludes later checks and observations. Previous revisions stay readable.

## Teaching a world

1. Supply unique control names and node names in a known causal order, at most seven names combined. Each node may depend on any controls and earlier nodes. Choose an initial parent count `degree` and a maximum `ceiling` from 1 to 3. The ceiling defaults to the initial degree. A larger ceiling retains alternatives even if all simpler models agree.
2. For real data send `events` as triples of complete inputs, forced node values and complete outputs. The forced values must agree with the outputs. A clamped node supplies evidence to its descendants only. An empty force map represents observation without intervention. The next experiment is returned even without a simulator.
3. For synthetic data the optional simulator takes ordered parents and a truth string. The first parent is the least significant index bit. Only the experiment callback sees those tables. Set a probe budget from 0 to 128. Each lesson allows up to 128 KiB. A snapshot holds at most 512 events and 128 regression checks. The database grows with revisions.
4. Define phrases using two different named variables per construction and labeled roles. Join them with commas or “and”. Unknown words and contradictory roles trigger abstention. Each `checks` entry supplies inputs, forced nodes and expected outputs. Checks gate commits and are never used to prune candidates. They may overlap training events and are not independent estimates.
5. Import a resolved concept with a source scope, fixed revision and node. The bitset learner enumerates all essential functions up to the ceiling, aligns inputs under permutation and scores candidate experiments by how they split the imported family, then by the worst remaining joint hypothesis count. A transfer hint never authorizes a plan. Local answers require agreement across all compatible models and unspecified inputs.
6. A plan minimizes simultaneous control flips. An effect compares forcing one intermediate node to 1 versus 0 with the same mechanism choices in both worlds. These quantities only apply under the supplied deterministic model assumptions.

## Reproduce and interpret the results

[Raw report](results.json) uses seed 718932, selected after development on seed 30491. The suites share a generator and are internal tests. The 33M transformer is unchanged.

### Structural learning

100 worlds each contain three controls and three observed nodes with independently sampled truth tables. Parent order is known. Testing clamps the second node alone, a pattern excluded from training. The effect test also includes settings that can overlap training. Planning is checked by exhaustive enumeration of eight inputs per world.

| Strategy | Correct intervention outcomes / 1,600 | Identified effects / 800 |
|---|---:|---:|
| Eight passive rows | 898 | 47 |
| Eight probes targeting individual nodes | 415 | 84 |
| Eight probes scored across nodes | 844 | 90 |
| Joint probes until identification | 1,600 | 800 |

All other answers here were abstentions. Full identification used 1,327 probes, at most 17 in one world. All 100 planning results matched the minimum change count or correctly determined that the goal was unreachable. At eight probes passive observation covered more predictions.

### Few-shot transfer

Each of 100 source tasks learns a two-parent function. Each target has four controls. Ten possible assignments form a probe pool and six remain unseen. Scores below count correct, wrong and abstained predictions after up to six target probes. The source gets up to eight additional probes. The first four methods allow up to two parents. The wide method allows three. Conditional and local scores in the last three rows use import-guided selection.

| Method | Same rule | Changed rule | Three-parent rule |
|---|---|---|---|
| Random, local | 350 / 0 / 250 | 305 / 0 / 295 | 210 / 41 / 349 |
| Active, local | 530 / 0 / 70 | 488 / 0 / 112 | 393 / 111 / 96 |
| Import, local | 517 / 0 / 83 | 480 / 0 / 120 | 370 / 87 / 143 |
| Import, conditional | 594 / 0 / 6 | 8 / 10 / 582 | 43 / 35 / 522 |
| Wide, local | 52 / 0 / 548 | 29 / 0 / 571 | 20 / 0 / 580 |

The imported family was refuted in 97 of 100 changed tasks. The three-parent challenge uses a conjunction. Contradictory evidence triggers abstention for the rest of a benchmark trial. A narrow search can still agree on a wrong answer before seeing a contradiction.

### Language and local operations

Six of nine answerable hand-written questions were solved. Three unfamiliar phrasings were rejected. Three additional incomplete or contradictory questions were correctly left unresolved. In a deliberately matched example, eight SQLite insert trials and three temporary-file writes yielded five correct conditional predictions on the remaining file settings. Local-only predictions abstained on all five. This measures one selected analogy with manually supplied binary features. It provides little evidence about arbitrary tasks.
