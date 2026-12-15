# JARVIS V7.1 offline reasoning

Run from the repository root on Linux with Python 3.11+ and SQLite FTS5. The local demo works without PyTorch or internet access. Use a new database for this example.

~~~sh
python3 agi_engine.py --db demo.db research lab import examples/v7/facts.txt
python3 agi_engine.py --db demo.db research lab teach examples/v7/rate.json
python3 agi_engine.py --db demo.db research lab phrase examples/v7/phrase.json
python3 agi_engine.py --db demo.db research lab ask "How far did Riya travel?"
python3 agi_engine.py --db demo.db research lab apply rate Riya
python3 agi_engine.py --db demo.db research lab apply rate Printer --aliases '{"journey":"batch","distance":"pages","hours":"minutes"}'
~~~

The answers are 144, 36 and 22. Two examples and one separate check teach the question frame and the division rule. Riya is excluded from all lessons. Printer uses a manual field mapping. To infer new paths instead, supply a new lesson with another name, two or more target examples, independent checks and a "reuse" field naming the source rule. Only the arithmetic operator is reused. The target rule becomes an independent snapshot after validation.

## Boundaries

- Local text import recognizes controlled one-sentence facts, capitalized single-token names, lowercase relations and numeric values. The question parser supports up to six links. Missing values produce UNKNOWN. Multiple distinct values for a functional relation produce CONFLICT.
- A phrase lesson specifies one exact template containing {name}. Two or more worked subjects identify a shared path up to three relations deep. Independent checks can reject a proposed path. Unfamiliar wording can still fail. Lessons are scoped to a database namespace and rechecked on use.
- Numeric learning searches two distinct paths up to three edges deep. It considers addition, subtraction, multiplication, division, minimum and maximum. It uses exact fractions and assumes compatible units. Ambiguity returns candidate rules and, when available, a hypothetical example that distinguishes them. A failed lesson leaves earlier learned rules intact.
- Reimporting a source updates its assertions atomically. Use research lab history with the absolute source path, followed by research lab rollback with the selected revision number. History and cached vectors remain on disk. Back up a real database before upgrading. Old indexed assertions are rebuilt on first use.
- Optional local embeddings use research lab embed MODEL_DIRECTORY followed by ask with --encoder MODEL_DIRECTORY. Rebuild after imports. The local checkpoint must already exist. Embeddings affect retrieval, while the verified answer checks the active fact index.
- The optional 61-parameter edge scorer learns which edges match subject and role. Parsing, ordering, conflict handling and traversal are explicit algorithms. The older selector remains available for comparison.

## Reproduce the local tests

~~~sh
python3 -m unittest discover
python3 -m benchmarks.v7_wording
python3 -m benchmarks.v7_transfer
python3 -m benchmarks.v7 --profile --out profile.json
~~~

For neural tests with CPU PyTorch installed, use fresh output paths.

~~~sh
python3 -m neural.ordered ordered.pt
python3 -m benchmarks.v7 --ordered ordered.pt --out development.json
python3 -m benchmarks.v7_transfer --ordered ordered.pt
~~~

## How to interpret the results

The [run summary](results/summary.json) records controlled synthetic results. The public final split has now been scored. Its generator was visible during implementation and the grammar covers those forms. Use a fresh external test for future claims about language understanding.

The reversal diagnostic includes 30 renamed pairs. The long-path test supplies all passages and requires exact evidence IDs alongside the correct answer. It includes missing and conflicting links. The wording test evaluates five forms on ten names each. Three forms are explicitly taught after the first attempt using other subjects. The transfer test chooses the source concept by name, then learns paths in a renamed graph. Three of six tasks fit uniquely from two target examples without a prior and five with the prior. The sixth needed a third example. The 120 tests are six rules applied to 20 new subjects after adaptation. These results do not establish unrestricted generalization.

The local profile includes 100 questions over 360 passages and excludes index building, model loading and process startup. It ran on the development host. The target i3 is unmeasured.

## Experimental 33M decoder

With the V6.5 reading.pt checkpoint, this regenerates the varied-name dataset and runs the separate experiment.

~~~sh
python3 -m neural.evidence_data reading.pt qa
python3 -m neural.trainer qa/train.jsonl qa/validation.jsonl candidate.pt --resume reading.pt --steps 125
python3 -m benchmarks.research --checkpoint reading.pt --out base.json
python3 -m benchmarks.research --checkpoint candidate.pt --out candidate.json
python3 -m benchmarks.v7_gate base.json candidate.json
~~~

The candidate is saved only on validation improvement. Resume preserves the tokenizer and initializes a new optimizer. The generated corpus has 1,000,051 training tokens, but 125 updates sample only 500 prompts with replacement. The fixed-prefix pilot scored 0/100 with supplied evidence and the varied-name pilot scored 1/100. Neither qualifies for promotion. The prior runs' temporary checkpoints are unavailable. The default answer path uses the local fact index.
