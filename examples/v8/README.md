# V8 offline relation learning

Run from the repository root with Python 3.11+ and SQLite FTS5. Use a fresh database. No GPU, API key or model download is required.

```bash
python3 agi_engine.py --db v8.db research lab import examples/v8/facts.txt
python3 agi_engine.py --db v8.db research lab discover examples/v8/lesson.json
python3 agi_engine.py --db v8.db research lab ask "Please find the city of the office of the boss of River." --induced
python3 agi_engine.py --db v8.db research lab extend examples/v8/more.json
python3 agi_engine.py --db v8.db research lab ask "Who supervises River?" --induced
```

The first answer is Oslo. Inspect the supporting records for supervisor, location, building and town. The last answer is Jade. Omitting `--induced` keeps the previous query interface.

## Teaching a new relation

Use [facts.txt](facts.txt) for the assertion format and [lesson.json](lesson.json) for the three lesson sections.

1. Give single-concept examples with at least two distinct subjects per word. The learner intersects paths of one to three edges from each subject to its answer. If multiple paths survive, add a subject on which their predictions differ.
2. Give two-concept combinations where reversing the order changes the answer. A 48-parameter neural network learns pairwise ordering from the demonstrated outcomes. The graph executes the resulting sequence, up to six edges.
3. Reserve fresh subjects for checks. A failed check blocks persistence. Use [more.json](more.json) to add vocabulary and examples with new checks. Extension replays the prior lesson.

The reader assumes one recognizable subject and a limited vocabulary. It can combine learned words in new questions. It cannot infer arbitrary English or invent new graph operations. The 33M transformer is unchanged.

## Reproduce the evaluation

```bash
python3 -m benchmarks.v8 --start 62820 --count 20
python3 -m benchmarks.v8_language
python3 -m unittest discover
```

[Generated results](benchmark.json) cover 20 fictional worlds. Each world teaches a fresh vocabulary using 12 single examples, four combinations and two checks. Test subjects differ from teaching subjects. Half the worlds reverse the order convention. All 720 answerable cases succeeded, including 240 each with two, three and four concepts. All 80 missing and 80 conflicting cases were handled correctly. An additional 200 unseen-word controls triggered abstention. Fixed order and fixed anchor methods each solved 360 of 720 answerable cases. A learned direction table solved all 720, so these cases show no advantage for the neural scorer.

[English probes](language_results.json) improved from 5/12 to 11/12 on the same questions after extra teaching. On six additional questions, the reader answered three correctly and abstained on three. [Before the guard](before_guard.json), it incorrectly returned Luca for “Where does the boss of River work?” The intended answer was Annex. That failure prompted a check for unfamiliar placement of words around the subject. The six questions are now regression cases. Use fresh questions for independent evaluation.
