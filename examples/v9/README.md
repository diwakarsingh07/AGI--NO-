# V9 offline experiments

Run with Python 3.11+ and SQLite FTS5 at the repository root. No GPU or API key required. The two modes are independent symbolic experiments. They leave V8 and the 33M model intact.

```bash
python3 agi_engine.py --db v9.db research demo import examples/v8/facts.txt
python3 agi_engine.py --db v9.db research demo nest examples/v9/nest.json
python3 agi_engine.py --db v9.db research demo ask "Where does the boss of River work?" --nested
python3 agi_engine.py --db v9.db research demo transfer examples/v9/transfer.json
python3 -m benchmarks.v9
python3 -m unittest test_v9
```

## Nested language

Each pair of examples in [nest.json](nest.json) teaches a fragment or a question. Distinct subjects must share exactly one graph path to the demonstrated answers. Question marks mark the outer phrase. The parser consumes every word, recursively substituting expressions for subjects. Competing paths cause abstention. Lessons persist by scope and are rechecked against current facts. The example follows River to Jade to Annex. Try changing the wording or setting `--budget 1`.

The [results](results.json) contain 12 handwritten development probes with a familiar subject. Seven were answered, four had unfamiliar wording and one had competing parses. Some probes reuse V8 questions. This is a regression exercise with additional teaching, not an independent comparison to V8.

## Rule transfer

[transfer.json](transfer.json) uses fictional plant and cache labels. Its answer is 1. Field order defines the input indices in the returned explanation. Examples teach a Boolean function. Support and checks both filter the possible field assignments, so neither counts as test data. Each call reads the entire file. Use distinct target rows for support, checks and query. When compatible functions disagree, the learner can suggest a record that splits them.

Search covers three or four binary inputs and up to three AND, OR, XOR or NOT operations. It deduplicates full truth tables, tries all field permutations and answers only on consensus. Field names convey no meaning. Consensus depends on the assumption that the target obeys the source rule after renaming.

## Evidence and limits

Seed 17321 generates 100 worlds and 73 distinct source functions. Each uses 12 source labels and 7 target labels. The 4 remaining source rows and 9 remaining target rows are scored separately. Target-only search uses the same 7 target labels. The majority baseline always predicts the more common observed target bit.

| Target condition | Transfer correct / wrong / abstain | Target only correct / wrong / abstain | Majority correct |
|---|---|---|---|
| Same rule, permuted inputs | 699 / 0 / 201 | 98 / 0 / 802 | 540 |
| Different rule within search space | 75 / 42 / 783 | 55 / 0 / 845 | 841 |
| At least two inputs true | 89 / 49 / 762 | 49 / 7 / 844 | 548 |

The second control uses an imbalanced all-AND or all-OR rule. The final control falls outside the search space. Wrong predictions in both controls show why agreement cannot certify an analogy. These tests measure structural transfer on synthetic data. Real-world transfer remains unverified.
