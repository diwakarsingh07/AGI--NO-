# JARVIS graph learning prototype

**V147 · 33M full-text training pilot** · [Open Colab](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_V147_Train.ipynb) · [Setup and data sources](JARVIS_V147_Guide.md) · [CPU results](JARVIS_V147_Results.json) · [Source](v147/)

The decoder reads the full question and can use recurrent relation evidence. The notebook trains on worked math solutions and other public data. Leave `INITIAL` blank for a fresh start. Model weights are separate. Run `python -m unittest test_v147` with PyTorch installed to check the implementation offline.

**V101 local learning and reliability** · [Open Colab](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_V101.ipynb) · [Run locally, teach and review results](v101/README.md) · [Test data](v101/reference.json)

**V52–V100 combined CPU lab** · [Run locally and inspect limits](v100/README.md) · [Open Colab](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_V100.ipynb)

**V10–V30 combined offline experiment** · [Run, results and limits](examples/v30/README.md) · [Open Colab](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_V30.ipynb)

**V9 offline transfer** · [Run and interpret V9](examples/v9/README.md) · [Open Colab](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_V9.ipynb)

**V8 offline concept learning** · [Demo and evaluation](examples/v8/README.md) · [Run in Colab](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_V8.ipynb)

**V7.1 offline reasoning** · [Local commands, tests and limits](examples/v7/README.md) · [Run in Colab](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_V71.ipynb)

The V7 pilot section below describes the earlier baseline. V7.1 adds ordered paths, learned phrasings, numeric rule transfer and source rollback. The public final split was scored after freezing the core.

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

## Monitoring decisions

Use a fresh database for the example. Observations below simulate a device.
Each command runs in a separate process.

```sh
jarvis() { python3 agi_engine.py --db monitor-demo.db "$@"; }
for trial in 1 2 3; do
    jarvis observe idle quick ready
    jarvis observe idle inspect checked
    jarvis observe checked start ready
done
jarvis decide idle ready
jarvis resolve 1 idle --source simulator
jarvis decide idle ready --correct 1
jarvis resolve 2 checked --source simulator
jarvis report idle ready
```

Use the IDs printed by decide. Only resolve a decision with an actual observation.
Resolve records the transition itself. Repeated identical resolutions are idempotent.
Use --correct when back in the same starting state after a mismatch. It excludes
the earlier first action. For a different current state, run decide from that state.

The original plan command remains exploratory. Decide requires at least three
observations per state/action and a smoothed probability of at least 0.70 for
each proposed outcome. These defaults are heuristics, adjustable through
GraphModel.decide(min_support=..., threshold=...) with state and goal supplied.
For h matches in N observations the estimate is (h+1)/(N+2). For each
resolved forecast, the Brier score is the squared difference between the saved
probability and the binary match indicator. Lower is better. Report aggregates
by action and predicted outcome, counting corrections at the individual step
level. A match on an intermediate step can still leave the goal unfinished.
The decision ledger persists separately from journal retention.

## Cognitive core

Use Python 3.10+ with SQLite 3.25+. Run commands from the repository root.
The symbolic commands run offline with the standard library.

```sh
python3 agi_engine.py solve 'AP sum ratio (7n+1):(4n+27)'
python3 agi_engine.py solve 'A before B. B before C. Is A before C?'
python3 agi_engine.py observe idle launch running
python3 agi_engine.py simulate idle launch
python3 agi_engine.py consolidate
```

The parser accepts these restricted forms and the Q13 wording in test_core.py.
AP uses the middle term identity checked by finite differences. Strict ordering
uses reachability checked by an independent cycle test. The graph records
the checked result after solving. It cannot establish new math laws itself.
Sparse word retrieval uses SQLite postings. Simulation propagates empirical
transition frequencies with missing or pruned probability reported as unknown.
Consolidation reports recurring transitions with support of at least three.

For local rule induction save the following as map.json.

```json
{"name":"scale","source":"demo","train":[[0,1],[1,3],[2,5]],"check":[[4,9],[5,11]]}
```

Run `python3 agi_engine.py acquire map.json`, then
`python3 agi_engine.py apply NODE_ID 10` with the returned node ID.
The result should be 21. Only affine hypotheses are supported. Two unseen
checks are required. The caller supplies the evidence and its provenance.
Passing finite examples cannot establish universal validity.

### Local training and evaluation

Install PyTorch 2.6+ in a Python environment for neural commands. A local
checkpoint contains the vocabulary, architecture, weights and validation loss.
Use a new output path per run. The trainer keeps the best validation checkpoint
within that run. Use JSONL records with string prompt and answer fields.

```sh
python3 -m benchmarks.generalization tasks
OMP_NUM_THREADS=2 python3 -m neural.trainer tasks/train.jsonl tasks/valid.jsonl tiny.pt --tiny --steps 100
OMP_NUM_THREADS=2 python3 -m benchmarks.transfer tasks/test.jsonl --checkpoint tiny.pt
python3 agi_engine.py solve 'X before Y. Y before Z. Is X before Z?' --checkpoint tiny.pt
python3 -m unittest -v
```

Omit --tiny to use the 33,615,360 parameter decoder (9 layers, width 512,
8 heads, 8192 vocabulary slots, context 2048). Training defaults to CPU.
Use --device cuda for a CUDA environment. The trainer holds the input splits
in RAM. The generator uses two-edge training and validation chains and
four-edge test chains with separate entity prefixes. Scores measure exact
answers on this synthetic task. The neural proposal is compared against
the symbolic answer and recorded as an episode. Neural weights change only
during explicit training. No checkpoint ships in the repository.

## Learning action rules from experiments

Use Python 3.10+ and run from the repository root. This lab uses SQLite and
the standard library. The filesystem experiment performs real file creation
and hard linking inside disposable temporary directories. The names of the
three actions refer to local files, with no external publishing.

```sh
python3 agi_engine.py --db lab.sqlite3 lab files-demo
python3 agi_engine.py --db lab.sqlite3 lab inspect local-files-v1 stage
python3 agi_engine.py --db lab.sqlite3 lab history local-files-v1 stage
python3 agi_engine.py --db lab.sqlite3 lab plan local-files-v1 000 111
python3 -m benchmarks.foundations --seeds 10
python3 -m unittest -v
```

Each experiment has a stable ordered list of one to six binary sensors. A
candidate action sets or clears one sensor when zero, one or two other
sensors meet learned conditions. This hypothesis language is supplied by
the programmer. The learner receives sensor readings and action names.
It discovers the target, value and conditions by eliminating incompatible
candidates. An identified rule is unique within this language under the
assumption of deterministic, stationary observations.

### Connect a resettable simulator or driver

```sh
python3 agi_engine.py --db lab.sqlite3 lab register sample power ready
python3 agi_engine.py --db lab.sqlite3 lab inspect sample start
python3 agi_engine.py --db lab.sqlite3 lab observe sample start 10 10 11 --source example --version 1
python3 agi_engine.py --db lab.sqlite3 lab predict sample start 00
```

The sample trial illustrates the input format. For a real experiment,
use the probe returned by inspect. Reset to that state for two independent
trials, once without the action and once with it. Pass the start state,
no-action result, action result, source and inspected version to observe.
Repeat until identified or unsupported. External drivers are responsible
for honest readings and controlling other causes. A drifting control
rejects the trial. Predictions return null on disagreement. Only uniquely
identified rules participate in shortest-path planning. The lab plan command
returns proposed actions and predicted states for the caller to verify.

Trials and their journal entries commit together. A counterexample that
eliminates all current candidates starts a new version from that reading.
Earlier versions stay in history and drop out of planning and transfer.
Multi-bit effects quarantine an action as unsupported. Sensor noise can
trigger mistaken revisions. Register a new domain for changed sensor layouts.
Experiment records survive episode retention.

### What the comparison measures

Each seed generates ten four-switch panels with fresh sensor names, action
names and dependency order. The first three panels supply experience.
On later panels the adaptive strategy weights each surviving rule by one
plus the number of identified rules in other panels sharing its output
value and condition polarities. It chooses the probe minimizing the sum of
squared outcome bucket weights. Uniform selection uses the same algorithm
with all weights equal to one. This is a simple learned prior over experiments.
Both strategies continue until a unique rule remains.

Probe counts cover the seven evaluation panels per seed. The evaluator
checks each action on every state it did not probe, so the denominators can
differ. It also executes each composed plan against the simulator.
All panels share a family of positive switch dependencies. Test results
therefore measure transfer within that family. The simulator contains the
true dynamics, while the inference code receives only trial outcomes.
The experiment trains no Transformer weights.

## Discovering features and hidden states

These experiments run with the standard library from the repository root.
They use the same SQLite file as the rest of the engine. The original matched
trial lab is still available. The new commands accept observational examples,
so a successful fit establishes predictive agreement, not causal identification.

### Learn a multi-output transition

Use fresh example filenames. The generators create each example once.

```sh
python3 -m benchmarks.invention --seeds 10 --example rack.json
python3 agi_engine.py --db research.db lab invent rack cycle rack.json
python3 agi_engine.py --db research.db lab explain rack cycle
python3 agi_engine.py --db research.db lab forecast rack cycle 000000
python3 agi_engine.py --db research.db lab route rack 000000 000001
```

To provide your own measurements use the following JSON format.

```json
{
  "source": "rotation experiment",
  "fields": ["x", "y", "z"],
  "train": [["100","001"], ["010","100"], ["001","010"]],
  "check": [["011","110"], ["101","011"]]
}
```

Each pair gives a history and its observed next state. Each frame has one
digit per sensor in field order. Use up to 16 sensors and one to four frames
per example, oldest first, separated by a slash (for example 010/101).
Training and check histories must be disjoint. Keep final tests outside
the file. A candidate must match every check before activation. This finite
test can miss incorrect generalizations.

The default search builds expressions from sensor columns, constants,
NOT, AND, OR and XOR. It packs observation columns into Python integers
and retains one expression per distinct result on the training set.
Repeated subexpressions appear as shared nodes in the explanation. Short
nested expressions from other active domains can become one-operation
features with new sensor bindings. Use --no-transfer to disable importing.
The default cost is five operations per output. Use --max-cost and --budget
to control cost and total candidate attempts. The separate --factor method
looks for fully observed groups of up to six relevant inputs per output,
then compiles their truth tables into decision trees. Its budget counts
input subsets. It ignores expression cost and imported features.

Forecast returns a program ID. To report a measurement, use
`python3 agi_engine.py --db research.db lab audit rack cycle 000000 000001 --version 1 --source meter`
with the actual forecast ID, observed outcome and source. A mismatch retires
that version from forecasting, planning and future feature imports. Other
models contain their own validated copies. Prior audit evidence must still
hold when refitting. Use another domain if the environment changed.
Routes are predicted plans with a limit of 1024 histories. They do not run
device actions. Each domain needs a consistent sensor order.

### Infer a finite memory from sequences

```sh
python3 -m benchmarks.hidden_states --example signal.json
python3 agi_engine.py --db research.db lab infer-states signal signal.json
python3 agi_engine.py --db research.db lab sequence signal aabaaaa
python3 -m unittest -v
```

The file contains a source string and train/check objects mapping strings
of input symbols to observed labels. Each sequence begins at reset. Include
the empty sequence and all strings through a common short training length.
The learner groups histories by their responses to possible continuations.
It extends the continuations until the groups have consistent transitions,
then checks the machine on disjoint sequences before saving. The number of
states and transitions are inferred. The training table grows exponentially
with alphabet size and length, so each split is capped at 8192 observations.

### Reading the benchmarks

The circuit benchmark compares the old single-effect rule class against
induced multi-output, compound, and two-frame transitions. Each seed uses
32 training rows, 16 checks and 16 untouched tests per task. The feature
transfer comparison counts imported expressions as one operation. A separate
cost-four run checks whether fresh synthesis can also solve the compound
task. Candidate counts measure search effort, not wall time. The stress task
uses random four-input truth tables. Its second projection run moves 12 of
the 16 check rows into training and preserves the same 16 test rows.
Each seed uses an isolated database. The sequence benchmark learns from
lengths 0 through 5, checks four additional sequences, then scores lengths
100 through 299. These are synthetic results within explicit model classes.
Neither experiment updates Transformer weights.

## Learning from local measurements

Use Linux, Python 3.10+ and CPU PyTorch 2.6+ for the neural experiment.
Start with a fresh database to reproduce the first three cycles.

```sh
python3 agi_engine.py --db experience.sqlite3 grow --cycles 3
python3 agi_engine.py --db experience.sqlite3 evaluate-local
python3 -m benchmarks.local_transfer --db experience.sqlite3
python3 agi_engine.py --db experience.sqlite3 estimate write 1200 100 25
```

Each bounded cycle collects 96 independent input tuples per task and replays
up to 32 difficult training cases. The drivers use disposable files,
in-memory SQLite tables, and generated uncompressed WAV data. The task inputs
in order and the measured outputs are

| Task | Inputs | Measurement |
| --- | --- | --- |
| write | initial size, offset, positive write length | file size in bytes after pwrite |
| page | row count, offset, limit | rows returned by SQLite |
| pcm | frame count, channels, sample width in bytes | bytes read from the WAV payload |

A 1,217-parameter regression network per task starts from the last accepted
weights. On the first cycle the reference is the training median. A
candidate replaces its reference if mean absolute error drops by more than
1% and worst error does not increase on 64 validation cases. This comparison
is local to that sample. The split generator reserves disjoint first-input
values for training, validation and test. Validation samples can recur
across cycles. The test suite compares the first and active checkpoints
on the same 128 cases per task and reports extrapolation on 64 larger cases.
Use the same run ID when comparing repeated evaluations.

Separately, the rule search builds integer expressions using zero, input
fields, addition, subtraction, multiplication, minimum and maximum. A
formula must match training and validation measurements exactly. It can
still fail on new data. Estimate prefers the accepted formula, falling
back to the neural head within the generator's training range. It reports
null when neither is available. The extrapolation benchmark deliberately
scores the raw network outside that range.

The transfer benchmark tries variable permutations from learned expressions
on 16 real file reads, verifies on another 16, then tests on 128 untouched
reads. Its field order is requested length, position, file size. This
tests a shared numerical relationship across operations. Input fields
and measurement drivers are supplied by the experimenter.

The CLI runs one CPU thread. The three small networks train independently
of the language Transformer. Checkpoints, replay data, and scores commit
together in the chosen SQLite database. Keep this file to resume. To move
to the parent of active run 3 use
`python3 agi_engine.py --db experience.sqlite3 rollback-local 3`.
The expected ID prevents a stale rollback. Old checkpoints occupy disk until
you retire the database. Learning runs only when invoked.

### New measurement sources

Save integer examples in a JSON file such as area.json.

```json
{
  "fields":["height","width"],
  "source":"rectangle measurements",
  "train":[[[1,4],4],[[3,2],6],[[7,5],35],[[0,9],0]],
  "check":[[[2,3],6],[[2,9],18],[[4,4],16],[[5,6],30]]
}
```

```sh
python3 agi_engine.py --db experience.sqlite3 learn-rule area area.json
python3 agi_engine.py --db experience.sqlite3 use-rule area 50 32
```

These two commands run without PyTorch. The learner tries prior formulas
and input bindings before searching for new expressions. It accepts one
to five fields and 4 to 256 distinct input rows per split. A conflicting
check rejects the candidate. Use a fresh name for each version. The caller
provides measurements and decides which examples stay outside training.

## Inquiry V3

Run in a clean checkout with Python 3.10+ and CPU PyTorch 2.6+.
The train command initializes two new models. Use fresh filenames to keep earlier runs.

```sh
python3 agi_engine.py inquiry train
python3 -m benchmarks.inquiry
python3 agi_engine.py inquiry teach build collect,compile compile,package package,install install,run
python3 agi_engine.py inquiry ask build "Is compile before install?" --model relations.pt --language narrator.pt
python3 agi_engine.py inquiry ask build "Is install before compile?" --model relations.pt
python3 agi_engine.py inquiry adapt --output adapted.pt
```

The relational network has 625 trainable parameters. It learns a shared
message update from shuffled directed acyclic graphs of 3 to 6 nodes.
Supervision comes from known reachability in generated experiments.
Input consists of an adjacency matrix and a start marker. Run one round
per node, then read out each queried direction. The network gets a supplied
graph structure. It does not extract an arbitrary graph from prose.
Its parameters and checkpoints are independent of the earlier 33M decoder.

The independent checker uses graph search and a topological consistency
check. The returned neural_proposal is captured before verification.
Ask accepts questions such as "Is A before B?", "Does A come after B?",
"Is A smaller than B?" and "Is A larger than B?". Identifiers are single
words. A scope isolates a problem and has up to 62 stored entities and 128
comparisons per relation. Teach records the latest observation for each
pair, preserving previous observations as episodes. Correct a reversed
edge by supplying it in the new order. Older conclusions are recomputed
from current evidence. A cycle triggers a conflict report.

For size experiments, use simple filenames in one directory. Keep one
scope per directory. Measure explicitly refreshes the evidence.
An equal measurement removes the strict relation and leaves the order
unresolved. Ask with --folder selects missing comparisons between partial
paths, excluding the question itself, and observes local file sizes within
the requested budget. It uses cached evidence until measured again.
The benchmark includes a disposable demo with a restart and correction.
Only the demo creates temporary files. It does not touch user documents.

```sh
python3 agi_engine.py inquiry measure box ./samples A B
python3 agi_engine.py inquiry measure box ./samples C D
python3 agi_engine.py inquiry ask box "Is A smaller than D?" --folder ./samples --budget 1 --model relations.pt
```

Adapt uses up to 32 unique disagreement snapshots collected by ask, with
synthetic rehearsal. The candidate gets a separate checkpoint only when it
corrects more previous errors and makes no additional errors on each of
three fixed validation sets. Replaying the same examples is a training
metric. Use independent tests before adopting adapted.pt. If there are no
mistakes the command skips training. Pass the chosen checkpoint explicitly.

### Language options

The built-in tiny decoder is trained on eight short report examples.
Add your own local prompt/answer JSONL using inquiry train --corpus FILE.
Keep each prompt and answer together within 256 tokens. The draft is
unverified and never becomes a fact. For more flexible generation, the
optional chat command takes a local Transformers folder with a compatible
chat template, tokenizer and safetensors weights. Tested with transformers
4.57.3 and HuggingFaceTB/SmolLM2-135M-Instruct. LocalChat loads offline.
Its free-form replies may be inaccurate. Up to 16 current comparisons from
the named scope are included as context. Recognized ordering questions go
directly to the verifier. Run the language model only when needed.

```sh
python3 agi_engine.py inquiry chat ./local-model build "Explain what compilation means." --model relations.pt
```

## V4 · Active discovery and world models

[Open the CPU experiment in Colab](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_V4.ipynb).
Python 3.10+ and the standard library are sufficient for this module.

```sh
python3 -m benchmarks.dynamics
python3 agi_engine.py dynamics demo trial
python3 agi_engine.py dynamics rollout trial_transfer 50 '[[12,2],[7,4]]'
python3 agi_engine.py dynamics plan trial_transfer 50 0 '[[12,2],[7,4],[0,6]]'
python3 -m unittest test_dynamics
```

The benchmark uses a disposable database. The CLI demo saves four models to
jarvis.sqlite3. Use a fresh prefix for each demo. Each action on the file
model is [bytes requested, bytes appended]. Append happens before reading.
The planner returns a shortest sequence within the horizon, or null if none
is found. It simulates actions. Only the benchmark tests the plan on a
temporary file. No OS automation or neural checkpoint is required.

For a custom experiment, supply a trusted, resettable Python callable.
Each call receives one state and two controls in the range 0 through 34
and must return a nonnegative integer up to 10^9. The callback runs with
your process permissions. Use disposable fixtures.

```python
from agi_engine import GraphModel
from cognition.dynamics import Dynamics
graph = GraphModel("capacity.sqlite3")
try:
    lab = Dynamics(graph)
    result = lab.learn("buffer", ["used", "incoming", "capacity"],
                       lambda used, incoming, capacity: min(used + incoming, capacity))
    print(result)
    if result["accepted"]:
        print(lab.rollout("buffer", 8, [[7, 10], [12, 30]]))
finally:
    graph.db.close()
```

The learner considers expressions with up to three operations drawn from
addition, subtraction, minimum and maximum over three inputs and zero.
It keeps one representative per distinct output vector on 43 candidate
experiments. For each possible probe x it counts how many remaining
hypotheses predict each value y. Minimizing sum_y count(x,y)^2 minimizes
the expected number of survivors under a uniform prior over signatures.
Models persist with their trial log, provenance and an episodic record.

By default the learner tries up to 16 recent models, testing both control
orders. Pass prior=None for a cold start or a model name for controlled
transfer. The benchmark names the queue as the only prior so the cold file
fit cannot leak into transfer. Both paths require 12 validation comparisons.
Failed validation of a prior triggers a fresh search with a disjoint validation
set and rechecking of every observation. The probe budget excludes validation.
The calls count includes all learning and validation observations and excludes
the later trajectory tests. Cached source learning has its own cost.

The file and queue share a recurrence by construction. The changed queue
processes old jobs before admitting new jobs. The evaluation uses 32 fixed
12-step trajectories per model with larger controls, feeding predictions
back into the model. Finite tests can miss thresholds outside the probe
range. The notebook demonstrates such a failure. These small deterministic
tasks do not establish general reasoning or safe control of real systems.

## V5 · Revising a hidden limit

Run the CPU experiment with Python 3.10+ from the repository root.

```sh
python3 -m benchmarks.revision
python3 -m benchmarks.revision --source /path/to/jarvis.sqlite3
python3 -m unittest discover
```

The optional source must contain the V4 trial_queue model. The benchmark
works on a temporary copy, reopens it and discards it after scoring. To
keep a revision, pass a Dynamics instance backed by your own database to
learning.revision.audit with a fresh name and a trusted resettable callback.

```python
from agi_engine import GraphModel
from cognition.dynamics import Dynamics
from learning.revision import audit

graph = GraphModel("jarvis.sqlite3")  # after dynamics demo trial
try:
    lab = Dynamics(graph)
    def fixture(state, incoming, removed):
        return min(100, max(0, state + incoming - removed))
    print(audit(lab, "trial_queue", "buffer_v1", fixture))
finally:
    graph.db.close()
```

The callback defines the simulated environment. The learner receives
measurements and tests three possible corrections to the saved formula,
a ceiling, a floor or an additive offset. Inputs expand geometrically up
to 256 per field by default. Use only safe, isolated experiments. A mismatch
outside the three supported families can result in abstention. No mismatch
within the probe range gives no guarantee beyond that range. Accepted
revisions preserve the parent and work with rollout and plan. For transfer,
specify an audited model by name because small probes may miss its limit.

## Research targets after V4

These eight proposed tests track engineering progress. Passing them would
still require independent investigation of general intelligence.

1. **Hidden constraints.** Discover multiple interacting limits, reject unsupported changes and retain original models. V5 covers single output corrections.
2. **Grounded language.** Convert unseen paraphrases into facts and actions. Ask for clarification on ambiguous input. Test against labeled interpretations.
3. **Concept discovery.** Learn useful state variables from raw observations. Compare against supplied variables and a memorization baseline.
4. **Causal models.** Predict the results of interventions with distractors, noise and partial observations. Score predictions on unseen interventions.
5. **Transfer.** Compare against learning from scratch on unseen task families with equal budgets. Include unrelated tasks to measure harmful transfer.
6. **Continual learning.** Learn a sequence of tasks and retest earlier ones after each update and restart. Measure retention and rollback.
7. **Long-horizon planning.** Recover from interrupted plans in isolated simulated environments. Measure completed goals and constraint violations.
8. **Independent evaluation.** Freeze the agent, run unfamiliar tasks designed by others and report failures, uncertainty, CPU time and peak memory.

## V6 · Comparison dialogue

[Open JARVIS V6 in Colab](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_V6.ipynb).
Use Python 3.10+ and the standard library. The CLI and Python dialogue
share the V3 comparison table. Separate scopes isolate unrelated tasks.

```sh
python3 agi_engine.py talk build "Build comes before Test. Deploy follows Package. Does Build happen before Deploy?"
python3 agi_engine.py talk build "Yes"
python3 agi_engine.py talk build "Which comes last, Deploy or Build?"
python3 agi_engine.py talk build "Learn from Build zorks Deploy."
python3 agi_engine.py talk build "Scan zorks Publish. Does Publish follow Scan?"
python3 -m benchmarks.dialogue
python3 -m unittest test_dialogue
```

Run the example with a fresh scope. Use single-word case-sensitive names.
The parser accepts affirmative order and size comparisons, up to 16 sentences,
and a single final question. Unsupported wording and pronouns require a
restatement. Input is transactional. A cycle or a rejected clause rolls
back the whole turn. To reverse an existing direct fact, use a statement
such as "Correction: Test comes before Build."

A pending question survives restarts. Supply a new comparison or answer
Yes to the specific missing link. A No requires an explicit comparison
because ties and incomparability are possible. Cancel drops the question.
The evidence path is checked against stored observations, which can be wrong.

Learn from assigns a phrase to one of four comparisons using an example
that already has a known direction in exactly one domain. This is a scoped
convention inferred from one example. It can misinterpret an unrelated verb.
Use "Forget phrase zorks" to remove the mapping. Facts remain until corrected.
No neural weights change. The benchmark covers hand-authored grammar cases
and does not establish comprehension of arbitrary English.

## V6.5 · Learn a graph path and read local documents

[Open in Colab](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_V65.ipynb).
For local graph and text search use Python 3.10+ with SQLite FTS5.

```sh
python3 -m benchmarks.knowledge
python3 agi_engine.py knowledge study read examples/reading/train/systems.txt
python3 agi_engine.py knowledge study ask "Why does a queue grow?"
python3 agi_engine.py knowledge study record "Studio Four" produced Delta credits
python3 agi_engine.py knowledge study record "Studio Four" "based in" Summit directory
python3 agi_engine.py knowledge study record "Studio Four" "based in" Ridge revised --replace Summit
```

Pass arbitrary subject, relation, object and source strings to record. A
lesson is a JSON object with name, examples and checks. Each row contains
a question, the exact known subject in that question, and the expected
answer. See benchmarks/knowledge.py for a complete fictional example.
Use `python3 agi_engine.py knowledge study learn lesson.json` after recording
the underlying facts. A concept needs 2–32 worked examples and 1–32 checks
using disjoint subjects. A unique common path of up to three directed or
reverse links must produce a single correct answer for each row. A correction
can invalidate the path. The next query checks support again. The graph
returns source records, which can themselves be incorrect. Keep a scope
under 4097 claims. Search has a budget of 10000 edge visits per traversal.

Document search returns excerpts, without converting text into assertions.
Reimporting the same source name replaces its passages in that scope. Use
up to two million characters per source. Optional ask flags are as follows.

- `--encoder DIR` uses a local mean-pooled sentence model. Tested with
  sentence-transformers/all-MiniLM-L6-v2. It ranks up to 128 recent chunks
  alongside lexical retrieval and suggests alternate wording. Review it
  and ask again. Similarities are heuristic scores.
- `--chat DIR` uses a local instruction model such as
  HuggingFaceTB/SmolLM2-135M-Instruct. Both pretrained options use
  Transformers 4.57.3 and local safetensors. Free-form drafts can be wrong.
- `--decoder FILE` uses your own PyTorch decoder instead. No draft is
  stored as evidence. A repeated five-word phrase filter can miss errors.

### Document training

```sh
python3 -m neural.reading examples/reading/train examples/reading/validation reading.pt --steps 50
python3 -m unittest discover
```

Use PyTorch 2.6+ for the neural paths. Replace the toy files with UTF-8
documents you have permission to use, in separate folders of up to 8 MB
each. Validation documents must be independent of training. The loader
checks for repeated normalized paragraphs, but cannot detect all leakage.
The default initializes the existing 33M decoder. Use --tiny for a smoke
test or --device cuda on a GPU. --resume FILE restores compatible weights
and vocabulary with a fresh optimizer. The destination must be new.
The best candidate is saved only if validation loss improves. The supplied
1482 training tokens exercise the pipeline and cannot train a fluent model.

## V7 pilot · Evidence retrieval and answer selection

[Run the V7 development notebook](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_V7.ipynb).
The notebook trains a small selector on CPU and exports the weights and
development report. The 33M comparison is optional. No cloud inference API
or live browser is used.

### Reproduce the experiment

```sh
python3 -m benchmarks.research
python3 -m benchmarks.research --selector --out development.json
python3 -m benchmarks.perturb
python3 -m unittest discover
```

The first command requires Python 3.10+ on Linux and SQLite FTS5. Install
PyTorch for the selector or decoder. Use a fresh output filename. To compare
the earlier decoder, train it as in V6.5 and pass its checkpoint.

```sh
python3 -m neural.reading examples/reading/train examples/reading/validation reading.pt --steps 50
python3 -m benchmarks.research --selector --checkpoint reading.pt --out comparison.json
```

Each synthetic split contains 40 direct, 30 two-hop, 15 conflicting and
15 missing questions across four domains. The generator assigns labels.
No independent human review has been performed. Development and final
questions use different subject names, source passages and phrasing.
The final split is reproducible and public. Reserve --split final until
the system is frozen. Do not use results from that run for tuning.
Report files contain the answer key.

The evidence score requires every supporting passage within the top five
for the 70 direct and two-hop questions. Supplied context includes
distractors. The rule score requires the correct answer and source IDs for
all required facts. Missing cases reward abstention. Neural scores use
exact answers without a citation requirement. Decoder outputs are greedy,
stripped, case-insensitive and limited to 12 tokens. Process peak RAM
includes all loaded models. CPU latency here is not an i3 measurement.

| Development mode | Complete evidence /70 | Rules /100 | Selector /100 | V6.5 decoder /100 |
|---|---:|---:|---:|---:|
| No evidence | 0 | 15 | 15 | 0 |
| Supplied passages | 70 | 100 | 100 | 0 |
| SQLite keyword search | 52 | 82 | 82 | 0 |
| Search following shared names | 70 | 100 | 100 | 0 |

The rule reader was tuned on these templates. The 1,723-parameter neural
selector uses seven hand-engineered overlap features and learns from 4,096
synthetic examples. It chooses a name, UNKNOWN or CONFLICT. The earlier
selector trained on 2,048 simple records scored 30/120 on perturbations.
Training with extra branches and missing and contradictory second links
raised this to 120/120. Those are four diagnostic patterns with 30 renamed
examples each, used during development. None of these scores establishes
general language comprehension. The 33M checkpoint had only 1,482 tokens
of pretraining and was never tuned to this answer format.

### Use local saved pages

```sh
python3 -m neural.selector selector.pt
printf '%s\n' 'The owner of River is Jade.' 'Jade lists Oslo as its office.' > project-demo.txt
python3 agi_engine.py research lab import project-demo.txt
python3 agi_engine.py research lab ask "What is the office of the owner of River?" --selector selector.pt
```

Omit the selector option for a standard-library run. Import UTF-8 TXT or
HTML up to 2 MB. An optional --url records a user-supplied attribution
without visiting the address. The index stores import time and a digest
of normalized passages. Reimporting the same origin replaces its entries.
Identical normalized content within a scope is rejected under another origin.
The HTML parser ignores common script and navigation elements. No page code
is executed. Check that the extracted text and attribution are accurate.
Answers are limited to retrieved records. A missed source can hide a conflict.
The parser expects relations like the two examples above, with capitalized
single-word names. For arbitrary prose inspect the retrieved passages.
The selector is a separate proposal and never overrides the cited result.
