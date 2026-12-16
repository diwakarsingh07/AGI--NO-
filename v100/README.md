# JARVIS V100 · offline experiment suite

[Open the CPU notebook](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_V100.ipynb) · [Recorded development run](reference.json)

This combines the V52–V100 roadmap into one research build. The version number carries no claim of AGI. All reported scores come from internal tests with supplied task formats. The operator set, experiment boundaries, scoring functions, feature extraction and tool dispatch are programmed. There is no arbitrary code generation, background service or automatic OS control.

## Run on Linux

Use Python 3.11+ with SQLite serialization support, NumPy and a C11 compiler named `cc`. On Arch, the relevant packages are `python`, `python-numpy` and `gcc`. No PyTorch, network or model checkpoint is required for the main run. From the repository root run:

```bash
python3 -m unittest test_v100
python3 -m v100.runtime train
python3 -m v100.runtime request '{"op":"ask","text":"Find power: work=150, time=5"}'
python3 -m v100.runtime request '{"op":"series","values":[1,2,3,4,5,6,7,8],"goal":"review:trend"}'
python3 -m v100.runtime evaluate v100/examples.jsonl
python3 -m v100.runtime export JARVIS_V100.zip
```

The ZIP already has a trained `run/` directory. After extracting it, start with a request. A fresh run needs a new directory, e.g. `python3 -m v100.runtime --root trial2 train --seed 83121`. The same prefix selects that run for other commands. In the Git checkout, `python3 agi_engine.py v100` is an equivalent entry point. Use a separate process per training run to isolate the inherited Python modules.

Only open trusted local directories. They include executable code, model files and private query history. Export omits the question audit table contents and retains the local original. The exported evidence journal and learned rules can contain personal data. Keep the ZIP private. The C library is rebuilt locally after extraction. The graph supports one writer per directory. A single CLI call can rebuild the graph from the journal. Keep a Memory instance for repeated queries. Avoid comparing cold start with traversal-only timings.

## Roadmap coverage

| Versions | Running implementation | Boundary |
|---|---|---|
| 52–53 | C11 CSR traversal over NumPy memory maps. Integer rule and node indices. Conjunctive rules and cycle handling. | Python builds the graph. Compact adjacency has no text or vectors. |
| 54–55 | Source-indexed rule journal, temporal replay, sparse TF-IDF search, inherited SQLite task and episode history | Search is lexical. Neural weights and program memory remain separate. |
| 56–57 | Duplicate suppression, snapshot consolidation, evidence-based deactivation, zero-copy C reads | New evidence is supplied externally. No automatic truth discovery. |
| 58–60 | Candidate sequence transforms and reductions, compositional search, adaptive experiments | Fixed grammar. Equivalent signatures can hide alternatives. |
| 61–63 | Prefer short equivalent candidates, retain repeated transform chains and reuse them across tasks | Reorganization covers the representation library and active graph snapshot. |
| 64–66 | 1, 3, 5 and 10 examples per shape class, different observation formats, shared latent trajectories | Synthetic signals with engineered features. No new general self-supervised language pretraining. |
| 67–69 | Compare representations and widths on validation, replay older labels, transfer without refitting | Narrow strategy selection. No unrestricted meta-learner. |
| 70–72 | V51 mines repeated integer programs. V100 composes sequence operations. | Bounded expression depth. |
| 73–75 | Hierarchical reuse, shallow model rejection, expanded search, counterexample checks | New abstractions are compositions of supplied primitives. |
| 76–77 | Recover unknown linear causal order and coefficients from controlled interventions, use fixed exogenous residuals across paired outcomes | Fully observed acyclic additive systems, no measurement noise or hidden confounding. |
| 78–81 | Continuous synthetic response model, experiment selection, 24-step minimum-cost thermal planning, replay | Discretized scalar thermal toy. No general physical simulator. |
| 82–84 | Detect a missing class, compare input features, grow or shrink a one-hidden-layer neural classifier | Finite architecture sweep with fixed labels. |
| 85–87 | Pruning, int8 weight storage, validation and retention gates, V51 transaction rejection | Inference dequantizes to floating point. Rejected candidates never replace the chosen model. |
| 88–90 | Fourth-class acquisition using earlier samples and held-out old-class checks | One class addition, no lifelong guarantee. |
| 91–92 | Contradiction checks, historical rule replay, exposure of unreviewed rules and uncertain inputs | A human or independent verifier supplies rule verdicts. |
| 93–94 | Grayscale trace coordinates, WAV frequency tracks, optional isolated utterance templates, V51 controlled text interface | No free-form speech recognition, general vision or new language model. |
| 95–96 | Read-only Linux capacity query and local CLI for Staxr OS. Temporary file experiments reused from V51. | No privileged hooks or installation on the target laptop. |
| 97–98 | Pruned weights, adaptive probe count, width cap based on available RAM | No sparse kernel speedup claim. |
| 99–100 | Signal to graph to proof, local training, labeled-file evaluator and export | Independent external general intelligence testing remains outstanding. |

## Inspect and teach

Run each payload using the `request` subcommand. A label denotes a proposition. The rule derives its conclusion only when all distinct premises are reachable. Missing proof yields unknown. Reviews refer to the ID returned by teach. Repeated evidence identifiers for the same rule are rejected. Confidence is a ranking hint, never a proof of factual correctness. A negative verdict removes a rule in future snapshots until independently reviewed again.

```bash
python3 -m v100.runtime request '{"op":"teach","needs":["document","verified"],"head":"eligible","source":"example rubric"}'
python3 -m v100.runtime request '{"op":"infer","given":["verified","document"],"goal":"eligible"}'
python3 -m v100.runtime request '{"op":"search","text":"document rubric"}'
python3 -m v100.runtime request '{"op":"audit"}'
python3 -m v100.runtime request '{"op":"hardware"}'
python3 -m v100.runtime request '{"op":"plan","start":12,"target":22,"horizon":24}'
python3 -m v100.runtime request '{"op":"effect","A":[[0,0],[2,0]],"factual":[2,5],"force":{"0":4}}'
python3 -m v100.runtime request '{"op":"mapping","name":"b64_frame","n":101}'
```

For a review, use e.g. `{"op":"review","rule":1,"passed":false,"evidence":"failed test 9"}`. This changes future inferences. To inspect an older version pass `revision` to infer. For an acoustic observation use `{"op":"audio","file":"tone.wav"}` with 8 kHz mono PCM16. The voice command accepts a test file and two or more labeled WAV templates, e.g. `{"op":"voice","file":"sample.wav","templates":{"up":"up.wav","down":"down.wav"}}`. It compares spectral envelopes. It never executes the recognized label. Only synthetic tones were tested. For images, pass `op=image` with a nonnegative grayscale matrix in `values`. Each of eight vertical bands should contain a bright trace.

A custom sequence request accepts `op=discover`, a `pool` of distinct integer lists of length 4–64, corresponding integer `outputs`, a new list `query` and an optional `budget`. Acquisition reads labels only for chosen rows. At least two challenge rows are needed after a unique rule survives. No rule means abstention. New hypotheses from this interface are not automatically committed.

## Interpreting results

The recorded seed is 93206. The default training and selection seeds for the neural sweep stay fixed across replay. The final signal split varies with the run seed. Three representations, four widths and two pruning modes give up to 24 candidates. A candidate must improve total validation accuracy, preserve old-class validation accuracy and exceed a minimum coverage for every class. The final distance filter uses the training distribution. An abstention counts against overall coverage. An earlier confidence-only filter falsely accepted many noise samples. The final results retain that comparator.

The sequence task has 102 larger test examples. Both sources use adjacent absolute differences. The target counts distinct changes. A fresh search with sufficient depth also solves this task. Source discovery cost is separate. The simple four-shape task uses related generators across modalities and is intentionally easier than ordinary images or speech. Counterfactual results assume full access to controlled measurements. The simulator and learner use different implementations but share the structural assumptions.

For third-party evaluation, keep labels separate during training and supply new JSONL cases as in examples.jsonl. Supported tasks are series, image, audio (sample arrays), and sequence (count distinct absolute differences). The evaluator rejects duplicate inputs and reports file digest, errors and abstentions. The example file is a format check only. No external assessor or blind benchmark was used here.

`python3 -m v100.bench_graph` builds a synthetic one-million-link chain. It reports mapped array bytes and five traversal durations. This excludes construction, Python metadata, scratch queue, remaining-premise counts and proof output. No performance on an i3 is implied.
