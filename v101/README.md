# JARVIS V101 • local learning and reliability

[Open the CPU notebook](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_V101.ipynb) · [Reproduction data](reference.json) · [Sample facts](sample.json)

V101 adds an offline question interface, source correction, graph rule discovery, active experiments and a small signal model with validation and rollback. The generality of the 33M transformer remains untested here. This release trains a separate signal classifier and a question classifier. All experiments below run without external inference services.

## Start

Use Linux with Python 3.11+, NumPy and a C11 compiler named `cc`. On Arch, install `python`, `python-numpy` and `gcc`. In a checkout you can replace `python3 -m v101.runtime` with `python3 agi_engine.py v101`. Use the module command in the notebook ZIP.

```bash
python3 -m unittest test_v101
python3 -m v101.runtime demo
python3 -m v101.runtime ask "Where is Mira's school located?"
python3 -m v101.runtime investigate
python3 -m v101.runtime request '{"op":"predict","task":"variety","values":[2,5,2,5]}'
python3 -m v101.runtime improve
python3 -m v101.runtime request '{"op":"observe","values":[5,7,9,11,13,15,17,19]}'
python3 -m v101.runtime evaluate > results101.json
python3 -m v101.runtime chat
```

The fictional demo distinguishes Mira's home in Gaya from her school in Patna. It supplies four other students with explicit school-city labels. The system infers the missing city via two edges and marks the answer as a prediction. Direct answers also expose their source. Unsupported questions can return matching excerpts without asserting them as answers.

Use a separate directory for private data, e.g. `python3 -m v101.runtime --root ~/.local/share/jarvis101 chat`. The CLI takes an exclusive lock. In Python, use one Agent writer per directory. The source ledger and previous revisions are plaintext. Retraction removes a source from active use but preserves its history. Only open trusted run directories because they contain a locally compiled native library. The notebook exports only its own demonstration workspace, without the compiled library.

## Teach, correct and verify

In chat, try these lines individually. A source name identifies one complete record. Reusing that name replaces the record. Independent conflicting sources block a single-valued answer.

```text
/tell office Nila works for Orion
Who employs Nila?
/tell office Nila works for Nova
Who employs Nila?
/audit
/quit
```

After running the demo, a new wording can be taught through worked answers. Each answer needs a supporting graph path. The classifier adds a question when three distinct subjects share a unique explanatory path. Changing the facts can invalidate that lesson.

```text
/feedback examples Which institution educates Avi? | Campus A
/feedback examples Which institution educates Bina? | Campus B
/feedback examples Which institution educates Chris? | Campus C
Which institution educates Mira?
```

For general imports use `learn SOURCE FILE.json` with a record like [sample.json](sample.json). A facts row is a subject, a lowercase relation ID and a value. A questions row binds a single subject placeholder to a path. A tasks entry maps a name to 5–128 distinct pairs of an integer list and its measured integer result. Explicit labels are all checked. Imported notes and local text files support BM25 passage retrieval. Python files are indexed by syntax tree without running them.

```bash
python3 -m v101.runtime read core v101/agent.py
python3 -m v101.runtime ask "In which file is Agent defined?"
python3 -m v101.runtime request '{"op":"query","subject":"Mira","path":["studies","city"]}'
python3 -m v101.runtime request '{"op":"retract","source":"core"}'
python3 -m v101.runtime request '{"op":"restore","source":"fictional","revision":1}'
python3 -m v101.runtime audit
```

Restore applies one source's state from the requested revision. Choose a revision where that source existed. The signal update saves one backup when it promotes a model. Use `revert-model` to restore that backup. The default workspace is `local101/`. There is no background execution or privileged OS control.

## Replayed results and controls

These are internal experiments. V101 used the original V100 cases for debugging. The `final` split in the JSON used a new seed after temperature calibration was added. It still shares the same generator. In the neural report, `raw` counts correct labels before filtering. `correct`, `wrong` and `abstained` partition every row after filtering. For negative controls the wrong count is the number of false accepts.

| Original V100 cases | V100 | V101 |
|---|---:|---:|
| Gaussian noise, score ≥ 0.8 | 71/400 | 22/400 |
| Gaussian noise, accepted | 9/400 | 0/400 |
| Permuted signals, accepted as valid | 49/2,000 | 45/2,000 |
| Added noise SD 3, correct / wrong / withheld | 779 / 0 / 1,221 | 913 / 0 / 1,087 |
| Added noise SD 4, correct / wrong / withheld | 483 / 0 / 1,517 | 596 / 0 / 1,404 |
| Old labels before filtering, series / images / tones, each out of 300 | 300 / 299 / 299 | 300 / 300 / 300 |
| Clean cases answered correctly, all three formats | 1,135/1,200 | 1,132/1,200 |

On the final split the model accepted 0/2,000 Gaussian noise samples and 34/2,000 shuffled inputs. At SD 4 it answered 573/2,000 correctly, abstaining on 1,427. A separate split (`extra`) produced one wrong accepted answer at SD 4. Rejecting all unfamiliar inputs and perfect retention remain unsolved.

The classifier learns from replayed series, image traces, tones and noisy variants. It compares 144 combinations of features, width, temperature and support thresholds. Validation checks include original-item losses, coverage and errors per modality, pure noise, shuffled rows, and each noise level. Promotion requires a gain on noisy cases. Absolute scale and a four-class Gaussian mixture are additional checks for numeric inputs. They assume the synthetic sensor's scale. Rescaled real signals can be rejected. Images and tones still use shape support alone. The tests cover four shapes and do not establish speech or general vision ability.

## Cold start

* V101 searches for inputs that distinguish competing programs. It can increase the depth and requires three extra observations for an active survivor. Across ten seeds V101 and V100's deeper search each got 1,020/1,020. V101 requested 63 labels versus 48 for V100 deep. The shallow baseline had 73 correct, 131 wrong and 816 abstentions. V101 resolves seed 120000 by testing signed changes against absolute changes. The larger search and label budget matter.
* On the separate 22-task integer benchmark V100 typically solved one task cold and 15 with prior concepts. The V101 solver shares a two-step forward index and works backwards from outputs through injective operations. It spent 9,814 vector operations under the 40,000 cap, solved 21 tasks without a learned library and got 1,344/1,344 attempted rows correct. It withheld the 64 compression rows. Attempts count forward transforms, inverse attempts and accepted-path checking work, not elapsed time. The V100 depth-four search also solved 21 under a larger budget. See [integer.py](integer.py) for the fit and check positions used by the `induce-integer` request.
* Novel programs use supplied primitives. Independent experiment labels come from local simulators or the caller. Repeated transform chains become reusable when two reductions support them. Finite checks cannot guarantee the inferred law on every input.

## Graph and language limits

```bash
python3 -m v101.runtime audit-graph run/journal.jsonl --given signal:rising source:series
```

This read-only diagnostic accepts a V100 journal. Its revision-eight example has eight active nodes and six unreviewed rules (1, 2, 5, 6, 7, 8). Rule 3 was retracted by event 4. With the two givens, the C traversal and an independent Python closure both derive trend:up, signal:classified and review:trend. The three alternative shapes are absent input observations. The audit never fabricates evidence or automatically marks these rules reviewed.

V101 learns functional paths up to three edges, proposes questions when competing paths disagree and rebuilds predictions from active sources after a change. Learned shortcuts require three distinct roots and at least one check root. The C engine checks the observed premises. Logical reachability cannot establish that a learned shortcut is always true.

The small kernel classifier reached 15/20 correct with five abstentions and no false answers on 12 negative prompts in the English/Hinglish development set. Three demonstrations taught one missed phrasing, which transferred to a new subject after restart. The code index answered 10/10 file-location questions. Three synthetic domains scored 60/60 in total, each with four labeled examples, one supplied question pattern and the same underlying structure. This measures reuse of the discovery algorithm with new relation names. Broad language understanding and unrestricted concept invention remain unverified.
