# JARVIS V147 · Full-text pilot

The experimental pilot checkpoint is separate from this repository. For a fresh start, [train on Colab](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_V147_Train.ipynb) with INITIAL blank. Extract weights/model.pt from the exported ZIP into the repository root, retaining the weights directory. The unit tests use a seeded untrained model if the default file is absent. Inference needs the full checkpoint. Keep V146 for comparisons. Run commands from the extracted folder with Python 3.12 and PyTorch 2.8, the versions used for the CPU checks. Inference runs offline. Data import also needs pyarrow and requests.

```bash
python -m unittest -v test_v147
python -m v147.model "K before M. M before R. Is K before R?"
python -m v147.model --math "A box holds three pens. What do four boxes hold?" --limit 256
```

The last command demonstrates the interface. The pilot has yet to learn reliable arithmetic. Consult the stop reason. Only eos means generation finished normally. Do not treat model text as a command for STAXR OS. No OS action or external inference service is connected.

## What changed

Nine decoder layers now receive the full token sequence. A known relation question also receives a learned evidence token after the question. The previous reader sees only the question. Prompt attention from evidence and generated positions receives a finite bias of −ln(prompt length) − 2 to preserve the old evidence signal. Response positions start at zero at that token. Other questions use ordinary causal attention. The reader remains specialized. General questions get no relation evidence. The 33,655,889 parameters preserve V146 tensor shapes. A fresh key/value cache serves each request. Use the V147 interface even when loading an older checkpoint.

The default math transform preserves the worked answer verbatim, including calculator annotations and the final #### line. The old 192-position experiment explicitly opts into final-only targets for reproducibility. Use v147.train for the new objective. It masks prompt and padding loss, supervises every answer token and EOS, and checks context limits. The tokenizer is unchanged. Training uses 1,024 positions and inference allows 2,048. Prose windows reuse one boundary token as context and predict each target once. Oversize QA records are counted and skipped whole.

## CPU results

The pilot starts with the original V146 full weights and takes 24 AdamW steps at 0.00001 with one example per update. The nine family mean loss fell from 8.55 to 6.66. The math mean fell from 10.67 to 8.89. Each family used only two validation examples for loss. These numbers measure next-token prediction with previous answer tokens supplied.

| Independent generation check | Starting weights | Pilot |
|---|---:|---:|
| Supported relation wording | 64/64 | 64/64 |
| Recombined or new wording | 4/8 | 3/8 |
| GSM8K validation, correctly formatted final number and EOS | 0/4 | 0/4 |

These checks use the same V147 interface before and after. The math completions had no parseable final line. The small wording regression is a reason to retain the original checkpoint. Renaming K, M, R to X, Y, Z kept the reader state identical and changed the maximum absolute next-token logit by 0.0403 after training. This verifies a live text path. It does not establish useful understanding. Nine unit checks cover causal independence, teacher forcing, gradients, the cache, input limits, token conservation, group assignment, text influence and worked targets.

## Data selection

Rows are the first 512 training records on each pinned source, except all 7,473 GSM8K train records. This is a length audit, with possible ordering bias. Fit means one complete formatted example before windowing. Median is the lower median. Each link opens the source at the audited revision. License fields reproduce source metadata. Review underlying content terms before redistribution.

| Source | Median positions | Fit at 1,024 | Batch probability | Metadata |
|---|---:|---:|---:|---|
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) | 353 | 512/512 | 20% | cdla-sharing-1.0 |
| [Cosmopedia v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/tree/3ba9d605774198c5868892d7a8deda78031a781f) | 1522 | 51/512 | 10% | odc-by |
| [FineWeb-Edu 10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9) | 1392 | 179/512 | 15% | odc-by |
| [FineMath 4+](https://huggingface.co/datasets/HuggingFaceTB/finemath/tree/e92b25a616738fe95dc186b64dfb19f9c8525594) | 1852 | 117/512 | 0% | odc-by |
| [GSM8K main](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) | 307 | 7473/7473 | 20% | mit |
| [ARC Easy](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453) | 116 | 512/512 | 5% | cc-by-sa-4.0 |
| [SciQ](https://huggingface.co/datasets/allenai/sciq/tree/2c94ad3e1aafab77146f384e23536f97a4849815) | 206 | 493/512 | 0% | cc-by-nc-3.0 |
| [SQuAD](https://huggingface.co/datasets/rajpurkar/squad/tree/7b6d24c440a36b6815f21b70d25016731768db1f) | 556 | 485/512 | 5% | cc-by-sa-4.0 |
| [Smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk/tree/f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc) | 696 | 441/512 | 5% | apache-2.0 |
| [BoolQ](https://huggingface.co/datasets/google/boolq/tree/35b264d03638db9f4ce671b711558bf7ff0f80d5) | 327 | 509/512 | 0% | cc-by-sa-3.0 |
| [ROPES](https://huggingface.co/datasets/allenai/ropes/tree/d59f1e2ee2b423d7c6ba71edd47fceb4158b07dd) | 522 | 502/512 | 10% | cc-by-4.0 |
| [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa/tree/388097ea7776314e93a529163e0fea805b8a6454) | 112 | 512/512 | 0% | unknown |

The remaining 10% of batches rehearse generated relation questions. These are starting probabilities for experiments. Each step samples one source. The CPU pilot happened to draw zero dialogue batches. See train.targets for actual supervised token counts. No raw public dataset is included.

- TinyStories supplies short prose. FineWeb-Edu and Cosmopedia add explanatory text. Use windows for long documents.
- GSM8K provides full arithmetic examples. The old numeric-only target contained 13,165 tokens across the train split. The complete solutions contain 1,299,544 before EOS. A 192-position budget fits only 504 of these complete pairs. The longest requires 984.
- ROPES applies a passage to a new situation. SQuAD targets evidence extraction. ARC Easy predicts answer text from the choices. Smol-smoltalk uses the first assistant reply.
- FineMath is long. BoolQ adds more binary answers, a low priority given the previous answer collapse. SciQ has a noncommercial metadata tag. OpenBookQA had an unknown license field. These four sources are audit-only.

The new loader splits by normalized question or passage hash before windowing, removes exact normalized repeats, and leaves about 10% of groups for validation. GSM8K splits into 6,718 training and 755 validation items. The runner downloads training data only. Web overlap, prior checkpoint exposure and near-duplicates remain possible. A serious training comparison should use multiple seeds, much larger validation groups and untouched final tests. The notebook default is a 500-step GPU pilot. It selects by macro-average validation loss with a familiar relation first-token check. Its checkpoint can still regress on other tasks. Evaluate generated answers before replacing any existing model.

## Reproduce

For a short run using the original full V146 model, execute the following from the extracted folder. Replace the initial path with your V146 file. The bundled checkpoint is the output of this run. The notebook can also start without a checkpoint, which warms up a fresh decoder and yields different numbers.

```python
import json, torch
from v147.data import MIX, fetch, audit
from v147.train import run
from v147.check import check
from v147.model import load
torch.set_num_threads(2)
def read(k,n):
    return fetch(k,n,'cache')
counts = {k:7473 if k=='gsm' else 512 for k in MIX if k!='relation'}
start = 'V146/weights/model.pt'
report = run(start,'new_experiment',read,counts,steps=24,batch_size=1,interval=12,nval=2,lr=1e-5)
print(check('new_experiment/best.pt' if report['best_step'] else start,read('gsm',7473)))
_,tok = load(start)
print(json.dumps(audit(tok,read),indent=2))
```

The audit command also retrieves the four optional sources. The notebook skips them. Full source revisions, target counts, rejected pairs, hashes and per-family measurements are in JARVIS_V147_Results.json.
