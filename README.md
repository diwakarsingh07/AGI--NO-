# JARVIS V149 (`AGI--NO-`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_V149_Colab.ipynb)

A lean, local, neuro-symbolic **JARVIS** architecture built for **speed, verification, and self-expanding domains** — not hype.

> Legacy versions (`V4`–`V147` notebooks, older tests, and experiments) were pruned from `main` to keep this repo clean. Every prior file remains recoverable from Git history (`defeaa4`).

## Run on Colab (1 Click)
Open directly from GitHub:
https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_V149_Colab.ipynb

## Architecture
```text
Prompt
  ↓
jarvis.py → v149/dispatcher.py (Fast Reflex Dispatcher)
  ├── [1] Registered specialist?   → In-process verified Python module (ms)
  ├── [2] Math / equation?         → v148/solver.py (AST + SymPy, exact)
  ├── [3] Neural weights present?  → v147/model.py (full-text decoder + verifier)
  └── [4] Unspecific / unseen?     → v149/research.py (local docs + Wikipedia + arXiv)
                                          ↓
                                 v149/consolidate.py (Sleep Loop)
                                          ├── Logs ONLY verified traces
                                          └── Gated update via v148/train.py (should_promote)
```

## Quick Start (Local)
```bash
python jarvis.py info
python jarvis.py test
python jarvis.py eval
python jarvis.py ask "Solve 4*x - 7 = 25 for x"
python jarvis.py research "quantum error correction" --max-sources 3
python jarvis.py notes
python jarvis.py specialists
python jarvis.py consolidate --min-examples 1
```

## Active Layout
- `jarvis.py` — single CLI entry point
- `JARVIS_V149_Colab.ipynb` — direct GitHub Colab sample
- `v149/` — specialist registry, AST-audited tool factory, open-domain research, sleep consolidation, dispatcher
- `v148/` — safe AST + SymPy solver, 3-path router, Wilson CI 50-item eval, curriculum trainer
- `v147/`, `v146/`, `neural/`, `v102/` — active neural decoder & tokenizer dependencies
- `test_v149.py`, `test_v148.py`, `test_v147.py` — active test suites

## Honest Limits
- Symbolic math, specialist dispatch, research note persistence, and structural checks work **100% offline / without weights**.
- Pretrained neural weights (`weights/model.pt`) are intentionally excluded from Git (`*.pt` in `.gitignore`).
- Live per-prompt neuron rewriting is disabled by design to prevent catastrophic forgetting. Neurons are only updated via `jarvis.py consolidate` or `jarvis.py train` behind the `should_promote` regression gate.
