# JARVIS V148 · Unified Neuro-Symbolic Runtime, Curriculum Trainer & Grounded Eval

V148 keeps **full backward compatibility** with V146/V147 checkpoints and unit tests while directly addressing the six concrete bottlenecks identified in the V147 review.

## What Was Fixed (Honest Summary)

| V147 Bottleneck | V148 Fix | File |
|---|---|---|
| Math generation `0/4` (no `####`, no EOS) | Safe deterministic **AST + SymPy solver** and `<<expr=val>>` step verifier (no `eval`/`exec`). Handles arithmetic, percentages, and linear/polynomial equations cleanly with `#### <answer>` + `eos`. | `v148/solver.py` |
| Novel wording regression (`4/8 → 3/8`) | Checkpoint promotion gate (`should_promote`) **blocks promotion** if EITHER familiar relation accuracy OR novel/recombined wording drops below baseline. | `v148/train.py` |
| Specialized relation shortcut only | Unified **3-path router** (`symbolic_math`, `relation`, `general`) returning structured metadata (`route`, `answer`, `verified`, `stop`, `reader`, `tool_calls`, `steps_fixed`). | `v148/runtime.py` |
| Tiny validation sample (`n=2` / `n=4`) | **Wilson 95% confidence intervals**, SEM, `MIN_VAL_PER_FAMILY=16`, and a deterministic **50-item offline math benchmark** (`arithmetic`, `percentage`, `equation`). | `v148/eval.py` |
| 33.6M compute/data gap (flat `1e-5` LR) | **3-stage curriculum** (`foundation` → `reasoning` → `general`), linear warmup + cosine decay (`3e-4` default GPU LR), gradient accumulation, and symbolic math offload. | `v148/train.py` |
| Version sprawl (20+ notebooks, no single entry point) | Single clean root CLI **`jarvis.py`** (`ask`, `eval`, `train`, `test`, `info`). Legacy V4–V147 files stay intact for reproducibility. | `jarvis.py` |

> **Honest limit:** `v148/solver.py` solves deterministic arithmetic, percentages, and symbolic equations accurately offline. Open-ended word problems (like unseen GSM8K stories) still require a trained neural checkpoint (`weights/model.pt`, untracked via `.gitignore`) run through a multi-hundred/thousand step GPU curriculum with `jarvis.py train`.

## Quick Start

```bash
# Inspect version, entry point, and weights status
python jarvis.py info

# Run both V148 and V147 unit test suites
python jarvis.py test

# Run the offline 50-item grounded eval (with Wilson 95% CIs)
python jarvis.py eval

# Ask a question through the unified neuro-symbolic router
python jarvis.py ask "Solve 3*x + 5 = 20 for x"
python jarvis.py ask "What is 25% of 240?"
python jarvis.py ask "K before M. M before R. Is K before R?"

# Curriculum-staged GPU training (Colab / CUDA)
python jarvis.py train --stage foundation --initial weights/model.pt --out runs/v148_s1 --steps 500
python jarvis.py train --stage reasoning  --initial runs/v148_s1/best.pt --out runs/v148_s2 --steps 500
python jarvis.py train --stage general    --initial runs/v148_s2/best.pt --out runs/v148_s3 --steps 500
```

## Legacy Repo Map (Preserved Intact)

- **Active entry point:** `jarvis.py` → `v148/` (`solver.py`, `runtime.py`, `eval.py`, `train.py`)
- **Full-text neural base:** `v147/` + `JARVIS_V147_Guide.md` + `JARVIS_V147_Train.ipynb`
- **Relation reader & vocab base:** `v146/`
- **Earlier research milestones:** `v100/`, `v101/`, `v102/`, `cognition/`, `learning/`, `memory/`, `neural/`, and `JARVIS_V4.ipynb`–`JARVIS_V101.ipynb`
- **Weights:** `weights/model.pt` is intentionally excluded from Git (`*.pt` in `.gitignore`).
