# JARVIS V151 (`AGI--NO-`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_Colab.ipynb)

A lean, **4-Pillar Neuro-Symbolic JARVIS** built for **low-spec laptops + 1.5B Colab GPUs**.

## The 4 Pillars
1. **Persistent World Memory (`v151/memory.py`)** — SQLite + subword semantic & graph memory (`< 10 MB RAM`), feeds verified traces to sleep consolidation.
2. **Universal Code-Act Sandbox (`v151/codeact.py`)** — AST-audited Python subprocess that writes, runs, reads `stderr`, and self-repairs code for any unseen problem.
3. **Active Laptop & Web Agency (`v151/agency.py`, `v149/research.py`)** — zero-bloat OS health (CPU/RAM/disk), safe file inspection, Wikipedia + arXiv research.
4. **Sleep Self-Improvement (`v149/consolidate.py`)** — Colab T4 LoRA consolidation (`NLL 4.48 -> 3.87`) gated against regressions.

## Quick Start (Low-Spec Laptop)
```bash
python jarvis.py live                  # Interactive shell (< 50 MB RAM offline)
python jarvis.py health                # Laptop OS / CPU / RAM / Disk
python jarvis.py memory                # WorldMemory stats (or pass a query)
python jarvis.py ask "Solve 4*x - 7 = 25 for x"
python jarvis.py test                  # Run all V147-V151 unit tests
```

## Run All Colab Benchmarks & Download JSON Report
https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_Colab.ipynb
```bash
python jarvis.py report --live-brain --lora --out jarvis_v150_report.json
```
