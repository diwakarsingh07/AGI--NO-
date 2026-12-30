# JARVIS V150 (`AGI--NO-`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_Colab.ipynb)

A lean, neuro-symbolic **JARVIS** architecture built for **speed, verification, and self-expanding domains** — see [ROADMAP.md](ROADMAP.md) for the 5-phase plan and hard pass metrics.

## Run All 5 Phases on Colab & Download JSON Report (1 Click)
https://colab.research.google.com/github/diwakarsingh07/AGI--NO-/blob/main/JARVIS_Colab.ipynb

## Single Entry Point (`jarvis.py`)
```bash
python jarvis.py info
python jarvis.py test
python jarvis.py eval
python jarvis.py report --out jarvis_v150_report.json --offline
python jarvis.py report --live-brain --lora --out jarvis_v150_report.json   # Colab GPU
python jarvis.py ask "Solve 4*x - 7 = 25 for x"
python jarvis.py research "quantum error correction" --max-sources 3
python jarvis.py evolve "Convert Celsius to Fahrenheit"
```

## Active Layout
- `jarvis.py` — single CLI entry point
- `JARVIS_Colab.ipynb` — 1-click Colab runner that exports & downloads `jarvis_v150_report.json`
- `ROADMAP.md` — 5-phase engineering spec & hard pass metrics
- `v150/` — unified 5-phase benchmark & JSON report exporter
- `v149/` — specialist registry, AST-audited factory, open-domain research, sleep + LoRA consolidation, 1.5B brain adapter, autonomous dispatcher
- `v148/` — safe AST + SymPy solver, 3-path router, Wilson CI 50-item eval, curriculum trainer
- `v147/`, `v146/`, `neural/`, `v102/` — neural decoder & tokenizer dependencies
- `test_v150.py`, `test_v149.py`, `test_v148.py`, `test_v147.py` — active unit test suites
