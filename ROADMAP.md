# JARVIS Engineering Roadmap (`AGI--NO-`)

Every phase has **one job** and a **hard pass metric** measured by `python jarvis.py report`.

| Phase | Goal | Deliverable | Hard Pass Metric |
|---|---|---|---|
| **0. Foundation** | Clean, tested base with zero clutter | `jarvis.py`, `v148/solver.py`, `v148/eval.py` | 100% unit tests + `50/50` math suite |
| **1. Tool Evolution** | 1.5B reliably writes verified Python specialists | Tagged format (`v149/brain.py`) + AST/subprocess gate (`v149/factory.py`) | `>= 8/10` benchmark tasks pass & register in `<= 3` attempts on Colab T4 |
| **2. Research & Memory** | Clean grounded answers on unseen topics | `v149/research.py` (no README noise, deduplicated sources, saved notes) | `0` irrelevant `README.md` hits, valid citations on unseen topics |
| **3. Autonomous Loop** | Unknown query -> evolve/research -> reuse in ms | `v149/dispatcher.py` (`auto_evolve` + `auto_research`) | Warm 2nd call to evolved specialist `< 5 ms` |
| **4. Sleep Consolidation** | Safe neuron/LoRA update on verified traces only | `v149/consolidate.py` (`consolidate` + `consolidate_lora` with regression gate) | Zero regression before promotion |
| **5. Benchmark & Export** | All-in-one scoreboard exported to JSON | `v150/benchmark.py` + `jarvis.py report` + `JARVIS_Colab.ipynb` | Single JSON report downloaded from Colab |
