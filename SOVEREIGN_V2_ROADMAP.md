# Sovereign V2 Roadmap — Real 3-Tier Neuro-Symbolic Intelligence

> **Honest Reset:** Phase 1–4 (`kernel_bus.exe`, `micro_swarm_c.exe`, `router.bin`, `step_verifier.py`) are **solid infrastructure**, verified on laptop. The one flaw we caught: the current `.bin` modules inside `math_engine.py` are **1-layer MLPs over a `512`-dim `blake2b` bag-of-words hash** — great for `0.66 ms/hop` routing tests, **not** capable of real multi-step symbolic reasoning.
>
> **V2 replaces the brain inside `.bin` modules with real `15–30M` (`15–30 MB` int8) causal Transformers sharing ONE permanent `~5 KB` universal symbolic tokenizer.** Zero paid cloud APIs. Runs smoothly on **`7.8 GB` RAM Windows 11 laptop** (training on **Colab T4**).

---

## Target Architecture (3 Tiers + 3 Sandboxes)

```text
Human (Hindi / Hinglish / English)
        ↕
[Level 3 · TALK SKIN]      Qwen2.5-0.5B Q4 (~350 MB RAM, zero API) — translate & explain
        ↕
[Level 1 · SPINAL CORD]    MicroSwarm 10,000 × 200-param int8 (2 MB, 7.2 µs) — instant reflex
        ↕  (hard / unseen task escalates)
[Level 2 · CORTEX]         1 Frozen Universal Symbolic Tokenizer (~5 KB, byte fallback)
                           + Plug-in int8 Specialist Transformers (15–30 MB each, 0% forgetting)
                           ├── mod_001_math.bin     (algebra, calculus, discrete, geometry)
                           ├── mod_002_physics.bin  (mechanics, EM, thermo, quantum)
                           ├── mod_003_chem.bin     (stoichiometry, kinetics, orbitals)
                           ├── mod_004_astro.bin    (orbits, relativity, stellar)
                           └── mod_00X_future.bin   (any future domain, zero retrain of old mods)
        ↕
[3-LAYER TRUTH SANDBOX]
  1. Code Sandbox     : AST safety audit + safe SymPy + gcc -Wall -Werror  [DONE]
  2. Math Verifier    : SymPy step-by-step lhs=rhs + backtrack_deadend logs [DONE]
  3. Domain Simulator : Plug-in physics/chem verifiers (RDKit / PySCF / laws) [V2.4]
```

### Hard Constraints (Never Violate)
- **Zero paid/cloud APIs** in Sovereign runtime.
- **No fake benchmarks:** Every Transformer eval MUST run on **unseen held-out test problems** generated with a separate seed/template split.
- **Laptop budget:** Active RAM `< 500 MB` (1 specialist `15–30 MB` mapped at a time; Talk Skin `~350 MB` optional).
- **One tokenizer forever:** Never train a separate encoder for Physics, Chemistry, or Astrophysics. Byte/character fallback handles unseen symbols (e.g., `Z=120`, `Ubn`).
- **License hygiene:** Never copy unlicensed repo files (e.g., `panpanc/math-skills` has `license: None` — workflow ideas only).

---

## Completed Foundation (Verified on Laptop & Colab)

- [x] **C Executive Kernel (`kernel_bus.exe`)** — zero-copy `MapViewOfFile`, `0.66 ms/hop`, `nonfinite=0`, entropy Sys1/Sys2 arbitration + fixed-point halt (`9511e77`, `e81dfed`).
- [x] **MicroSwarm 10K (`micro_swarm_c.exe`)** — `10,000 × 200`-param int8 (`2 MB`), **`7.2 µs/query`** (`~139k q/s`), 2-level k-means router (`32.47×` scan reduction), `math 99.92%`, `conversions 100%`, `physics 93.68%`, `logic XOR 30.44%` (`2e74a70`).
- [x] **Real Skills Harvester** — `278` verified skills from `D:\AGI_V1\raw_data` + `SymPy` + `gcc` C11 (`dedd443`).
- [x] **Code + Math Sandboxes** — `v148/solver.py`, `v151/codeact.py`, `sovereign/step_verifier.py` (`b140e49`).
- [x] **4-module Math Router Skeleton** — `mod_001a..d` DAG ordering, zero-forgetting check (`0.0` drift), `4/4` live route (`b140e49`).

---

## V2 Execution Phases

### Phase V2.0 · Universal Symbolic Tokenizer (`~5 KB`, Frozen Forever)
**Goal:** Replace the lossy `512`-dim `blake2b` bag-of-words hash with an exact, lossless, order-preserving tokenizer shared by all current & future scientific domains.

- **Deliverable:** `sovereign/symbolic_tokenizer.py`
  - Reserved tokens: `<PAD> <BOS> <EOS> <SEP> <STEP> <CHECK> <OK> <BACKTRACK> <FAIL> <ANS>`
  - Atomic math/science operators & functions (`+ - * / ** = -> diff integrate limit Matrix sqrt sin cos tan exp log pi E I oo ...`)
  - Units & element/constant tokens (`kg m s N J W eV mol K G hbar c H He Li ...`)
  - **Full byte fallback (`<0x00>..<0xFF>`)** so *any* unseen symbol, number, variable, or future element (`Z=120 Ubn`) round-trips **100% losslessly**.
- **Pass Metric:** `100.0%` exact string round-trip (`decode(encode(s)) == s`) across math, physics, chem, astro, code, and random unseen symbols. Runs in `< 1 ms` per equation.

---

### Phase V2.1 · Large-Scale Verified Symbolic Data Factory (`50k–200k` Derivations)
**Goal:** Replace the tiny `80`-example demo with a scalable, **100% `SymPy`-verified** multi-step generator (+ real problems extracted from `D:\AGI_V1\raw_data\class_10_math_std_41pages.txt`).

- **Deliverable:** `sovereign/math_data_gen.py`
  - Strict train / held-out **OOD test split** (separate random seeds + unseen coefficient ranges / deeper nesting).
  - Step-by-step traces formatted with `<STEP>` and `<BACKTRACK>` tokens (inspired by workflow structure, written 100% clean-room).
  - Covers all 4 branches:
    1. **Algebra:** expand, factor, linear/quadratic/system solve, inequalities, 2×2/3×3 determinants & eigenvalues, series sums
    2. **Calculus:** limits, product/chain/quotient derivatives, basic & by-parts integrals, simple ODEs
    3. **Discrete:** primes, factorials, gcd/lcm, binomial/combinatorics, modular arithmetic
    4. **Geometry/Trig:** Pythagorean, dot/cross product, distances, trig identities, conics
  - Every trace passes `sovereign/step_verifier.py` before being written to `jsonl`.
- **Pass Metric:** `100%` of emitted derivations pass `step_verifier.py`; laptop MVP mode generates `2,000` verified traces in `< 30s`; Colab mode generates `100,000+` verified traces.

---

### Phase V2.2 · Real Specialist Transformer (`mod_001_math.bin`, `15–30 MB` int8)
**Goal:** Build a real causal Decoder-only Transformer (RoPE + RMSNorm + SwiGLU + tied embeddings, cross-entropy next-token loss) — **NOT** a 1-layer MLP — small enough to live comfortably on an `8 GB` laptop.

- **Deliverables:**
  - `sovereign/symbolic_transformer.py` (laptop MVP preset `~1 MB` for smoke tests + **`15M` (`~15 MB` int8)** and **`30M` (`~30 MB` int8)** Colab presets)
  - `SYMBOLIC_MATH_Colab.ipynb` (1-click T4 training + int8 export + **unseen held-out benchmark** + zip download)
  - `test_symbolic_v2.py`
- **Pass Metrics (STRICTLY on unseen held-out test set):**
  - Laptop MVP (`~1 MB`, `2k` samples): loss drops cleanly, generates syntactically valid `<STEP> ... <ANS>` traces verified by `SymPy`.
  - Colab `15M` (`~15 MB` int8, `100k` samples): **`>= 75%` exact-match on unseen held-out math** (post-`SymPy` step-verified + 1-retry backtrack), `< 30 MB` active RAM on laptop CPU, **0%** regression on `MicroSwarm` / `kernel_bus`.

---

### Phase V2.3 · Reflex-to-Cortex Router + Distillation Loop
**Goal:** Connect all 3 intelligence tiers so easy queries finish in `7.2 µs` while hard unseen queries automatically escalate to `mod_001_math.bin` + `SymPy`.

- **Deliverable:** `sovereign/unified_runtime.py`
  1. Incoming query → check **Level 1 `MicroSwarm` (`7.2 µs`)** + confidence gate.
  2. If low confidence or multi-step → load **Level 2 `mod_001_math.bin` (`15–30 MB`)** + run up to `3` propose/verify/backtrack attempts through `step_verifier.py`.
  3. **Verify-then-Distill:** Repeated verified formulas get distilled back into `real_skills.jsonl` / `MicroSwarm` for instant future recall.
- **Pass Metric:** Cold unseen problem solved & verified via Cortex; repeated known formula answered in `< 1 ms` via Reflex.

---

### Phase V2.4 · Domain Expansion & Plug-in Verifiers (Zero Forgetting)
**Goal:** Prove true modularity — add **Physics (`mod_002_physics.bin`)** and **Chemistry (`mod_003_chem.bin`)** on top of the **EXACT SAME frozen `5 KB` tokenizer**, with **0.0%** change to `mod_001_math.bin`.

- **Deliverables:**
  - `sovereign/verifiers/physics_verifier.py` (dimensional analysis via `SymPy` units, energy/momentum/charge conservation, SEMF / decay Q-value checks)
  - `sovereign/verifiers/chem_verifier.py` (atom & charge balance, stoichiometry, optional `RDKit` validity)
  - Train `mod_002_physics.bin` (`15 MB`) & `mod_003_chem.bin` (`15 MB`) on Colab T4
- **Pass Metric:** **0.00% drift** on `mod_001_math.bin` eval after adding Physics + Chemistry; dimensional/balance violations caught `100%` of the time.

---

### Phase V2.5 · Local Talk Skin (Bottleneck #5 — Zero API)
**Goal:** Natural Hindi/Hinglish/English conversation + word-problem translation into clean symbolic queries on your laptop.

- **Deliverable:** Upgrade `sovereign/skin.py` with local **`Qwen2.5-0.5B-Instruct Q4`** (`~350 MB` RAM, offline `llama.cpp` / GGUF or ONNX — zero cloud API). Optional TTS voice layer later.
- **Pass Metric:** `"Ram ne 3x + 5 = 20 likha, x kya hai?"` → Talk Skin extracts `solve 3*x + 5 = 20` → Cortex/SymPy returns verified `x = 5` → Talk Skin explains cleanly in Hinglish. Peak laptop RAM stays `< 600 MB`.

---

### Phase V2.6 · Continual Sleep Consolidation & Curiosity Loop
**Goal:** Safe, unattended overnight improvement without catastrophic forgetting.

- **Deliverable:** Scheduled/manual `sleep` runner that reads verified episodes + `backtrack_deadend` failures from SQLite, fine-tunes a small LoRA / checkpoint candidate, runs the **held-out regression gate** (`should_promote`), and keeps the update **only** if accuracy strictly holds or improves.
- **Pass Metric:** `0` regressions allowed; full audit log of every promoted/rejected update.

---

## Immediate Next Step
Start **V2.0 + V2.1 + V2.2 (MVP)** in one clean build:
1. `sovereign/symbolic_tokenizer.py` (`~5 KB` universal tokenizer, byte fallback, `100%` round-trip test)
2. `sovereign/math_data_gen.py` (strict train/OOD-test `SymPy`-verified step-by-step generator)
3. `sovereign/symbolic_transformer.py` (real causal Decoder Transformer, `~1 MB` laptop MVP + `15M`/`30M` Colab presets)
4. `SYMBOLIC_MATH_Colab.ipynb` (1-click T4 trainer + unseen eval + download)
5. `test_symbolic_v2.py` (verify locally, push to `main`)
