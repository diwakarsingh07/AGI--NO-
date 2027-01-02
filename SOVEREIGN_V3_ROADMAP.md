# Sovereign V3 Master Roadmap — 16-Specialist Scientific OS

> **Proven Baseline (`2027-01-02`, live on Windows 11 laptop CPU, ZERO GPU, ZERO API):**
> - **Frozen Universal Tokenizer:** `101 bytes`, `412` tokens, hash **`d68431898786f9c7`** (`8/8` lossless round-trip across math, physics, chem, `Z=120 Ubn`, C code, Hinglish/emoji).
> - **`mod_001_math_v2.bin` (`14.653 MB` int8):** **`36/40 (90.0%)`** unseen OOD (`geometry 100%`, `calculus 90%`, `discrete 90%`, `algebra 80%`, `gcd(1071, 462)=21`, **`355 ms/q`**).
> - **`mod_002_physics.bin` (`14.653 MB` int8):** **`36/36 (100.0%)`** unseen ID (`61.1%` pure neural `<=1%` tol, **`286 ms/q`**).
> - **`MicroSwarm 10K` (`2.0 MB` int8):** **`7.2 µs/q`** (`139k q/s`) instant spinal reflex.
>
> **V3 Goal:** Stop going 1-by-1. Scale straight to a **16-Specialist Sovereign Scientific OS (`~240–270 MB` total SSD, `~30–60 MB` active RAM)** trained in **batched Colab T4 sessions** — with every specialist **powerful** (3–4 digit OOD-safe ranges, multi-step symbolic plans, strict fidelity guards, deterministic domain sandboxes, and `0.00%` cross-module forgetting).

---

## Global Power Standards (Every V3 Specialist Must Pass)

1. **Same Frozen Tokenizer (`d68431898786f9c7`):** Zero new encoders. Every `.bin` checks `tokenizer_hash` on load.
2. **Digit-Scale OOD Training:** Every generator mixes `1`, `2`, `3`, and `4`-digit/scientific-notation numbers so unseen larger inputs stop dropping digits (lesson from `gcd(1071, 462)` and `m=138`).
3. **Pure Symbolic `lhs` Plans:** Never force mental arithmetic into `lhs`; emit exact executable symbolic/verifier calls.
4. **Input-Number Fidelity Guard:** Runtime rejects any hallucinated/mutated prompt digit before stamping `verified=True`.
5. **Honest Dual Eval Gate:** Every Colab batch reports **BOTH** `unseen_id_eval` (400 zero-overlap) **AND** `unseen_ood_eval` (400 shifted bigger numbers) — target **`>= 85%` unified verified** on unseen ID and **`>= 75%` unified** on shifted OOD.
6. **Batch Training Rule:** One Master Colab notebook (`SOVEREIGN_V3_BATCH_Colab.ipynb`) trains **an entire cluster (3–4 modules) back-to-back** and saves each `.bin` + `eval_report.json` as it completes.

---

## The 16 Specialists (5 Clusters · `~240 MB` Total SSD)

### Cluster A · Pure Math & Formal Proof (4 modules · `~60 MB`)
| Module | Size | Core Capabilities | Deterministic Sandbox | Status |
|---|---|---|---|---|
| `mod_001_math_core.bin` | `14.7 MB` | Expand, factor, linear/quad solve, 2×2 det, diff, int, limit, gcd/lcm, binomial, factorial, mod_pow, dist, dot, area | `SymPy` + Fidelity Guard | ✅ LIVE (`90%` OOD) |
| `mod_002_math_adv.bin` | `~15 MB` | 3×3 det, eigenvalues, matrix inv, ODEs (1st/2nd order), partial derivs, probability/Bayes, normal/binomial stats, Taylor series | `SymPy` (`Matrix`/`dsolve`/`stats`) | ⬜ Wave 1 |
| `mod_003_logic_sat.bin` | `~15 MB` | Truth tables, CNF/DNF, De Morgan, Boolean simplification, tautology/SAT checks, quantifier patterns | `SymPy.logic` + SAT solver | ⬜ Wave 1 |
| `mod_004_lean_proof.bin` | `~15 MB` | Structured tactic sequences (`simp`, `ring`, `linarith`, `omega`, `induction`) & algebraic proof steps | `Lean 4` plug-in / `SymPy` proof check | ⬜ Wave 3 |

### Cluster B · Physics & Space Engineering (3 modules · `~45 MB`)
| Module | Size | Core Capabilities | Deterministic Sandbox | Status |
|---|---|---|---|---|
| `mod_005_physics_core.bin` | `14.7 MB` | Force, KE, PE, momentum, work, Ohm, escape velocity, orbital period, nuclear SEMF *(V3 retrain adds 3-digit OOD!)* | SI `Rational` dims + SEMF | ✅ LIVE (`100%` ID) |
| `mod_006_physics_modern.bin` | `~15 MB` | Maxwell/Lorentz, Snell/optics, Carnot/thermo/entropy, de Broglie, photon energy, Bohr levels, Lorentz factor / time dilation | SI dims + CODATA evaluator | ⬜ Wave 1 |
| `mod_007_space_astro.bin` | `~15 MB` | Kepler 3rd law, Tsiolkovsky delta-V, Hohmann transfer, vis-viva, Schwarzschild radius, Stefan-Boltzmann luminosity, Doppler redshift | SI dims + orbital conservation | ⬜ Wave 1 |

### Cluster C · Chemistry, Biology & Materials (3 modules · `~45 MB`)
| Module | Size | Core Capabilities | Deterministic Sandbox | Status |
|---|---|---|---|---|
| `mod_008_chem.bin` | `~15 MB` | Equation balancing, molar mass, stoichiometry, limiting reagent, `PV=nRT`, pH/pOH, Nernst, Arrhenius rate, Gibbs `dG = dH - T*dS` | Atom/charge balance + thermo check | ⬜ Wave 2 |
| `mod_009_bio.bin` | `~15 MB` | DNA/RNA complement & transcription, codon→amino acid translation, Hardy-Weinberg, Michaelis-Menten, logistic population growth, Punnett ratios | Exact sequence/codon table + mass balance | ⬜ Wave 2 |
| `mod_010_materials_nuc.bin` | `~15 MB` | Nuclear Q-value, half-life/decay chains, SEMF superheavy scan (`Z=114..126`), Young's modulus, thermal expansion, Bragg diffraction | `(Z, A)` conservation + unit check | ⬜ Wave 2 |

### Cluster D · Computing, Electronics, Code & 3D (4 modules · `~60–75 MB`)
| Module | Size | Core Capabilities | Deterministic Sandbox | Status |
|---|---|---|---|---|
| `mod_011_cs_theory.bin` | `~15 MB` | Binary/hex/octal/two's-comp, CIDR subnetting, Big-O recurrences (Master theorem), Dijkstra/BFS/MST small graphs, entropy/Huffman | Exact Python/bit/graph verifier | ⬜ Wave 2 |
| `mod_012_electronics.bin` | `~15 MB` | Series/parallel R/C/L, voltage/current divider, Kirchhoff, RC/RL time constant, RLC resonance, op-amp gain, dB/SNR, Nyquist | SI dims + complex impedance check | ⬜ Wave 2 |
| `mod_013_code_py_c.bin` | `~15–30 MB` | Verified Python functions, `SymPy` scripts, C11 algorithms (`sort`, `gcd`, `fft`, `matrix`, `ringbuf`) with auto unit tests | `ast.parse()` + unit test + `gcc -Wall -Werror` | ⬜ Wave 3 |
| `mod_014_graphics_3d.bin` | `~15 MB` | Single-file interactive **`Three.js` / WebGL / Canvas** generators (orbits, pendulums, 3D surface plots, atomic orbitals, physics mini-games) | JS syntax + template schema verifier | ⬜ Wave 3 |

### Cluster E · Mechanical Engineering & Robotics (2 modules · `~30 MB`)
| Module | Size | Core Capabilities | Deterministic Sandbox | Status |
|---|---|---|---|---|
| `mod_015_mechanics_eng.bin` | `~15 MB` | Torque, gear/pulley ratios, beam stress/bending, shear/torsion, Reynolds/Bernoulli, conduction/convection, Carnot/Otto efficiency | SI dims + mechanical equilibrium | ⬜ Wave 3 |
| `mod_016_robotics_ctrl.bin` | `~15 MB` | PID step response, 2D/3D homogeneous transforms, planar 2-DOF FK/IK, damping ratio / natural freq, Kalman 1D update | Exact matrix/kinematics verifier | ⬜ Wave 3 |

---

## Execution Waves (Fast Batched Delivery — No More 1-by-1)

### Wave 0 · Unified Multi-Brain Router (`sovereign/unified_runtime.py`)
- Connect ALL downloaded `.bin` brains automatically (`D:\mod_001..mod_016` or `sovereign/models/`).
- Lazy `mmap`-style single-active loading (`< 60 MB` active RAM).
- Cross-domain handoff: e.g. Physics emits `integrate(...)` → Router hands to `mod_001_math_core` → `SymPy` returns verified value → Physics finishes!
- **Pass metric:** Single command `python -m sovereign.unified_runtime` routes Math + Physics + Astro + Nuclear live on laptop with `0.00%` cross-module drift.

### Wave 1 · Batch Pack 1 (`math_adv`, `logic_sat`, `physics_modern`, `space_astro`)
- Build verifiers + 3-digit-safe generators + `SOVEREIGN_V3_WAVE1_Colab.ipynb` (trains all 4 modules in 1 Colab session).
- **Pass metric:** `100%` verifier pass locally + `>= 85%` unseen ID / `>= 75%` shifted OOD on Colab T4.

### Wave 2 · Batch Pack 2 (`chem`, `bio`, `materials_nuc`, `cs_theory`, `electronics`)
- Build 5 domain verifiers (`sovereign/verifiers/`) + generators + `SOVEREIGN_V3_WAVE2_Colab.ipynb`.
- **Pass metric:** `0` invalid chemistry/nuclear/circuit equations pass the sandbox.

### Wave 3 · Batch Pack 3 (`code_py_c`, `graphics_3d`, `mechanics_eng`, `robotics_ctrl`, `lean_proof`)
- Add `gcc -Wall -Werror` + Python test-runner sandbox, `Three.js` 3D simulation builder, robotics kinematics verifier, and optional `Lean 4` proof interface.
- **Pass metric:** Generated C11 compiles with zero warnings; generated Python passes hidden assertions; generated 3D `.html` opens cleanly in browser.

### Wave 4 · Autonomous Continual Growth (Sleep Loop + Optional Talk Skin)
- Nightly consolidation: verified episodes + `backtrack_deadend` traces → candidate LoRA/update → held-out regression gate (`should_promote`) → promote **only** if zero regression.
- Optional **Talk Skin** (`Qwen3-0.6B Q4`, zero API) kept strictly decoupled from core brains.
- Optional **Discovery Loop** (`arXiv` reader → propose candidate hypothesis/material/circuit → verify in Wave 2/3 sandbox → store verified winners).

---

## Laptop Reality Check (`7.8 GB` RAM · `144 GB` Free SSD)
- **All 16 specialists on disk:** `~240–270 MB` (`0.18%` of free SSD!)
- **Active RAM (1–2 brains + `MicroSwarm`):** `~30–60 MB`
- **Training compute:** Free **Colab T4** in **3 batched wave sessions** (~45–60 min per wave, auto-zipping each module).
- **Honest limit:** Focused symbolic, engineering, scientific, and structured coding mastery — NOT general human conversation or multi-file AAA game design (those need billion-param pretrained language bases).
