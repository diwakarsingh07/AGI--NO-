# Sovereign Modular AGI · Detailed Execution Phases

Systems-engineering blueprint for the **Sovereign Modular AGI Architecture** (100 MB sparse `mmap()` specialist modules + Frozen Universal Latent Bus + C Executive Kernel + Grounded Reality Sandbox), adapted for both **Windows 11 (`8 GB RAM`)** and **Linux/Colab GPU**.

---

## Design Corrections Locked In Before Phase 1
1. **Latent + Discrete Packet (`LatentBus`):** Keep `float bus[1024]` (4 KB) for fast neural routing/thought, paired with an optional discrete token/scratchpad buffer (`char scratch[4096]`) so exact digits, variable names, and C syntax are never lost across hops.
2. **RAM-Safe Skin:** Use a **0.5B–1.5B Q4** translator skin (or hybrid API) on 8 GB laptops (`< 500 MB` active runtime budget); reserve `3B–7B` skins for workstations/Colab.
3. **Episode-Pinned `mmap`:** Map the top-2/3 selected modules once per query across all 5–20 thinking hops, then unmap when the halt neuron triggers (prevents cold disk thrashing).
4. **Freeze-Before-Scale Rule:** Never freeze the base encoder/decoder projections until they pass semantic reconstruction + round-trip invariance tests.

---

## Phase 1 · C Executive Kernel, `mmap()` Loader & Latent Bus (`kernel_bus.c`)

**Goal:** Build the zero-copy C runtime and prove deterministic multi-hop vector stability across binary modules on disk.

### Deliverables
- `sovereign/bus.h`:
  - `typedef struct { float bus[1024]; float confidence; uint32_t hop; uint32_t flags; } LatentPacket;`
  - `typedef struct { uint32_t magic; uint32_t version; uint32_t in_dim; uint32_t out_dim; uint32_t hidden_dim; uint8_t quant_type; uint8_t reserved[3]; float scale; } ModuleHeader;` (4 KB page-aligned header).
- `sovereign/mmap_loader.c`:
  - Cross-platform zero-copy file mapping: `CreateFileMapping` / `MapViewOfFile` on Windows (`_WIN32`), `open()` / `mmap(PROT_READ, MAP_PRIVATE)` on POSIX/Linux.
- `sovereign/kernel_bus.c`:
  - Maps `mod_001.bin` and `mod_002.bin` (initial 8-bit quantized MLP residual adapters `bus[1024] -> bus[1024]`).
  - Runs the multi-hop residual loop (`5–20` hops) with RMSNorm/L2 clamping (prevents vector explosion) and halts when `confidence >= tau_halt`.
- `sovereign/gen_dummy_mods.py`: generates valid 4 KB-aligned test `.bin` modules to benchmark mapping latency and numeric stability.

### Hard Pass Metrics
- Compiles cleanly with `gcc -O2 -Wall -Werror -Wextra`.
- Cold/warm `mmap()` + unmap latency `< 2 ms` per module on laptop SSD.
- `20`-hop residual pass keeps `||bus||_2` bounded (`0.5 <= norm <= 2.0`, zero `NaN`/`Inf`).
- Peak active RSS stays `< 50 MB` during 2-module inference.

---

## Phase 2 · Frozen Base Bus + Data Factory + First 2 Real Specialists

**Goal:** Train and freeze the universal `bus[1024]` encoder/decoder contract, build the verified Data Factory, and ship the first two real int8 `.bin` modules (`Symbolic Math` + `C/OS Systems`).

### Deliverables
- **Step 2A — Base Encoder/Decoder (`sovereign/base_bus.py`):**
  - Train a compact encoder (`tokens -> bus[1024]`) and decoder (`bus[1024] -> tokens`) on balanced math/physics/C axioms.
  - Verify round-trip reconstruction and semantic cosine separation, then **permanently freeze** encoder/decoder weights and export `base_io.bin`.
- **Step 2B — Verified Data Factory (`sovereign/data_factory.py`):**
  - **Layer 1 (Pure Axioms, 1–5 MB/mod):** Physical constants, algebraic identities, C99 syntax & POSIX invariants.
  - **Layer 2 (Reasoning Traces, 10–30 MB/mod):** Step-by-step derivations verified by `SymPy` and `gcc -Wall -Werror` (100% exit-code-0 filtered).
  - **Layer 3 (Failure & Repair Logs, 5–15 MB/mod):** Compiler `stderr` + runtime error traces paired with verified fixes.
- **Step 2C — First Two 8-Bit Modules:**
  - `mod_001.bin` (**Symbolic Math Adapter**, int8 quantized `<= 100 MB` ceiling): trained strictly as `bus_in[1024] -> bus_out[1024]` + `SymPy` tool trigger.
  - `mod_002.bin` (**C/OS Systems Adapter**, int8 quantized `<= 100 MB` ceiling): trained on C pointer/memory/POSIX patterns + `gcc` verification.
- `sovereign/verifier.py`: Automated `SymPy` identity checker + `gcc -Wall -Werror` sandbox.

### Hard Pass Metrics
- Base `bus[1024]` achieves `>= 90%` round-trip key-concept recall before freezing.
- `100%` of Data Factory Layer 2 & 3 records pass `SymPy` / `gcc` verification before training.
- `mod_001.bin` + `mod_002.bin` run through `kernel_bus.c` without changing `base_io.bin` (plug-and-play verified).
- Zero catastrophic forgetting: loading `mod_002.bin` causes `0.0%` regression on `mod_001.bin` evals.

---

## Phase 3 · Pinned 10 MB Executive Router, Fast LoRA & Sleep Consolidation

**Goal:** Connect dynamic top-K module routing, test-time thinking recursion, instant 2 MB LoRA plasticity, and idle sleep distillation.

### Deliverables
- **Pinned Gating Router (`sovereign/router.c` / `router.bin`, `<= 10 MB` pinned RAM):**
  - Reads `bus[1024]`, scores all module headers/signatures, and maps **top-2 or top-3** modules per episode.
  - Dedicated halt head outputs `confidence in [0, 1]`; stops early once `confidence >= tau_halt` (typically 3–12 hops).
- **Dual-Speed Plasticity (`sovereign/plasticity.py`):**
  - **Fast (Awake):** Cache verified solutions in SQLite Skill Library + attach lightweight `<= 2 MB` LoRA delta adapters for immediate adaptation.
  - **Slow (Sleep Daemon):** Background scheduler (`systemd` on Linux / Task Scheduler or idle loop on Windows) replays verified daily traces + failure-repair pairs to distill `2 MB` adapters back into parent `mod_XXXX.bin` files.
- **Regression Gate:** Candidate `.bin` updates are staged and promoted **only** if held-out `SymPy`/`gcc` benchmarks show zero regression.

### Hard Pass Metrics
- Router dispatch overhead `< 1 ms` across `50+` indexed module signatures.
- Active laptop RAM stays `< 500 MB` with `20–50` modules (`2–5 GB`) stored on SSD.
- Sleep consolidation reduces held-out failure rate with `0` regressions on existing modules.

---

## Phase 4 · Laptop MVP Skin, Autonomous Self-Play & Cluster Scale

**Goal:** Add the lightweight translator skin ("Mouth & Ears"), autonomous Proposer-Solver curiosity loop, and multi-node horizontal scaling.

### Deliverables
- **External Translator Skin (`sovereign/skin.py`):**
  - `0.5B–1.5B Q4` local GGUF or hybrid API encoder/decoder converting natural human text/voice into `bus[1024]` + `scratch[4096]`, and decoding verified `bus[1024]` outputs back into clean speech/text.
- **Autonomous Self-Play (`sovereign/self_play.py`):**
  - Proposer generates novel cross-domain challenges (e.g., Physics + Math, C + Memory) → Executive Kernel routes modules → Reality Sandbox (`gcc`/`SymPy`/physics sim) verifies → failed traces enter Layer 3 repair queue.
- **Parallel Module Factory (Colab / Cluster Scale):**
  - Train independent `100 MB` domain modules (`mod_003.bin`..`mod_N.bin`) in parallel on Colab/servers against the **exact same frozen `base_io.bin` contract**, streaming them onto local SSD with zero retraining of older modules.

### Hard Pass Metrics
- End-to-end voice/text query → router → `mmap` module(s) → `gcc`/`SymPy` check → reply runs smoothly within `< 500 MB` kernel budget on an 8 GB i3/i5 laptop.
- Adding module `#50` requires `0` gradient updates to modules `#1–#49`.
- Every self-play update is logged, budget-capped, and reversible via `.bin` snapshots.
