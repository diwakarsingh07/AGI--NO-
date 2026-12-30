# JARVIS Master AGI Roadmap · 100 Targets (`AGI--NO-`)

One open map, **100 concrete targets (1% each)** across 10 tracks.
**Honest Verified Progress: `70 / 100` (`70%`)** as of **`Jack-01`**.

> Rule: A target is marked `[x]` **only** when code + tests or live runs actually verify it.

---

## Track 1 · Foundation, Math & Verification Core (`9/10`)
- [x] **T001** Single clean CLI entry point (`jarvis.py`)
- [x] **T002** Safe AST arithmetic evaluator (no arbitrary `eval`/`exec`)
- [x] **T003** SymPy symbolic equation & algebra solver (`v148/solver.py`)
- [x] **T004** GSM8K-style `<<expr=val>>` step verification & auto-repair
- [x] **T005** 50-item offline math benchmark (`50/50` exact, Wilson 95% CI)
- [x] **T006** Full-sequence causal decoder & KV cache (`v147/model.py`)
- [x] **T007** Prompt/padding masked worked-answer training (`v147/train.py`)
- [x] **T008** Regression-gated checkpoint promotion (`should_promote`)
- [x] **T009** All-in-one JSON scoreboard exporter (`jarvis.py report`) + Colab download
- [ ] **T010** Multi-step English word-problem → SymPy equation translator (`>= 50%` on held-out GSM8K)

## Track 2 · Specialist Factory & Fast Reflex Routing (`8/10`)
- [x] **T011** Persistent JSON specialist registry (`v149/registry.py`)
- [x] **T012** AST safety audit blocking unsafe imports/calls (`v149/factory.py`)
- [x] **T013** Isolated timeout-bounded subprocess test gate (`100%` pass required)
- [x] **T014** In-process sub-millisecond reflex execution (`run_specialist_fast`)
- [x] **T015** Numeric `.0` output normalization & auto `re`/`math` import guard
- [x] **T016** 1.5B brain specialist evolution with retry feedback (`v149/brain.py`)
- [x] **T017** Live Colab 10-task evolution benchmark (`8/10` pass + unseen probe generalization)
- [x] **T018** Unified reflex dispatcher (`specialist → math → neural → research`)
- [ ] **T019** Reach `10/10` on Phase 1 specialist evolution (`bmi_calc`, `simple_interest`)
- [ ] **T020** Live Phase 3 `auto_evolve` passing end-to-end on Colab (`warm_ms < 5 ms`)

## Track 3 · Persistent World & Episodic Memory (`9/10`)
- [x] **T021** SQLite persistent `episodes` & knowledge-graph `facts` (`v151/memory.py`)
- [x] **T022** Windows/Linux safe transaction closing (`_tx` context manager)
- [x] **T023** Subword n-gram cosine + keyword recall (`< 10 MB RAM`)
- [x] **T024** Verified episode export to JSONL for sleep consolidation
- [x] **T025** Automatic memory recall & episode logging inside `LiveAgent`
- [x] **T026** Multi-hop graph traversal (`A -> B -> C` inference across stored facts) (`jack01/memory_graph.py`)
- [x] **T027** Contradiction & fact-revision resolver (update outdated facts with timestamps) (`jack01/memory_graph.py`)
- [x] **T028** Long-term user profile & preference memory (auto-extract facts from chat) (`jack01/memory_graph.py`)
- [ ] **T029** Fast vector index (`sqlite-vec` / quantized float16 vectors) for `10k+` memories
- [x] **T030** Memory forgetting/compaction policy (archive stale low-value episodes) (`jack01/memory_graph.py`)

## Track 4 · Universal Code-Act & Multi-Step Reasoning (`7/10`)
- [x] **T031** AST-audited standalone Python sandbox (`v151/codeact.py`)
- [x] **T032** Subprocess `stdout` / `stderr` capture with timeout enforcement
- [x] **T033** Iterative self-debugging loop feeding `stderr` back to brain (`solve_codeact`)
- [x] **T034** Clean intent split separating conversational `chat` from `codeact` (`v151/live.py`)
- [ ] **T035** 20-task live Colab Code-Act benchmark (data, physics, combinatorics, strings)
- [x] **T036** Safe read-only file sandbox so Code-Act can analyze local CSV/JSON/logs (`jack01/reasoning.py`)
- [x] **T037** Multi-step decomposition planner (break hard problem → sub-tasks → verify each) (`jack01/reasoning.py`)
- [ ] **T038** Tree-of-Thought / Best-of-N candidate verification for hard reasoning
- [x] **T039** Automatic promotion of repeated Code-Act solutions into permanent specialists (`jack01/reasoning.py`)
- [ ] **T040** Physics & numerical simulation helper library (`scipy`/`numpy` safe subset)

## Track 5 · Open-Domain Research & Knowledge Synthesis (`9/10`)
- [x] **T041** Keyword & sub-query planner (`v149/research.py`)
- [x] **T042** Local document search with meta-doc (`README`/`ROADMAP`) noise filtering
- [x] **T043** Live Wikipedia REST summary retrieval (zero API key)
- [x] **T044** Live arXiv Atom paper retrieval (zero API key)
- [x] **T045** Persistent cited research notes (`research_notes.json` + `WorldMemory` facts)
- [x] **T046** 1.5B grounded bullet synthesis (`research_and_synthesize`)
- [x] **T047** Full web search + instant answer extraction (`jack01/web_research.py`)
- [ ] **T048** PDF & local textbook ingestion into searchable chunks
- [x] **T049** Multi-source cross-verification (flag conflicting claims across sources) (`jack01/web_research.py`)
- [x] **T050** Citation-fidelity checker (verify every claim in synthesis appears in sources) (`jack01/web_research.py`)

## Track 6 · Laptop OS & Real-World Agency (`7/10`)
- [x] **T051** Zero-dependency OS/CPU/RAM/disk health sensor (`v151/agency.py`)
- [x] **T052** Safe read-only local directory listing & text file preview
- [x] **T053** Confirmation-gated browser URL opener (`open_url_safe`)
- [x] **T054** Interactive low-spec terminal shell (`python jarvis.py live`)
- [x] **T055** Local web dashboard UI (`python jarvis.py ui`, `jack01/web_ui.py`)
- [x] **T056** Safe confirmation-gated shell command runner (`jack01/os_tools.py`)
- [ ] **T057** Clipboard, screenshot & active window context helper (opt-in)
- [ ] **T058** Local file/codebase indexer (`search my PC for ...`)
- [x] **T059** Calendar / reminder / task scheduler persisted in SQLite (`jack01/os_tools.py`)
- [ ] **T060** Multi-step OS workflow automation (e.g., organize folder, summarize logs)

## Track 7 · Low-Spec Hybrid & Offline Quantized Brains (`6/10`)
- [x] **T061** `< 50 MB RAM` offline laptop mode (memory + OS + math + research)
- [x] **T062** Colab GPU `Qwen2.5-1.5B-Instruct` adapter (`v149/brain.py`)
- [x] **T063** 100% offline GGUF/Ollama client (`jack01/brains.py`)
- [x] **T064** Hybrid cloud API brain adapter (`jack01/brains.py`, `< 5 MB RAM`)
- [x] **T065** Automatic brain router: local Ollama ↔ fast API ↔ offline (`jack01/brains.py`)
- [ ] **T066** Streaming token output in `jarvis.py live` (instant perceived latency)
- [x] **T067** Low-RAM guardrails (`check_ram_headroom`, `< 400 MB` guard) (`jack01/brains.py`)
- [ ] **T068** Prompt & KV-context caching across turns
- [ ] **T069** Head-to-head eval comparing 33M vs 1.5B Q4 vs 1.5B FP16 vs Hybrid API
- [ ] **T070** One-command Windows portable setup script (no manual config)

## Track 8 · Sleep Consolidation & Continual Weight Improvement (`8/10`)
- [x] **T071** Verified-only trace logger (`verified_traces.jsonl`)
- [x] **T072** Gated V147 weight consolidation (`consolidate` + `should_promote`)
- [x] **T073** 1.5B LoRA sleep adapter training (`consolidate_lora`, `NLL 4.48 -> 3.87`)
- [x] **T074** Replay-safe dataset builder combining traces & research notes
- [x] **T075** Load saved LoRA adapter helper (`jack01/consolidation.py`)
- [x] **T076** Mix general replay data into LoRA consolidation (`jack01/consolidation.py`)
- [x] **T077** Hard post-LoRA regression gate (`jack01/consolidation.py`)
- [x] **T078** Failure-driven training: convert `codeact_failed` repairs into DPO/SFT pairs (`jack01/consolidation.py`)
- [ ] **T079** Curriculum scheduler on Colab for the custom 33M scratch model (`> 2,000` steps)
- [ ] **T080** Automated nightly Colab sync & adapter versioning

## Track 9 · Live Vision, Voice & Multimodal Perception (`2/10`)
- [ ] **T081** Offline speech-to-text input (`faster-whisper` tiny/base on CPU)
- [x] **T082** Lightweight Windows/offline text-to-speech voice reply (`jack01/voice_vision.py`)
- [ ] **T083** Wake-word / push-to-talk hands-free loop
- [x] **T084** Screen capture helper (`jack01/voice_vision.py`)
- [ ] **T085** Camera / image input understanding (diagrams, handwritten math, objects)
- [ ] **T086** Document/diagram PDF visual QA
- [ ] **T087** Real-time audio/voice conversation with interruption handling
- [ ] **T088** Multimodal memory (store & recall image descriptions + timestamps)
- [ ] **T089** UI/desktop visual grounding (locate buttons/windows on screen)
- [ ] **T090** End-to-end voice + screen + action demo on laptop

## Track 10 · Autonomous Curiosity, Goal Invention & Self-Directed Safety (`5/10`)
- [x] **T091** Idle curiosity daemon scanning `WorldMemory` for unanswered gaps (`jack01/autonomy.py`)
- [ ] **T092** Self-generated hypothesis & experiment queue (prioritized by uncertainty)
- [ ] **T093** Autonomous overnight research + Code-Act verification loop
- [ ] **T094** Self-benchmarking trigger (detects when accuracy drops and schedules repair)
- [x] **T095** Multi-agent planner/critic split (`critic_verify` in `jack01/autonomy.py`)
- [x] **T096** Strict resource/rate/budget caps (`BudgetGuard` in `jack01/autonomy.py`)
- [x] **T097** Immutable audit log of every autonomous action (`AuditLog` in `jack01/autonomy.py`)
- [x] **T098** Sandboxed rollback snapshot before any code/weight self-edit (`jack01/autonomy.py`)
- [ ] **T099** Unprompted morning briefing (summarizes what JARVIS learned overnight)
- [ ] **T100** Full 10-track end-to-end audit passing all safety, latency, and intelligence gates
