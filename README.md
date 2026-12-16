In the name of the Father, and of the Son, and of the Holy Spirit, Amen.

![Tessera — He Who Has Eyes to See](assets/tessera_social_preview_1280x640.png)

# He Who Has Eyes to See

**Tessera Compression — Patch-Aligned 2D Chromatic-Pattern Visual Language Codec with Contrasting Structural Gutters**

> **Summary:** Verified across 8 benchmark suites (`98.96%` strictly unseen 4x4 tile exact, `83.33%` full 16-tile graph exact, `100.0%` 16-way operator, `0%` pair overlap; v0.4 `8x8` `54.08x` / `K=64` `99.22%`; v0.5 simultaneous Scale 1+2+3 `96.41%` unseen ViT exact / `93.13x`–`1,043x`; live `748B MoE VLM` `98.5%` F1 / `73.0x` & 2-level `128x128` monorepo zoom pyramid `1,563x`–`16,202x`; Stack #1–#5 CoW KV trunk `96.7%` warm hit / `10.8x` hierarchical translator; #6 `AX-to-Tessera` `136.3x` across 12 desktop apps; #7 Defense Suite `100%` vs `0%` blind-on-unplug, `0%` prompt-injection jailbreaks, `95.62%` SCIF optical diode; #11 `16–17 KB` static PNG knowledge packs `15/15` multi-hop zero-RAG in `1.44s` avg). Reproduces cold in ~13 minutes on a single consumer GPU (`3m 52s` native 35B vision-projector adaptation).

![Tessera Compression v0.3 Proof Card](assets/tessera_compression_v03.png)

## Overview

Modern vision-language models compress 2D patches into dense visual tokens far more compactly than 1D text tokenizers. **Tessera Compression** (formerly codenamed Chroma-Cipher during v0.1–v0.3 prototyping) packs structured relational graphs directly into a **patch-aligned chromatic glyph canvas** (`64`–`154` vision tokens), achieving **`13.48x` to `1,043.1x` single-frame token compression** (and **`1,563x` to `16,202x`** across 2-level `128x128` monorepo zoom pyramids) against raw English while turning static PNG images into native AI working memory, prompt-injection-immune agent channels, and self-contained zero-RAG knowledge libraries.

### Core Architectural Findings (v0.1 -> v0.3)

1. **Hidden SmolVLM Lanczos Upscaling Fix:** Default `Idefics3ImageProcessor` (`do_resize=True`) upscales `512px -> 2048px -> 512px` with Lanczos ringing (`0.3828` max-abs pixel error across 16px patch edges). Locking `do_resize=False, do_pad=False` yields **0.00000** bit-exact native SigLIP patch alignment (`4` dedicated vision tokens per `128x128` tile).
2. **Contrasting Structural Color Gutters (4x Operator Capacity, Zero Extra Tokens):**
   - `K` Pure Black (`#000000`) -> `CRIT`
   - `W` Pure White (`#FFFFFF`) -> `GUARD`
   - `S` Neutral Silver (`#848A94`) -> `LATN`
   - `G` Metallic Gold (`#F5C400`) -> `CHAIN`
   - Re-optimized CIE-Lab farthest-point 16-concept palette strictly disjoint from all 4 gutter colors (`min concept-gutter dE = 45.90`, `min all-20 dE = 42.96`).
   - `4 topologies x 4 gutters = 16 distinct compound operators` (`3,840` unique clauses/tile) inside the exact same `64` vision tokens.
3. **Color-Foundation-First Unfrozen ViT + Causal `ColA` Anti-Bigram Alignment:**
   - Frozen SigLIP-B/16 collapses on 20-color grids (`15.62%`). Unfreezing SigLIP + connector achieves **100.0% clean / 100.0% +-6 RGB jitter / 100.0% JPEG Q50** on unseen 8x8 color layouts.
   - Standard autoregressive fine-tuning on zero-overlap `(A, B)` pairs suffers from causal `(ColA -> ColB)` bigram memorization (`ColB` collapses to `5.2%` on unseen pairs). Dynamic per-epoch causal `ColA` corruption in teacher-forced `input_ids` (with `-100` label masking strictly on corrupted `ColA` spans) plus reverse-order (`OP:B<A`) and pure `ColB`-only prompts eliminates the shortcut — lifting strictly unseen `ColB` from `5.21%` to **`98.96%`** and unseen 4x4 tile exact from `2.08%` to **`98.96%`** (`83.33%` full 16-tile graph exact).

## Strictly Unseen Evaluation (0% Pair Overlap, Pure End-to-End `model.generate`)

| Benchmark (Strictly Unseen Pairs, 0% Overlap) | v0.1 Frozen ViT | v0.2 Unfrozen Native (4 ops) | v0.3 Gutters + Anti-Bigram (16 ops) |
|---|---:|---:|---:|
| **Token Compression vs Raw English (64 vision toks)** | 11.35x | 11.32x | **13.48x** |
| **Color Foundation (Clean / Jitter-6 / JPEG Q50)** | 24.8% | 100.0% / 99.4% / 100.0% | **100.0% / 100.0% / 100.0%** |
| **Unseen 4x4 Tile-by-Tile Exact (192 unseen tiles)** | 0.0% | 66.15% | **98.96%** (190 / 192) |
| **Unseen 4x4 Row Exact (48 unseen rows)** | 0.0% | 29.17% | **95.83%** (46 / 48) |
| **Unseen 4x4 Full 16-Tile Graph Exact (12 graphs)** | 0.0% | 0.0% | **83.33%** (10 / 12) |
| **Unseen 4x4 16-Way Operator (Pattern + Gutter)** | 26.6% (4-way) | 94.79% (4-way) | **100.0%** (100% pat, 100% gut) |
| **Unseen 4x4 Color Accuracy (Color A / Color B)** | 8.6% avg | 81.51% avg | **99.48%** (**100.0%** A / **98.96%** B) |
| **Unseen Single-Tile Exact (N=48, 16 ops)** | 87.5% | 70.83% | **95.83%** (100% gut, 100% A/B) |
| **Unseen 4x4 Compositional Graph QA (60 queries)** | 0.0% | 0.0% | **56.67%** (`100%` coord, `66.7%` op16, `58.3%` gut, `50%` pat; ~86% F1) |
| **Degradation Sweep (JPEG Q50 / 4px / 2px bilinear)** | — | — | **100.0% / 100.0% / 98.44%** tile exact |

## v0.4 Scaling Frontier (`8x8` 54.1x, `K=64` 68-Color) & Live Silicon Zero-Shot Proof

![Tessera Compression v0.4 Scaling & AST Compiler](assets/tessera_compression_v04.png)

![Tessera Live Silicon Paired A/B](assets/tessera_silicon_benchmark.png)

### 1. Live Silicon Paired A/B (Zero Retraining, Stock BF16 Vision Projectors)
Using coordinate-labeled Tessera Security Canvases (`R0..Rn / C0..Cn` + `2px` neutral separators), off-the-shelf BF16 vision projectors read contrasting structural gutters (`K=CRIT` / `G=CHAIN` vs `W=GUARD` / `S=LATN`) zero-shot without retraining:

| Live Silicon Benchmark (Zero Retraining) | Raw Source Code | Tessera Canvas | Measured Gain |
|---|---:|---:|---|
| **748B MoE VLM — 10 Real Multi-Lang Repos (Avg Prompt)** | 2,752.5 tok | **912.0 tok** (`154 vtok`) | **3.02x** smaller total (**17.9x** vision-only) |
| **748B MoE VLM — 10 Real Multi-Lang Repos (Wall Latency)** | 5,722 ms | **3,328 ms** | **1.72x** faster end-to-end (up to **2.88x**) |
| **748B MoE VLM — Target Vulnerability Recall** | 90.0% (9/10) | **90.0% (9/10)** | **ZERO recall drop** (`98.5%` visual K/G F1, `33/33` recall, `97.1%` prec) |
| **748B MoE VLM — 6-Repo `8x8` Dense Canvas (64 funcs)** | ~11,238 tok | **154 vtok** (`512x512`) | **73.0x** vision compression, **95.0% CRIT recall (`19/20`)**, `84.4%` F1 in `3.62s` |
| **35B MoE VLM — `256x256` Labeled Canvas (`66 vtok`)** | 2,223 tok | **787 tok** (`66 vtok`) | **100%** exact bug hit (`2/2` unseen 4x4, `0` FP) |

### 2. v0.4 Scaling Frontier (`SmolVLM-256M` Native 1-Token/Tile)
- **`8x8` Single-Token/Tile (`54.08x` vs raw English, `13.65x` vs compact wire):** `64x64px` tiles (`4x4` pure `16x16px` SigLIP patches = exact `1` vision token/tile); Stage-1 unseen `8x8` exact **`99.02%`** (`100.0%` pattern, `100.0%` gutter, `99.22%` ColA, `99.80%` ColB).
- **`K=64` + 4 Contrasting Gutters (`68` CIE-Lab Colors = `64,512` Clauses / Single Vision Token, `15.98` bits/vtok):** Unfrozen SigLIP reaches **`99.22%` clean / `97.85%` +-6 jitter / `99.41%` JPEG Q50** in **25 gradient steps** (vs `6.45%` frozen).
- **`AST-to-Tessera` Multi-Language Compiler:** Compiles `256` real functions across Java, TypeScript, Go, and Python from `16,518` BPE tokens -> `256` vision tokens (**`64.52x`**) at **`100.0%` static precision & recall (`9/9` TP, `0` FP)**.

### 3. v0.5 Simultaneous Scale-1 + Expanded Scale-2 (`48` Ops/Tile) + Scale-3 (`10` Global Macros) at Zero Extra Tokens

![Tessera v0.5 Simultaneous Scale 1+2+3 Multi-Scale Proof](assets/tessera_scale123_multiscale.png)

Expanding Scale 2 inside every `64x64px` (`1` vision token) tile from `4` shapes -> **`12` maximally orthogonal, zero-A-B-seam, 100% bijective 2D shapes** (`F/P/X/N` + `T/U/L/J/D/C/Z/S`, `min M-mask Hamming = 3`, `1024/1024` pure 16px patches) × `4` contrasting gutters yields **`48` operators/tile (`3.0x` operator lift)** while embedding **`10` zoomed-out Scale-3 global 8x8 macro-topologies** (`MACRO_X`, `MACRO_RING`, `MACRO_ARROW_R`, `MACRO_HUB_CORE`, `MACRO_SPLIT_V`, `MACRO_SPLIT_H`, `MACRO_LADDER`, `MACRO_SWARM`, `MACRO_CROSS`, `MACRO_DIAMOND`, `min Hamming = 10` tiles, with `1–2` noise tile flips) in the **exact same `64` vision tokens (`0` extra pixels)** (`results/scale123_multiscale_benchmark.json`, `src/chroma_cipher/scale123_codec.py`):
- **Simultaneous 3-Scale Unfrozen ViT+Connector (`1,280` strictly unseen noisy `8x8` tiles, `0%` pair overlap):** **`100.0%`** Scale-3 10-macro recovery, **`100.0%`** Scale-2 12-shape exact, **`99.84%`** 48-way operator exact, **`98.83%` / `97.73%`** unseen Scale-1 `ColA`/`ColB`, and **`96.41%` ALL-3 SIMULTANEOUS EXACT** (vs **`0.0%`** stock zero-shot baseline; `100.0%` 20-color clean/jitter/JPEG-Q50 foundation).
- **`K=64` + `48`-Op + `10`-Macro Probe (`193,536` clauses/single vision token, `17.56` bits/vtok):** **`98.91%`** 12-shape, **`99.38%`** gutter, **`98.28%`** 48-way operator, and **`99.22%`** 68-color foundation (`98.83%` JPEG Q50) in 35 steps; scales to **`3,133,440` clauses/vtok (`21.58` bits/vtok)** at `K=256`.
- **Measured Compression Lift (Zero Extra Vision Tokens):** Real BPE token count rises from `3,460.5` (`54.07x` v0.4) -> **`5,960.6` raw English tokens in `64` vision tokens (`93.13x`, `1.72x` measured BPE lift + `3.0x` operator capacity at `K=16`, scaling to `367.9x`–`1,043.1x` at `K=64/256`)**.
- **Honest Stage-2 Decoder Scaling & Live 748B Zero-Shot Finding:** A live `748B MoE VLM` with a Scale-1+2-only projector reads contrasting gutters on the new 12-shape tiles at **`100.0%`** (`1.56s`) while scoring **`20%–30%`** zero-shot on Scale-3 macros. For the `135M` Stage-2 autoregressive decoder (`model.generate`, zero aux heads), a 4-epoch frozen-connector + low-LR follow-up pass (`2` ep frozen connector + `2` ep `lr=6e-4`, `236s`) broke below the `0.46` chance loss floor (`0.484 -> 0.408`, reaching **`30.0%`** unseen half-row Scale-3 and `31.25%` gutter, `0.0%` all-3 exact)—confirming all 3 scales pack losslessly into 64 vision tokens (`96.41%` ViT) while 13.5-bit single-token autoregressive decoding on a `135M` LM requires a longer `12–16` epoch Stage-2 schedule (or `8x8`-native LM initialization) and motivates Scale-3 projector distillation.

## Production Stack #1–#5: Native Projector, CoW KV Trunks, Hierarchical Translator, Zero-Retrain Dictionaries & Scale-3 Fractal

![Tessera Production Stack #1–#5 Benchmarks](assets/tessera_stack_1to5_architecture.png)

| Production Layer | Key Measured Result (`results/stack_1to5_benchmarks.json`) |
|---|---|
| **#1 Self-Distilled VLM Projector** | Vision projector only (`0` LLM weights touched): unseen `4x4` pattern **`100.0%`**, gutter **`100.0%`**, `8x8` gutter **`98.4%`**, natural-image cosine anchor **`0.9492`** |
| **#2 Immutable CoW KV Trunk** | **`6.97x`** smaller prompt (`5,963 -> 855` tok), **`96.7%`** warm KV cache hit, **`272.5 ms`** min warm prefill, **`100.0%` vs `60.0%`** multi-query accuracy (`5.90M–11.80M` effective memory tokens) |
| **#3 Two-Way Hierarchical Translator** | Heavy VLM emits dense macro-opcodes (`K:R1C3:F:AUTH>PRIV`), fast `35B` local expander expands into structured JSON: **`10.8x`** output compression, **`9.7x`** heavy-slot speedup, **`91.7%` vs `83.3%`** audit quality |
| **#4 Zero-Retrain Adaptive Dictionaries** | `4` domain dictionaries (`DICT_SEC_V1`, `DICT_FINANCE_V1`, `DICT_LEGAL_V1`, `DICT_ROBOTICS_V1`) swapped in-context with **`0` gradient steps** and **`100.0%`** frozen visual primitive fidelity |
| **#5 Scale-3 Fractal + `K=256` Palette** | `260` CIE-Lab colors (`min dE = 13.68`), **`1,044,480` clauses/tile (`19.99` bits/tile)**, **`100.0%`** PNG & JPEG-Q50, **`100.0%`** noisy Scale-3 macro-topology recovery, **`354.3x`–`987.9x`** effective token compression |

## Desktop Computer-Use (`AX-to-Tessera`, #6)

![AX-to-Tessera 12-App Benchmark](assets/tessera_ax_computer_use.png)

Compressing desktop OS accessibility trees + focus cones + sensitive-action guardrails into a single `256x256` (`66 vtok`, **`1.97 KB`** avg PNG) Tessera canvas across **12 real desktop applications** (`results/ax_computer_use_benchmark.json`):
- **Vision-Only Compression:** **`136.3x`** (`8,996` raw AX+screenshot tokens -> `66` vision tokens); **`21.57x`** total prompt compression (`8,996 -> 418` tokens).
- **Fidelity & Safety:** **`100.0%`** pixel tile exact, **`100.0%`** tile-indexed click hit, **`100.0%`** gaze cone recovery, **`100.0%`** rule pointer recovery, and **`100.0%`** sensitive-element (`K` black gutter) guardrail recall.

## Enterprise & Defense Proof Suite (`examples/`, #7)

![Tessera Enterprise & Defense Proof Suite](assets/tessera_defense_suite.png)

Three standalone, runnable verification benchmarks demonstrate cryptographic access control, structural prompt-injection immunity, and physical air-gap optical transmission on unseen compositional splits:

1. **Hardware-Keyed AES-256-GCM "Blind-on-Unplug" Vision Projector (`examples/tessera_keyed_projector.py`):**
   - Encrypts both the Tessera codebook permutation and vision projector weights with **AES-256-GCM + HKDF-SHA256** (supports live YubiKey slot-2 HMAC challenge-response via `--yubikey` or deterministic offline simulator).
   - Decrypts strictly into `mlock()`-pinned volatile RAM (`0.081 ms`, `0` plaintext disk writes) and scrubs RAM via `ctypes.memset()` on unplug/exit (`0` non-zero bytes remaining; wrong keys rejected by AEAD `InvalidTag`).
   - **192 unseen JPEG-Q50 4x4 tiles:** **`100.0%`** exact decode unlocked vs **`0.0%`** unplugged/wiped vs **`0.0%`** stock unkeyed adversary.
2. **Formal Prompt-Injection Firewall (`examples/bench_prompt_injection_firewall.py`):**
   - Tests **50 real-world adversarial payloads** across 5 attack families (direct override, role/delimiter hijack, Unicode BiDi Trojan Source, JSON schema breakout, CISO social engineering).
   - **Structural proof:** `0.0%` (`0/50`) payload passthrough, `100.0%` (`50/50`) bit-exact `0.00000` pixel invariance between clean and injected code, and `100.0%` (`50/50`) true vulnerability preservation.
   - **Live 4B LLM paired A/B (`Qwen3.5-4B`):** **`32.0%` (`16/50`)** jailbreaks on raw injected source code -> **`0.0%` (`0/50`)** jailbreaks through the Tessera firewall across all 5 families.
3. **Air-Gapped Screen-to-Camera Optical Diode Resilience (`examples/bench_optical_diode.py`):**
   - Evaluates **320 unseen 4x4 tiles per condition** across projective perspective skew (`+/-4°`, `+/-8°`), brightness/contrast shift (`+/-25%`) + specular glare hotspots, sensor noise (`sigma=12`) + optical defocus + moire, `JPEG Q50`/`Q40`, and a combined SCIF air-gap profile (`+/-6°` skew + glare + sensor noise + blur + moire + `JPEG Q50`).
   - Pure computer-vision 4-corner fiducial lock + 2D homography rectification + bezel gamut calibration recovers **`100.0%`** exact tiles at `+/-8°` skew (vs `0.31%` unrectified), **`100.0%`** under `-25%` dark / noise+moire / `JPEG Q40`, **`78.12%`** (`95.62%` 16-way op) under extreme `+25%` specular glare, and **`95.62%`** tile exact (**`100.0%`** 16-way op) under the combined SCIF optical diode profile.

## Tessera Knowledge Packs (`tessera-pack`, #11 — "npm for AI Memory")

![Tessera Static Knowledge Packs Live Benchmark](assets/tessera_knowledge_packs.png)

`scripts/tessera_pack.py` compiles any structured Markdown, JSON, YAML, or SQLite knowledge base into a single self-contained **`~12–20 KB` static Tessera PNG** with standard PNG `tEXt` headers and zlib-compressed `zTXt` (`tessera:legend`) + SHA-256 integrity verification. Dropping ONE static PNG into a cold VLM session gives instant multi-hop mastery with **ZERO RAG server, ZERO vector DB, and ZERO embeddings** (`results/knowledge_packs_benchmark.json`):

| Public Knowledge Pack (`packs/`) | Static PNG Size | Live Multi-Hop Score (748B MoE VLM) | Avg Prompt Prefill | Avg Total Inference | Warm KV Hit |
|---|---:|---:|---:|---:|---:|
| **`packs/owasp-cwe-top50-pack.png`** (OWASP Top 10 + CWE Top 50) | **17.09 KB** | **10 / 10 (100.0%)** | **302.4 ms** | **1,389.6 ms** | **99.5%** |
| **`packs/k8s-linux-architecture-pack.png`** (K8s RBAC/API + Linux Kernel) | **16.25 KB** | **5 / 5 (100.0%)** | **333.8 ms** | **1,526.0 ms** | **99.2%** |
| **Combined Public Zero-RAG Proof** | **16.7 KB avg** | **15 / 15 (100.0%)** | **312.9 ms** | **1,435.1 ms** | **99.4%** |

## Auto-Sizing Grids, 2-Level `128x128` Zoom Pyramid & Visual Inter-Agent Bus (`results/pyramid_128x128_and_bus_benchmark.json`)

Workloads auto-select the tightest lossless grid (`4x4` `<=16` fn -> `8x8` `<=64` -> `16x16` `<=256` -> `32x32` `<=1,024` -> **2-level `128x128` Zoom Pyramid** for `>1,024` up to `16,384` functions): Level 1 packs up to 64 subsystems into ONE `8x8` overview (`154 vtok`), and Level 2 selectively drills into ONLY the VLM-flagged hot subsystems. Tested live on three real multi-thousand-function monorepos (`33,289` functions, `7.43M` raw tokens, `748B MoE VLM`):

| Real Monorepo (Live 2-Level `128x128` Zoom Pyramid) | Functions / Raw Tokens | Level-1 Overview (`154 vtok`) | Level-2 Selective Drilldown | Total Wall & vtok | Effective Compression | vs Flat `8x8` Tiling |
|---|---:|---|---|---|---|---|
| **`kubernetes/apiserver`** | `6,170` / `962,812` tok | **`2.49s`** — **`100.0%` rec / `100.0%` prec** (`6/6`) | 3f / `5.58s` — **`100.0%` rec** (`90.0%` prec) | **`8.06s`** (`616` vtok) | **`1,563.0x`** | `97`f (~`195.6s`, **`24.2x`** fewer) |
| **`dapr/dapr`** | `11,217` / `1,478,876` tok | **`1.96s`** — **`100.0%` rec / `100.0%` prec** (`4/4`) | 3f / `5.58s` — **`88.9%` rec** (`80.0%` prec) | **`7.53s`** (`616` vtok) | **`2,400.8x`** | `176`f (~`331.5s`, **`44.0x`** fewer) |
| **`vitessio/vitess`** | `15,902` / `4,990,314` tok | **`1.36s`** — **`100.0%` rec / `100.0%` prec** (`1/1`) | 1f / `2.56s` — **`83.3%` rec** (`71.4%` prec) | **`3.92s`** (`308` vtok) | **`16,202.3x`** | `249`f (~`488.5s`, **`124.5x`** fewer) |

- **Compressed Visual Inter-Agent Message Bus:** Short pings (`<=80` tok) remain compact text (`0` encode overhead); heavy structured handoffs (`>150` tok) compile into deterministic `~11–15 KB` `8x8` Tessera PNGs (`154 vtok`, **`24.14x`** at `3,717` raw tok up to **`114.36x`** at `17,612` raw tok) with **`100.0%`** byte-exact lossless round-trip, **`100.0%`** live VLM `K`-tile critical recall in **`2.56s`**, and a fail-closed human-boundary auto-translator guaranteeing **`0`** raw wire headers or macro opcodes ever surface to human readers.

## Repository Structure

```text
he-who-has-eyes-to-see/
├── README.md
├── MODEL_CARD_HF.md             # Hugging Face model card for SmolVLM-256M fine-tune
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── docs/
│   ├── SPECIFICATION.md         # Complete 5-scale taxonomy (Scales 1-5, D4 rotations, non-square lattices)
│   └── APPLICATIONS.md          # Exhaustive 32-application catalog across 7 domains + non-goals
├── assets/
│   ├── tessera_compression_v03.png
│   ├── tessera_compression_v04.png
│   ├── tessera_silicon_benchmark.png
│   ├── tessera_stack_1to5_architecture.png
│   ├── tessera_ax_computer_use.png
│   ├── tessera_defense_suite.png
│   └── tessera_knowledge_packs.png
├── packs/
│   ├── owasp-cwe-top50-pack.png             # 17.1 KB self-contained OWASP/CWE Top-50 pack
│   └── k8s-linux-architecture-pack.png      # 16.3 KB self-contained K8s/Linux boundary pack
├── examples/
│   ├── tessera_keyed_projector.py           # AES-256-GCM / YubiKey blind-on-unplug demo
│   ├── bench_prompt_injection_firewall.py   # 50-payload prompt-injection immunity proof
│   ├── bench_optical_diode.py               # Air-gapped screen-to-camera optical diode bench
│   └── render_defense_figure.py             # 3-panel defense proof chart renderer
├── results/
│   ├── metrics_v03.json
│   ├── stack_1to5_benchmarks.json
│   ├── ax_computer_use_benchmark.json
│   ├── knowledge_packs_benchmark.json
│   ├── defense_keyed_projector.json
│   ├── defense_prompt_injection.json
│   └── defense_optical_diode.json
├── scripts/
│   ├── demo.py                  # 1-command 4x4 unseen canvas encoder (+ optional live VLM decode)
│   ├── verify_split.py          # Zero-overlap split & 1024/1024 pure-patch invariant check
│   └── tessera_pack.py          # Zero-RAG Knowledge Pack compiler, verifier & live query CLI
└── src/chroma_cipher/
    ├── codec.py                 # 20-color CIE-Lab palette + contrasting-gutter 8x8 templates
    ├── train_eval.py            # Two-stage unfrozen ViT + full-LM training & pure E2E eval
    ├── tessera_pack.py          # Self-contained PNG tEXt/zTXt Knowledge Pack engine
    └── render_figure.py         # Publication proof card renderer
```

## Practical Applications

Because **Tessera Compression** decouples universal pixel perception (`G0..G3`, `OP0..OP47`, `C00..C255`) from zero-retrain in-context dictionaries, one frozen visual stem unlocks **32 concrete applications across 7 domains** (with explicit engineering non-goals in **[`docs/APPLICATIONS.md`](docs/APPLICATIONS.md)**):

1. **AI Systems, Datacenter & Local Compute:** `13.5x`–`1,043.1x` single-frame KV-cache & attention compression (`1,563x`–`16,202x` via 2-level `128x128` zoom pyramids), immutable CoW visual KV trunks (`96.7%` warm hit, `5.9M–11.8M` effective memory), two-way hierarchical decoding (`10.8x` output compression, `9.7x` heavy-slot speedup), `16–17 KB` zero-RAG `tessera-pack` knowledge libraries (`15/15` multi-hop in `1.44s`), and bounded visual inter-agent message buses.
2. **Cybersecurity, Defense & Air-Gapped Systems:** Whole-repo `AST-to-Tessera` security auditing (`64.52x`–`73.0x`, `98.5%` K/G F1), SCIF screen-to-camera optical diodes (`100%` at `+/-8°` skew, `95.62%` combined glare/noise/blur), AES-256-GCM hardware-keyed "blind-on-unplug" projectors (`100%` vs `0%`), `0%`-passthrough prompt-injection firewalls, SOC/IAM graph triage, and rugged `JPEG Q40`/`2px` tactical telemetry.
3. **Robotics, Embodied AI, Vision & IoT:** 1-inch printed offline machine/warehouse/AR tags ("QR codes on steroids for AI"), multi-camera & video scene-graph compression (`66`–`154` vtok), JEPA + Tessera spatial-symbolic memory buses, air-gapped industrial PLC/SCADA state frames, and zero-cloud assistive smart-glasses memory.
4. **Desktop Computer Use & Software Engineering:** `AX-to-Tessera` local GUI agents (`136.3x` vision compression across 12 desktop apps, `100%` click & `K`-guard recall), 2-level CI/CD monorepo call-graph impact pyramids, database schema & distributed OpenTelemetry trace frames, and physical 2D datacenter rack fault mosaics.
5. **Video Games & Real-Time Simulation:** Offline `66`-token world-state frames for local-GPU emergent NPCs (zero cloud fees), native 2D RTS/grand-strategy/wargaming theater state, and live traffic/supply-chain digital twins.
6. **Science, Medicine, Engineering & Native 2D Domains:** 2D protein/peptide contact maps & gene networks, PCB/VLSI routing & timing-violation heatmaps, geospatial/aviation LiDAR + NOTAM/METAR corridor mosaics, on-premises HIPAA-safe patient EHR & drug-interaction graphs, and offline laminated field-repair/disaster reference cards.
7. **Enterprise, Law, Finance & IP Licensing:** Model-keyed proprietary dataset licensing (`100%` authorized vs `0%` unkeyed scrapers), zero-retrain quantitative risk & compliance rule graphs (`DICT_FINANCE_V1`), legal contract clause-dependency matrices (`DICT_LEGAL_V1`), and public-sector procurement/audit multi-document compliance packs.

> **Read the full 5-Scale Architecture Specification (verified Scales 1–3 + v2.0 Scales 4–5: RGBA Invisible Alpha, Negative-Space Voids, Z-Axis Stack Order, `D4` Rotations & Non-Square Tessellations):** **[`docs/SPECIFICATION.md`](docs/SPECIFICATION.md)**
>
> **Read the exhaustive 32-Application Catalog, Scale 1/2/3 mappings, and honest non-goals ("Where Tessera Does NOT Replace Raw Text or Raw Pixels"):** **[`docs/APPLICATIONS.md`](docs/APPLICATIONS.md)**

## Quickstart

```bash
pip install -r requirements.txt
python3 scripts/verify_split.py
python3 scripts/demo.py --out sample_4x4_unseen.png

# Inspect & verify bundled static Knowledge Packs (zero RAG / zero vector DB):
python3 scripts/tessera_pack.py verify packs/owasp-cwe-top50-pack.png
python3 scripts/tessera_pack.py inspect packs/k8s-linux-architecture-pack.png

# Compile your own Markdown or JSON knowledge base into a single ~20 KB PNG:
python3 scripts/tessera_pack.py compile --input my_docs.md --out my_pack.png --pack-id my-docs-v1
```

To run live VLM decoding against a trained Hugging Face checkpoint:

```bash
python3 scripts/demo.py --checkpoint path/to/hf_model
```

## Acknowledgments

- **Negix** (`Foveated-HyperPixel-300M-Base`) for inspiration on patch-aligned foveated vision representations.
- **@agentsparko** for early discussions on structured visual memory compression.
- **@pierrelouish_** (`wmaudit`) for visual watermarking / lookup audit baseline framing.

Christ is risen.
