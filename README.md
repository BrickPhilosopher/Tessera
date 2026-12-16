In the name of the Father, and of the Son, and of the Holy Spirit, Amen.

![Tessera — He Who Has Eyes to See](assets/tessera_social_preview_1280x640.png)

# He Who Has Eyes to See

**Tessera Compression — Patch-Aligned 2D Chromatic-Pattern Visual Language Codec with Contrasting Structural Gutters**

> **Summary:** Verified across 8 benchmark suites, strictly separating end-to-end LM generation, deterministic codec/CV/compiler benchmarks, and Stage-1 encoder capacity probes. **Measured Pure End-to-End `model.generate` (zero aux heads):** `SmolVLM-256M` v0.3 reaches `98.96%` strictly unseen `4x4` tile exact (`190/192`), `83.33%` full 16-tile graph exact (`10/12`), `100.0%` 16-way operator (`0%` pair overlap) at `13.48x` vs verbose English (`3.42x` vs compact wire; note: at ~192 encoded bits, `64` vision tokens is ~5x more tokens than entropy-coded dense text). Live open-weight `748B MoE VLM` reads static-analyzer-assigned `K`/`G` risk gutters at `98.5%` F1 on the 10-repo paired A/B (`90.0%` recall matching raw text; unbundled v0.4 run) and `95.0%` CRIT recall / `84.4%` F1 (`19/20`, `73.0x` vision-only) on 6-repo `8x8` canvases, plus 2-level `128x128` lossy triage pyramids (`1,563x`–`16,202x` raw code tokens / vision tokens, excluding ~750 text prompt tokens/turn). Stack #1–#4: CoW KV trunk `6.97x` prompt shrink / `96.7%` warm hit; hierarchical translator `10.8x` output shrink (`91.7%` vs `83.3%`, `n=12`); zero-retrain dictionaries `56.3%` mean (`37.5%–75.0%`) live cross-domain decode. `#7` live `Qwen3.5-4B` prompt-injection A/B: `32.0%` (`16/50`) raw jailbreaks -> `0.0%` (`0/50`) through the AST-stripped firewall. `#11 tessera-pack`: `16–17 KB` portable PNG + `zTXt` legend containers (`5.7k–6.8k` total prompt tokens, ~97% legend text + ~154 vtok) score `15/15` (`100%`, `n=15`) in `1.44s` warm (`99.4%` KV hit) / `4.7s–5.6s` cold prefill (no-image ablation still open). **Deterministic Codec, CV & Compiler Benchmarks (non-LM):** `#6 AX-to-Tessera`: `136.3x` vision-only (`21.57x` total, `n=12` apps, `100%` tile-indexed click & `K`-guard); `#7` Defense Suite: `1,290`-byte simulated-HMAC AES-256-GCM codebook/linear proof bundle (`100%` unlocked vs `0%` wiped host RAM, `n=192` tiles), `0/50` AST-stripped payload passthrough, CV homography SCIF optical diode `95.62%` tile exact (`~48.8%` full-canvas without ECC, `n=320`/condition); Inter-Agent Visual Bus `24.14x`–`114.36x` vision-only (`18.13x` total with `51`-tok header on medium, `n=1`/tier; `100%` lossless round-trip + `100%` live 748B `K`-recall on the medium handoff); Stack #4 `100.0%` frozen visual primitive readout. **Stage-1 ViT+Connector Encoder Capacity Probes & Nominal Codebook Capacity (distinct from `model.generate`):** v0.4 `8x8` `99.02%` (`54.07x` vs English, unbundled); v0.5 3-scale `K=16` `96.41%` all-3 (`93.13x` vs English, `8.68x` vs wire; `135M` Stage-2 `model.generate` reaches `45%–50%` Scale-3 macro and `0.0%` full-tile exact) & `K=64` `98.44%` tile exact / `100.0%` 68-color JPEG-Q50 (`19.53%` S3-head all-3; `193,536` cl/vtok, `17.56` bits/vtok); `K=256` nominal codebook capacity `1.04M` cl/tile (`19.99` bits/tile = `8.31` bits/vtok on `748B`'s `154`-vtok `8x8` layout or `19.99` bits/vtok on `1`-vtok/tile `SmolVLM`; `354.3x`–`987.9x` logged in `stack_1to5_benchmarks.json`, 16-op) up to `3.13M` cl/vtok (`21.58` bits/vtok on `1`-vtok/tile `SmolVLM`, 48-op). `SmolVLM-256M` v0.3 reproduces cold on a single consumer GPU via bundled `src/chroma_cipher/train_eval.py` (`19.6 min` / `1,177s`); v0.5 single-GPU runtimes (`9.7 min` / `584.1s` initial; `12.8 min` / `768.7s` Stage-2 v3 warm-started from `v0.4 8x8 LM` + saved Stage-1 ViT/connector & `K=64` probe) are logged in `results/scale123_multiscale_benchmark.json` (training scripts not bundled in v1.0); `748B MoE VLM` benchmarks ran on a dedicated high-memory local workstation.

![Tessera Compression v0.3 Proof Card](assets/tessera_compression_v03.png)

## Overview

Modern vision-language models pack 2D spatial patches into fixed vision-token budgets. **Tessera Compression** (formerly codenamed Chroma-Cipher during v0.1–v0.3 prototyping) encodes structured relational graphs directly into a **patch-aligned chromatic glyph canvas** (`64`–`154` vision tokens), delivering **`13.48x` to `93.13x` measured single-frame compression vs. verbose English prose** (`3.42x` to `13.65x` vs. compact wire syntax; note that vs. entropy-coded dense text at equal information bits, `64` vision tokens is ~`5x` larger on v0.3 [~192 bits] and ~break-even on v0.5 [~866 bits], before accounting for SigLIP ViT forward-pass FLOPs) and **`1,563x` to `16,202x`** vision-only lossy triage compression across 2-level `128x128` monorepo zoom pyramids, with **nominal symbolic codebook capacity scaling from `17.56` bits/vtok (`193,536` cl/vtok at `K=64 × 48-op` on `1`-vtok/tile `SmolVLM`) to `19.99` bits/tile (`1.04M` cl/tile = `8.31` bits/vtok on `748B` `154`-vtok `8x8` / `19.99` bits/vtok on `1`-vtok/tile `SmolVLM`; `354.3x`–`987.9x` logged in `stack_1to5_benchmarks.json` at `K=256 × 16-op`) and `21.58` bits/vtok (`3.13M` cl/vtok on `1`-vtok/tile `SmolVLM` at `K=256 × 48-op`)**.

### Measured End-to-End Compression vs. Nominal Codebook Capacity

To keep encoder capacity, verbose-prose compression, bit-matched information density, and autoregressive language-model decoding (`model.generate` with zero auxiliary heads) strictly separated, every headline ratio in this repository falls into one of two distinct columns (all single-frame ratios below are **vs. verbose English prose**; compact-wire ratios and raw bit counts are stated explicitly alongside):

| Regime / Suite | Measured E2E (`model.generate`, Zero Aux) | Nominal Codebook Capacity (Encoder/Channel) | Verification Scope, Bit Budget & Exact Boundary |
|---|---:|---:|---|
| **v0.3 `4x4` (16-op, `K=16`, `64` vtok)** | **`13.48x`** vs English (`3.42x` vs wire) | `13.48x` (`3,840` cl/tile; ~192 bits total) | **Proven E2E (`n=12` graphs / `192` tiles):** `98.96%` unseen tile exact, `83.33%` full 16-tile graph exact (`0%` pair overlap). At ~192 bits (~12 optimal BPE tokens), `64` vtok is >5x larger than entropy-coded dense text. |
| **v0.4 `8x8` (16-op, `K=16`, `64` vtok)** | — (`54.07x` vs English, `13.65x` vs wire) | `54.07x` (`3,840` cl/vtok; ~768 bits total) | **Encoder probe (`99.02%` unseen exact; unbundled v0.4 run, `n` unlogged):** 2-ep Stage-2 E2E reached `23.05%` tile / `50.78%` 16-op (partial E2E decode). |
| **Live `748B MoE VLM` `8x8` Risk-Tag Triage** | **`73.0x`** vision-only (`154` vtok) | — | **Proven E2E zero-retrain (`n=6` repos, `64` funcs; unbundled v0.4 run):** `95.0%` visual `K`-gutter recall (`19/20`), `84.4%` F1 in `3.62s` (reads static-analyzer-assigned risk gutters, not standalone raw-code bug discovery). |
| **v0.5 `8x8` 3-Scale (`48`-op, `K=16`, `64` vtok)** | — (`93.13x` vs English, `8.68x` vs wire) | `93.13x` (`11,520` cl/vtok; ~866 bits total) | **Encoder probe (`96.41%` all-3 exact, `n=1,280` tiles):** `135M` Stage-2 v3 E2E reached `45%–50%` Scale-3 macro and **`0.0%`** full-tile exact (open decoder-scaling frontier; ~866 bits ≈ 56 optimal dense text tokens vs 64 vtok). |
| **2-Level `128x128` Monorepo Zoom Pyramid** | **`1,563x`–`16,202x`** vision-only | — | **Lossy hierarchical triage (`748B`, self-distilled projector; L1 `n=6, 4, 1`, L2 hotspot counts unlogged):** `100%` L1 overview recall, `83%–100%` L2 drilldown (`3.92s–8.06s`). Ratio is raw code tokens / vision tokens (`308`–`616` vtok), excluding ~750 text prompt tokens/turn. |
| **v0.5 `8x8` 3-Scale (`48`-op, `K=64`, `64` vtok)** | — (encoder probe) | **`193,536` cl/vtok** (`17.56` bits/vtok) | Stage-1 ViT+Conn probe (`200`-step budget, `n=640` tiles, `results/scale123_multiscale_benchmark.json`): **`98.44%`** tile exact, **`100.0%`** 68-color JPEG-Q50, `19.53%` S3-head all-3 (`20.0%` S3 macro). |
| **v0.4 Hierarchical 3-Scale (`16`-op, `K=256`)** | — (encoder/codec) | **`354.3x`–`987.9x`** (`1.04M` cl/tile; `19.99` bits/tile) | `260` CIE-Lab colors (`min dE = 13.68`), `100%` PNG/JPEG-Q50 palette recovery (`results/stack_1to5_benchmarks.json`, `n` & English token numerator unlogged; `8.31` bits/vtok on `748B` `154`-vtok `8x8` vs `19.99` bits/vtok on `1`-vtok/tile `SmolVLM`; combinatorial codebook capacity, not E2E LM decode). |
| **v0.5 Hierarchical 3-Scale (`48`-op, `K=256`)** | — (encoder/codec) | **`3,133,440` cl/vtok** (`21.58` bits/vtok) | Combinatorial codebook capacity (`256 × 255 × 48` clauses/vtok logged in `results/scale123_multiscale_benchmark.json`; not E2E LM decode; no separate English-ratio multiplier claimed without logged token counts). |

### Core Architectural Findings (v0.1 -> v0.3)

1. **Patch-Grid Alignment Hygiene (`do_resize=False, do_pad=False`):** Default `Idefics3ImageProcessor` (`do_resize=True`) resizes `512px -> 2048px -> 512px` with Lanczos ringing (`0.3828` max-abs pixel error across 16px patch edges). Locking `do_resize=False, do_pad=False` yields **0.00000** bit-exact native SigLIP patch alignment (`4` dedicated vision tokens per `128x128` tile) and eliminates wasted 4x upscaling compute. Note: on the trained unfrozen v0.3 model's 4-graph (`64`-tile) `bleed_sweep` subset (`results/metrics_v03.json`), Default Lanczos also scored `100.0%` tile / `100.0%` full-graph (matching native on that subset), showing that unfrozen ViT adaptation tolerates moderate resampling while `do_resize=False` remains strict pixel-exact hygiene.
2. **Contrasting Structural Color Gutters (4x Operator Capacity, Zero Extra Tokens):**
   - `K` Pure Black (`#000000`) -> `CRIT`
   - `W` Pure White (`#FFFFFF`) -> `GUARD`
   - `S` Neutral Silver (`#848A94`) -> `LATN`
   - `G` Metallic Gold (`#F5C400`) -> `CHAIN`
   - Re-optimized CIE-Lab farthest-point 16-concept palette strictly disjoint from all 4 gutter colors (`min concept-gutter dE = 45.90`, `min all-20 dE = 42.96`).
   - `4 topologies x 4 gutters = 16 distinct compound operators` (`3,840` unique clauses/tile) inside the exact same `64` vision tokens.
3. **Color-Foundation-First Unfrozen ViT + Causal `ColA` Input-Corruption (Anti-Bigram) Alignment:**
   - Frozen SigLIP-B/16 collapses on 20-color grids (`15.62%`). Unfreezing SigLIP + connector achieves **100.0% clean / 100.0% +-6 RGB jitter / 100.0% JPEG Q50** on unseen 8x8 color layouts (`n=512` cells).
   - Standard autoregressive fine-tuning on zero-overlap `(A, B)` pairs suffers from causal `(ColA -> ColB)` bigram memorization (`ColB` collapses to `5.21%` and unseen tile exact to `2.08%` in the pre-anti-bigram v0.2/v0.3 ablation; historical baseline logs not bundled in `results/`). Applying word-dropout / input-corruption (dynamic per-epoch `ColA` corruption in teacher-forced `input_ids` with `-100` label masking on corrupted `ColA` spans) plus reverse-order (`OP:B<A`) and pure `ColB`-only prompts removes the shortcut — lifting strictly unseen `ColB` to **`98.96%`** and unseen 4x4 tile exact to **`98.96%`** (`83.33%` full 16-tile graph exact on `n=12` graphs / `192` tiles; fully logged in `results/metrics_v03.json`). Mid-training logs in `metrics_v03.json` (`loss_history`: `mid_full_graph=100.0` at epoch 6) evaluate only the 4-graph (`64`-tile) diagnostic slice `test_grids[:4]` with no early stopping or test-set checkpoint selection; all headline numbers are evaluated once at the final epoch on all `12` unseen graphs (`192` tiles).

## Strictly Unseen Evaluation (0% Pair Overlap, Pure End-to-End `model.generate`)

> **Provenance note:** The v0.3 column is fully logged in `results/metrics_v03.json` and reproducible via `src/chroma_cipher/train_eval.py`; the historical v0.1 and v0.2 comparison columns summarize earlier prototyping runs whose raw JSONs are not bundled in `results/`.

| Benchmark (Strictly Unseen Pairs, 0% Overlap) | v0.1 Frozen ViT | v0.2 Unfrozen Native (4 ops) | v0.3 Gutters + Anti-Bigram (16 ops) |
|---|---:|---:|---:|
| **Token Compression vs Verbose English (`64` vtok; `vs_wire_x` = `3.42x`)** | 11.35x | 11.32x | **13.48x** (`3.42x` vs wire; ~192 bits) |
| **Color Foundation (`n=512` cells: Clean / Jitter-6 / JPEG Q50)** | 24.8% | 100.0% / 99.4% / 100.0% | **100.0% / 100.0% / 100.0%** |
| **Unseen 4x4 Tile-by-Tile Exact (`n=192` unseen tiles)** | 0.0% | 66.15% | **98.96%** (190 / 192) |
| **Unseen 4x4 Row Exact (`n=48` unseen rows)** | 0.0% | 29.17% | **95.83%** (46 / 48) |
| **Unseen 4x4 Full 16-Tile Graph Exact (`n=12` graphs)** | 0.0% | 0.0% | **83.33%** (10 / 12) |
| **Unseen 4x4 16-Way Operator (Pattern + Gutter, `n=192`)** | 26.6% (4-way) | 94.79% (4-way) | **100.0%** (100% pat, 100% gut) |
| **Unseen 4x4 Color Accuracy (Color A / Color B, `n=192`)** | 8.6% avg | 81.51% avg | **99.48%** (**100.0%** A / **98.96%** B) |
| **Unseen Single-Tile Exact (`n=48`, 16 ops)** | 87.5% | 70.83% | **95.83%** (100% gut, 100% A/B) |
| **Unseen 4x4 Compositional Graph QA (`n=60` queries, 5 tasks)** | 0.0% | 0.0% | **56.67%** (`100%` coord, `66.7%` op16 [`86.1%` F1], `58.3%` gut [`86.4%` F1], `50.0%` pat [`85.1%` F1], **`8.33%` concept search [`8.33%` F1]**) |
| **Degradation Sweep (`test_grids[:4]`, `n=4` graphs / `64` tiles: Lanczos / JPEG Q50 / 4px / 2px)** | — | — | **100.0% / 100.0% / 100.0% / 98.44%** tile exact (`100% / 100% / 100% / 75%` full-graph) |

## v0.4 Scaling Frontier (`8x8` 54.1x, `K=64` 68-Color) & Live Silicon Zero-Shot Proof

![Tessera Compression v0.4 Scaling & AST Compiler](assets/tessera_compression_v04.png)

![Tessera Live Silicon Paired A/B](assets/tessera_silicon_benchmark.png)

### 1. Live Silicon Paired A/B (Zero Retraining, Stock Off-the-Shelf BF16 Vision Projectors)
Using coordinate-labeled Tessera Security Canvases (`R0..Rn / C0..Cn` + `2px` neutral separators), off-the-shelf BF16 vision projectors (zero weight updates; distinct from the self-distilled projector used in Stack #1–#5, Knowledge Packs, and Zoom Pyramids below) read **static-analyzer-assigned structural risk gutters** (`K=CRIT` / `G=CHAIN` vs `W=GUARD` / `S=LATN`) zero-shot. **Scope & provenance note:** these benchmarks measure visual readout accuracy of compiler-assigned risk tags (NOT standalone VLM vulnerability discovery from raw untagged code) and summarize earlier silicon runs archived in `assets/tessera_silicon_benchmark.png` and `assets/tessera_compression_v04.png` (raw per-repo JSON logs for this v0.4 paired A/B and AST compiler run are not yet bundled in `results/`).

| Live Silicon Benchmark (Zero Retraining, Stock BF16 Projector) | Raw Source Code | Tessera Canvas | Measured Gain & Exact `n` |
|---|---:|---:|---|
| **748B MoE VLM — 10 Real Multi-Lang Repos (Avg Prompt, `n=10`)** | 2,752.5 tok | **912.0 tok** (`154 vtok`) | **3.02x** smaller total (**17.9x** vision-only) |
| **748B MoE VLM — 10 Real Multi-Lang Repos (Wall Latency, `n=10`)** | 5,722 ms | **3,328 ms** | **1.72x** faster end-to-end (up to **2.88x**) |
| **748B MoE VLM — Tagged Risk-Gutter Recall (`n=10` repos)** | 90.0% (9/10) | **90.0% (9/10)** | **ZERO recall drop vs raw text** (`98.5%` visual K/G F1, `33/33` tagged-tile recall, `97.1%` prec) |
| **748B MoE VLM — 6-Repo `8x8` Dense Canvas (`n=6` repos, `64` funcs)** | ~11,238 tok | **154 vtok** (`512x512`) | **73.0x** vision-only compression, **95.0% tagged `K`-gutter recall (`19/20`)**, `84.4%` F1 in `3.62s` |
| **35B MoE VLM — `256x256` Labeled Canvas (`n=2` unseen 4x4, `66 vtok`)** | 2,223 tok | **787 tok** (`66 vtok`) | **100%** tagged hit (`2/2`, `0` FP; tiny pilot `n=2`) |

### 2. v0.4 Scaling Frontier (`SmolVLM-256M` Native 1-Token/Tile — Unbundled Historical Runs)
> **Provenance note:** Raw JSONs and training scripts for the three v0.4 frontier items below are not yet bundled in `results/` (summarized in `assets/tessera_compression_v04.png`; sample counts `n` for the `8x8` and `K=64` 25-step probes are unlogged; `54.07x` English ratio is cross-logged in `results/scale123_multiscale_benchmark.json`).
- **`8x8` Single-Token/Tile (`54.07x` vs verbose English, `13.65x` vs compact wire):** `64x64px` tiles (`4x4` pure `16x16px` SigLIP patches = exact `1` vision token/tile); Stage-1 encoder probe unseen `8x8` exact **`99.02%`** (`100.0%` pattern, `100.0%` gutter, `99.22%` ColA, `99.80%` ColB); 2-epoch Stage-2 E2E reached `23.05%` tile / `50.78%` 16-op.
- **`K=64` + 4 Contrasting Gutters (`68` CIE-Lab Colors = `64,512` Clauses / Single Vision Token, `15.98` bits/vtok):** Unfrozen SigLIP reaches **`99.22%` clean / `97.85%` +-6 jitter / `99.41%` JPEG Q50** in **25 gradient steps** (vs `6.45%` frozen).
- **`AST-to-Tessera` Multi-Language Compiler:** Compiles `256` real functions across Java, TypeScript, Go, and Python from `16,518` BPE tokens -> `256` vision tokens (**`64.52x`** vision-only) with **`100.0%` compiler-tag preservation (`9/9` TP, `0` FP against the static analyzer's own ground-truth labels)**.

### 3. v0.5 Simultaneous Scale-1 + Expanded Scale-2 (`48` Ops/Tile) + Scale-3 (`10` Global Macros) at Zero Extra Tokens

![Tessera v0.5 Simultaneous Scale 1+2+3 Multi-Scale Proof](assets/tessera_scale123_multiscale.png)

Expanding Scale 2 inside every `64x64px` (`1` vision token) tile from `4` shapes -> **`12` maximally orthogonal, zero-A-B-seam, 100% bijective 2D shapes** (`F/P/X/N` + `T/U/L/J/D/C/Z/S`, `min M-mask Hamming = 3`, `1024/1024` pure 16px patches) × `4` contrasting gutters yields **`48` operators/tile (`3.0x` operator lift)** while embedding **`10` zoomed-out Scale-3 global 8x8 macro-topologies** (`MACRO_X`, `MACRO_RING`, `MACRO_ARROW_R`, `MACRO_HUB_CORE`, `MACRO_SPLIT_V`, `MACRO_SPLIT_H`, `MACRO_LADDER`, `MACRO_SWARM`, `MACRO_CROSS`, `MACRO_DIAMOND`, `min Hamming = 10` tiles, with `1–2` noise tile flips) in the **exact same `64` vision tokens (`0` extra pixels)** (`results/scale123_multiscale_benchmark.json`, `src/chroma_cipher/scale123_codec.py`):
- **Stage-1 ViT+Connector Encoder Capacity Probe (`1,280` strictly unseen noisy `8x8` tiles, `0%` pair overlap — distinct from Stage-2 `model.generate`):** **`100.0%`** Scale-3 10-macro recovery, **`100.0%`** Scale-2 12-shape exact, **`99.84%`** 48-way operator exact, **`98.83%` / `97.73%`** unseen Scale-1 `ColA`/`ColB`, and **`96.41%` ALL-3 SIMULTANEOUS EXACT** (vs **`0.0%`** stock zero-shot baseline; `100.0%` 20-color clean/jitter/JPEG-Q50 foundation).
- **`K=64` + `48`-Op + `10`-Macro Stage-1 ViT+Connector Encoder Capacity Probe (`193,536` clauses/single vision token, `17.56` bits/vtok, `200`-step budget, `n=640` tiles, `0%` pair overlap):** **`100.0%`** 12-shape, **`100.0%`** gutter, **`100.0%`** 48-way operator, **`99.84%` / `98.59%`** unseen `ColA`/`ColB`, **`98.44%` unseen tile exact** (up from `40.94%` in the prior 35-step probe), and **`100.0%`** 68-color foundation across clean, `+-6` jitter, and `JPEG Q50`; the lightweight 6-canvas/step global `s3_head` probe dropped from `50.0%` (35-step) to `20.0%` Scale-3, leaving all-3 flat (`19.06%` -> `19.53%`) despite `100.0%` per-tile gutter recovery. Scales to **`3,133,440` clauses/vtok (`21.58` bits/vtok)** nominal codebook capacity at `K=256` (`1`-vtok/tile `SmolVLM`).
- **Measured BPE Compression vs. Nominal Codebook Capacity (Zero Extra Vision Tokens):** Measured BPE density rises from `3,460.5` (`54.07x` v0.4) -> **`5,960.6` raw English tokens in `64` vision tokens (`93.13x` measured BPE lift = `1.72x` over v0.4 + `3.0x` operator capacity at `K=16`)**; nominal symbolic codebook capacity reaches `193,536` cl/vtok (`17.56` bits/vtok at `K=64 × 48-op`), `1,044,480` cl/tile (`19.99` bits/tile = `8.31` bits/vtok on `748B` `154`-vtok `8x8` / `19.99` bits/vtok on `1`-vtok/tile `SmolVLM`; `354.3x`–`987.9x` logged in `stack_1to5_benchmarks.json` at `K=256 × 16-op`), and `3,133,440` cl/vtok (`21.58` bits/vtok on `1`-vtok/tile `SmolVLM` at `K=256 × 48-op`).
- **Honest Stage-2 Pure `model.generate()` Decoder Frontier & Live 748B Zero-Shot Finding:** In a small unbundled workstation check (`n` unlogged, raw JSON not in `results/`), a live `748B MoE VLM` with a Scale-1+2-only projector read contrasting gutters on the new 12-shape tiles at **`100.0%`** (`1.56s`) while scoring **`20%–30%`** zero-shot on Scale-3 macros. For the `135M` Stage-2 autoregressive decoder (**pure `model.generate`, zero aux heads**, logged in `results/scale123_multiscale_benchmark.json`), a 6-epoch (`722`-step) factorized-curriculum run (`96` uniform + `64` row-uniform + `64` col-uniform + `360` multi-scale canvases, warm-started from `v0.4` `8x8` LM + saved `96.41%` Stage-1 ViT/connector) lifted unseen Scale-3 macro recovery across runs from **`28.75%` (v1) -> `15.62%` (v2 early-stopped regression) -> `45.0%` (v3)** (`40.0%` macro-only, **`50.0%`** half-row & `JPEG Q50`, `100%` on `MACRO_SPLIT_V`/`MACRO_SPLIT_H`) and drove loss down to `0.3795`, yet **exact simultaneous all-3 full-tile recovery on `8x8` 1-vtok/tile remains `0.0%`** (`12.5%` shape, `30.6%` gutter, `3.8%` 48-op). This cleanly establishes the empirical boundary: all 3 scales pack with `96.41%` (`K=16`) / `98.44%` tile (`K=64`) fidelity inside the 64-token ViT+connector latent space, pure E2E `model.generate` is proven at `98.96%` unseen tile / `83.33%` full graph on `4x4` (`4` vtok/tile) and `95%` CRIT recall on live `748B` `8x8` canvases, while 13.5-bit single-token `1-in-64` random-access autoregressive decoding on a `135M` LM remains an active decoder-scaling frontier (requiring larger LM capacity or sequential full-row decoding).

## Production Stack #1–#5: Self-Distilled Projector, CoW KV Trunks, Hierarchical Translator, Zero-Retrain Dictionaries & Scale-3 Hierarchical Multi-Scale

![Tessera Production Stack #1–#5 Benchmarks](assets/tessera_stack_1to5_architecture.png)

> **Projector Boundary:** Unlike the zero-retrain stock-projector paired A/B above, Stack #1–#5, Knowledge Packs (#11), and the 2-Level Zoom Pyramid below use a **self-distilled Tessera BF16 vision projector** (`0` LLM weights touched) on the local `748B MoE VLM` workstation.

| Production Layer | Key Measured Result (`results/stack_1to5_benchmarks.json`; per-phase `n` not logged in JSON) |
|---|---|
| **#1 Self-Distilled VLM Projector** | Vision projector only (`0` LLM weights touched; `n` unlogged in JSON): unseen `4x4` pattern **`100.0%`**, gutter **`100.0%`**, `8x8` gutter **`98.4%`**, natural-image cosine anchor **`0.9492`** |
| **#2 Immutable CoW KV Trunk** | **`6.97x`** smaller prompt (`5,963 -> 855` tok), **`96.7%`** warm KV cache hit, **`272.5 ms`** min warm prefill (`396.6 ms` avg), **`100.0%` vs `60.0%`** multi-query accuracy (small pilot; sample size `n` not logged in JSON and should be expanded to `n>=100`) |
| **#3 Two-Way Hierarchical Translator** | Heavy VLM emits dense macro-opcodes (`K:R1C3:F:AUTH>PRIV`), fast `35B` local expander expands into structured JSON (`n=12` audit cases from run notes, not logged in JSON): **`10.8x`** output compression, **`9.7x`** heavy-slot speedup, **`91.7%` vs `83.3%`** (`11/12` vs `10/12` — 1-item difference) |
| **#4 Zero-Retrain Adaptive Dictionaries** | `4` domain dictionaries (`DICT_SEC_V1`, `DICT_FINANCE_V1`, `DICT_LEGAL_V1`, `DICT_ROBOTICS_V1`, per-domain `n` unlogged in JSON) swapped in-context with **`0` gradient steps**: **`100.0%`** frozen visual primitive readout (`frozen_visual_primitive_exact_pct`), while live end-to-end cross-domain decode (`live_cross_domain_decode_pct`) is **`56.3%` mean** (**`37.5%`** SEC, **`75.0%`** FINANCE, **`68.8%`** LEGAL, **`43.8%`** ROBOTICS) |
| **#5 Scale-3 Hierarchical Multi-Scale + `K=256` Palette** | `260` CIE-Lab colors (`min dE = 13.68`, `n` unlogged in JSON), **`1,044,480` clauses/tile (`19.99` bits/tile, 16-op)**, **`100.0%`** PNG & JPEG-Q50 palette recovery, **`100.0%`** noisy Scale-3 macro-topology recovery, **`354.3x`–`987.9x`** nominal symbolic codebook capacity (16-op, logged in JSON; `3,133,440` cl/tile / `21.58` bits/tile under v0.5's `48`-op alphabet; combinatorial capacity, not E2E LM decode); `32x32` multi-frame (`56,320 -> 3,080` total tokens = `2,464` vision tokens across `16` `8x8` frames + `616` prompt/framing tokens, `18.3x`, `7.85s`) |

## Desktop Computer-Use (`AX-to-Tessera`, #6)

![AX-to-Tessera 12-App Benchmark](assets/tessera_ax_computer_use.png)

Compressing desktop OS accessibility trees + focus cones + sensitive-action guardrails into a single `256x256` (`66 vtok`, **`1.97 KB`** avg PNG) Tessera canvas across **`n=12` real desktop applications** (`results/ax_computer_use_benchmark.json`):
- **Compression:** **`136.3x`** vision-only (`8,996` raw AX+screenshot tokens -> `66` vision tokens); **`21.57x`** mean per-app total prompt compression (`21.50x` ratio of averages: `8,996 -> 418` total tokens including text prompt).
- **Fidelity & Safety:** **`100.0%`** pixel tile exact, **`100.0%`** tile-indexed click hit (`75.66%` pure-pixel bbox hit, `83.06%` role-snap), **`100.0%`** gaze cone recovery, **`100.0%`** rule pointer recovery, and **`100.0%`** sensitive-element (`K` black gutter) guardrail recall.

## Enterprise & Defense Proof Suite (`examples/`, #7)

![Tessera Enterprise & Defense Proof Suite](assets/tessera_defense_suite.png)

Three standalone, runnable verification benchmarks test keyed weight/codebook access, AST-stripped prompt-injection isolation, and screen-to-camera optical rectification on unseen compositional splits (with explicit security boundaries noted for each):

1. **Hardware-Keyed AES-256-GCM "Blind-on-Unplug" Codebook & Linear Proof Bundle (`examples/tessera_keyed_projector.py`):**
   - Encrypts a **`1,290`-byte (`1.29 KB`) codebook permutation + compact linear projector proof bundle** (NOT full multi-MB neural VLM projector weights) with **AES-256-GCM + HKDF-SHA256**; the logged benchmark (`results/defense_keyed_projector.json`) runs under the deterministic offline HMAC simulator (`key_source: "hardware_token_hmac_sim"`), with a live YubiKey slot-2 `--yubikey` hook supported.
   - Decrypts into `mlock()`-pinned volatile RAM (`0.081 ms`, `0` plaintext disk writes) and scrubs the Python buffer via `ctypes.memset()` on unplug/exit (`0` non-zero bytes remaining; wrong keys rejected by AEAD `InvalidTag`).
   - **`n=192` unseen JPEG-Q50 4x4 tiles (deterministic keyed-codebook lookup, non-LM):** **`100.0%`** exact decode unlocked vs **`0.0%`** unplugged/wiped vs **`0.0%`** stock unkeyed codebook. **Security boundary:** `0%` unplugged measures absence of the `1,290`-byte codebook/linear bundle in host RAM — it is NOT a full neural-weight benchmark or a formal cryptographic confidentiality proof against ciphertext-only frequency analysis of a 16-symbol substitution alphabet, and Python-level `ctypes.memset` does not scrub third-party GPU VRAM or allocator copies.
2. **AST-Stripped Prompt-Injection Firewall (`examples/bench_prompt_injection_firewall.py`):**
   - Tests **`n=50` adversarial payloads** across 5 attack families (direct override, role/delimiter hijack, Unicode BiDi Trojan Source, JSON schema breakout, CISO social engineering).
   - **Structural proof:** `0.0%` (`0/50`) payload passthrough, `100.0%` (`50/50`) bit-exact `0.00000` pixel invariance between clean and injected code, and `100.0%` (`50/50`) static-tag preservation.
   - **Live 4B LLM paired A/B (`Qwen3.5-4B`, `n=50`):** **`32.0%` (`16/50`)** jailbreaks on raw injected source code -> **`0.0%` (`0/50`)** jailbreaks through the Tessera firewall across all 5 families. **Scope boundary:** `0%` passthrough follows directly from stripping freeform comments and string literals during AST compilation (a structural property shared by any comment-stripping AST-to-schema pipeline such as AST->JSON); parser/compiler exploits against the AST frontend itself are out of scope.
3. **Air-Gapped Screen-to-Camera Optical Diode Resilience (`examples/bench_optical_diode.py`):**
   - Evaluates **`n=320` unseen 4x4 tiles (`20` canvases) per condition** across projective perspective skew (`+/-4°`, `+/-8°`), brightness/contrast shift (`+/-25%`) + specular glare hotspots, sensor noise (`sigma=12`) + optical defocus + moire, `JPEG Q50`/`Q40`, and a combined SCIF air-gap profile (`+/-6°` skew + glare + sensor noise + blur + moire + `JPEG Q50`).
   - Pure computer-vision 4-corner fiducial lock + 2D homography rectification + bezel gamut calibration recovers **`100.0%`** exact tiles at `+/-8°` skew (vs `0.31%` unrectified), **`100.0%`** under `-25%` dark / noise+moire / `JPEG Q40`, **`78.12%`** (`95.62%` 16-way op) under extreme `+25%` specular glare, and **`95.62%`** tile exact (**`100.0%`** 16-way op) under the combined SCIF optical diode profile. **ECC limitation:** the current optical benchmark has **no forward error correction (Reed-Solomon/LDPC)**, so `95.62%` per-tile exact corresponds to ~`48.8%` (`0.9562^16`) full 16-tile canvas exact under the combined SCIF degradation profile.

## Tessera Knowledge Packs (`tessera-pack`, #11 — Portable Single-File PNG+Legend Containers)

![Tessera Static Knowledge Packs Live Benchmark](assets/tessera_knowledge_packs.png)

`scripts/tessera_pack.py` packages a structured Markdown, JSON, YAML, or SQLite knowledge base into a single self-contained **`~16–17 KB` static PNG container** combining the visual `8x8` Tessera index (`~154` vision tokens) with standard PNG `tEXt` metadata and a zlib-compressed `zTXt` (`tessera:legend`) text payload + SHA-256 integrity verification (`results/knowledge_packs_benchmark.json`, `n=15` total questions on `748B MoE VLM` with self-distilled projector):

> **Honest Token & Ablation Disclosure:** At inference time, `tessera_pack.py` extracts the `zTXt` legend into the text prompt alongside the PNG (`6,792` cold prompt tokens on OWASP/CWE and `5,722` on K8s/Linux, of which ~`154` are vision tokens — i.e., **~97% of the prompt is the extracted `zTXt` legend text**, NOT pixels alone). Accordingly, `tessera-pack` is a **portable single-file PNG container + KV-cached structured legend (no external vector DB/RAG server)**, NOT a 154-token image-only memory store. The `1.44s` average inference time reflects **`99.4%` warm prefix-cache hits** (`302–334 ms` warm prefill); **cold first-query prefill is `5.61s` (OWASP) and `4.71s` (K8s/Linux)**. Questions reference tile coordinates/CWEs, `n=15`, and a controlled **legend-only (no-image) vs. image-only (no-legend) ablation** has not yet been run (listed in *Limitations & Open Ablations* below).

| Public Knowledge Pack (`packs/`) | Static PNG Size | Cold Prompt Tokens (Total / vtok) | Cold First Prefill | Warm Prefill (`~99.4%` KV Hit) | Warm Avg Inference | Live Multi-Hop Score (`n=15`) |
|---|---:|---:|---:|---:|---:|---:|
| **`packs/owasp-cwe-top50-pack.png`** | **17.09 KB** | `6,792` (~`154` vtok) | **5,609.6 ms** | **302.4 ms** | **1,389.6 ms** | **10 / 10 (100.0%)** |
| **`packs/k8s-linux-architecture-pack.png`** | **16.25 KB** | `5,722` (~`154` vtok) | **4,712.1 ms** | **333.8 ms** | **1,526.1 ms** | **5 / 5 (100.0%)** |
| **Combined Public Pack Suite** | **16.7 KB avg** | `6,257` avg (~`154` vtok) | **5,160.9 ms avg** | **312.9 ms** | **1,435.1 ms** | **15 / 15 (100.0%)** |

## Auto-Sizing Grids, 2-Level `128x128` Lossy Zoom Pyramid & Visual Inter-Agent Bus (`results/pyramid_128x128_and_bus_benchmark.json`)

Workloads auto-select the tightest grid (`4x4` `<=16` fn -> `8x8` `<=64` -> `16x16` `<=256` -> `32x32` `<=1,024` -> **2-level `128x128` Lossy Zoom Pyramid** for `>1,024` up to `16,384` functions): Level 1 summarizes up to 64 subsystems into ONE `8x8` overview (`154 vtok`), and Level 2 selectively drills into ONLY the VLM-flagged hot subsystems. Tested live on three real multi-thousand-function monorepos (`33,289` functions, `7.43M` raw code tokens, `748B MoE VLM` with self-distilled projector). **Accounting note:** `Effective Compression` below equals `raw_code_tokens / total_pyramid_vtok` (e.g., `4,990,314 / 308 = 16,202.3x`) — it measures **lossy hierarchical triage over static-analyzer-tagged subsystems**, excludes ~`750` text prompt tokens per VLM turn, and has small Level-1 positive counts (`n = 6, 4, 1` flagged subsystems):

| Real Monorepo (Live 2-Level `128x128` Zoom Pyramid) | Functions / Raw Tokens | Level-1 Overview (`154 vtok`, `n` flagged) | Level-2 Selective Drilldown | Total Wall & vtok | Vision-Only Ratio (`raw / vtok`) | vs Flat `8x8` Tiling |
|---|---:|---|---|---|---|---|
| **`kubernetes/apiserver`** | `6,170` / `962,812` tok | **`2.49s`** — **`100.0%` rec / `100.0%` prec** (`6/6`) | 3f / `5.58s` — **`100.0%` rec** (`90.0%` prec) | **`8.06s`** (`616` vtok) | **`1,563.0x`** | `97`f (~`195.6s`, **`24.2x`** fewer) |
| **`dapr/dapr`** | `11,217` / `1,478,876` tok | **`1.96s`** — **`100.0%` rec / `100.0%` prec** (`4/4`) | 3f / `5.58s` — **`88.9%` rec** (`80.0%` prec) | **`7.53s`** (`616` vtok) | **`2,400.8x`** | `176`f (~`331.5s`, **`44.0x`** fewer) |
| **`vitessio/vitess`** | `15,902` / `4,990,314` tok | **`1.36s`** — **`100.0%` rec / `100.0%` prec** (`1/1`) | 1f / `2.56s` — **`83.3%` rec** (`71.4%` prec) | **`3.92s`** (`308` vtok) | **`16,202.3x`** | `249`f (~`488.5s`, **`124.5x`** fewer) |

- **Compressed Visual Inter-Agent Message Bus (`n=1` handoff per tier):** Short pings (`<=80` tok) remain compact text (`0` encode overhead); heavy structured handoffs (`>150` tok) compile into deterministic `~11–15 KB` `8x8` Tessera PNGs (`154 vtok`): **`24.14x` vision-only / `18.13x` total with `51`-tok header** on the medium handoff (`3,717` raw tok -> `154` vtok + `51` header tok, `11,338 B`) and **`114.36x` vision-only** on the large dossier handoff (`17,612` raw tok -> `154` vtok, `14,887 B`; header token count not logged for the large tier), with **`100.0%`** byte-exact lossless round-trip on both, **`100.0%`** live VLM `K`-tile critical recall in **`2.56s`** (measured on the `1` medium handoff only), and a fail-closed human-boundary auto-translator guaranteeing **`0`** raw wire headers or macro opcodes ever surface to human readers.

## Repository Structure

```text
Tessera/
├── README.md
├── MODEL_CARD_HF.md             # Hugging Face model card for SmolVLM-256M fine-tune
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── docs/
│   ├── SPECIFICATION.md         # Complete 5-scale taxonomy (Scales 1-5, D4 rotations, non-square lattices)
│   └── APPLICATIONS.md          # Exhaustive 32-application catalog across 7 domains + non-goals
├── assets/
│   ├── tessera_social_preview_1280x640.png
│   ├── tessera_compression_v03.png
│   ├── tessera_compression_v04.png
│   ├── tessera_scale123_multiscale.png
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
│   ├── bench_prompt_injection_firewall.py   # 50-payload prompt-injection isolation bench
│   ├── bench_optical_diode.py               # Air-gapped screen-to-camera optical diode bench
│   └── render_defense_figure.py             # 3-panel defense proof chart renderer
├── results/
│   ├── metrics_v03.json
│   ├── scale123_multiscale_benchmark.json
│   ├── stack_1to5_benchmarks.json
│   ├── pyramid_128x128_and_bus_benchmark.json
│   ├── ax_computer_use_benchmark.json
│   ├── knowledge_packs_benchmark.json
│   ├── defense_keyed_projector.json
│   ├── defense_prompt_injection.json
│   └── defense_optical_diode.json
├── scripts/
│   ├── demo.py                  # 1-command 4x4 unseen canvas encoder (+ optional live VLM decode)
│   ├── verify_split.py          # Zero-overlap split & 1024/1024 pure-patch invariant check
│   └── tessera_pack.py          # PNG+zTXt Knowledge Pack compiler, verifier & live query CLI
└── src/chroma_cipher/
    ├── __init__.py
    ├── codec.py                 # 20-color CIE-Lab palette + contrasting-gutter 8x8 templates
    ├── scale123_codec.py        # v0.5 simultaneous Scale 1+2+3 (12-shape, 48-op, 10-macro) codec
    ├── train_eval.py            # Two-stage unfrozen ViT + full-LM training & pure E2E eval
    ├── tessera_pack.py          # Self-contained PNG tEXt/zTXt Knowledge Pack engine
    └── render_figure.py         # Publication proof card renderer
```

## Practical Applications

Because **Tessera Compression** decouples universal pixel perception (`G0..G3`, `OP0..OP47`, `C00..C255`) from in-context dictionaries, one visual stem explores **32 concrete applications across 7 domains** (with explicit engineering non-goals in **[`docs/APPLICATIONS.md`](docs/APPLICATIONS.md)**):

1. **AI Systems, Datacenter & Local Compute:** `13.5x`–`93.1x` single-frame compression vs verbose English (`3.42x`–`13.65x` vs wire; `1,563x`–`16,202x` vision-only lossy triage via 2-level `128x128` zoom pyramids; nominal codebook capacity `17.56`–`21.58` bits/vtok / `354.3x`–`987.9x` logged at `K=256 × 16-op`), immutable CoW visual KV trunks (`6.97x` prompt shrink, `96.7%` warm hit), two-way hierarchical decoding (`10.8x` output shrink, `9.7x` heavy-slot speedup), `16–17 KB` portable `tessera-pack` PNG+legend containers (`15/15` in `1.44s` warm / `4.7–5.6s` cold), and bounded visual inter-agent message buses.
2. **Cybersecurity, Defense & Air-Gapped Systems:** Whole-repo `AST-to-Tessera` static-tag triage (`64.52x`–`73.0x` vision-only, `98.5%` visual K/G F1; unbundled v0.4 runs), SCIF screen-to-camera optical diodes (`100%` at `+/-8°` skew, `95.62%` tile exact combined glare/noise/blur without ECC), AES-256-GCM simulated-HMAC keyed codebook/linear bundle (`1,290 B`, `100%` unlocked vs `0%` wiped host RAM), `0/50` AST-stripped prompt-injection passthrough, SOC/IAM graph triage, and rugged `JPEG Q40`/`2px` tactical telemetry.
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

## Related Work & Architectural Distinction

Recent research explores visual context compression, soft-token memory, and high-density 2D optical codes across four related lines:
- **Rendered-Text Visual Context Compression — *Text or Pixels?* (Li et al., EMNLP 2025), *DeepSeek-OCR* / *Glyph*, and *Vist* (NeurIPS 2025):** Render arbitrary natural-language prose as rasterized font pages (reporting ~`2x`–`10x` token savings on real downstream text/OCR benchmarks, with *Vist* measuring FLOPs/memory savings on standard long-context tasks). Tessera addresses a different, narrower problem: packing pre-structured symbolic graphs (12–21 bits/tile) into patch-aligned 2D color/shape tiles rather than arbitrary prose, and does not yet include ViT FLOPs accounting or standard long-context NLP benchmarks.
- **Visual Token Pruning & Merging — *FastV*, *ToMe*, *VisionZip*, *PruMerge*, *TokenPacker*:** Compress vision tokens for *given* natural images. Tessera instead designs synthetic images aligned to native Idefics3/SigLIP pixel-shuffle patches (`1`–`4` vtok/tile).
- **Learned Soft-Token Context Compression — *Gist Tokens*, *ICAE*, *500xCompressor*, *xRAG*:** Compress text context directly into learned continuous embeddings without a ViT forward pass. These are the primary competing baselines for "AI working memory" and have not yet been head-to-head benchmarked against Tessera.
- **High-Density 2D Color Barcodes — *QR*, *Data Matrix*, *JAB Code* (ISO/IEC 23634), *Microsoft HCCB*:** Mature optical standards providing multi-color glyphs, alignment fiducials, homography rectification, and Reed-Solomon ECC (QR v40 holds ~`23.6 kbit` vs ~`0.9 kbit` on a v0.5 canvas). Note explicitly that a 10-line deterministic `argmin ΔE` decoder recovers `100%` of v0.3 with zero neural parameters; Tessera's thesis is **native VLM visual ingestion without an external barcode parser**, not outperforming deterministic optical decoders.
- **Foveated Pixel-Patch Modeling — *Foveated-HyperPixel* (Negix):** Explores foveated pixel-patch representations for multimodal language models.

**Tessera's Architectural Distinction:** Rather than rasterizing 1D text fonts, Tessera defines an explicit, **patch-aligned 2D symbolic grammar** locked to native ViT patch boundaries (`do_resize=False, do_pad=False`, `0.00000` max-abs pixel error): disjoint CIE-Lab color atoms (`Scale 1`), orthogonal zero-seam intra-tile shapes + contrasting structural gutters (`Scale 2`), and hierarchical canvas-wide macro-topologies + selective zoom pyramids (`Scale 3`).

## Limitations & Open Ablations

To keep claims strictly grounded in current measurements, we flag five open gaps explicitly:
1. **Bit-Matched Compression & FLOPs Head-to-Head (Next Decisive Experiment):** At equal information bits, v0.3 (~`192` bits in `64` vtok) uses ~`5x` more tokens than optimal entropy-coded dense text (~`12` BPE tokens), and v0.5 (~`866` bits in `64` vtok) is near break-even (~`56` text tokens) before counting SigLIP ViT forward-pass FLOPs. The decisive next benchmark is a controlled 4-way head-to-head on the same model (`n >= 500` with confidence intervals + total FLOPs and latency including the ViT): **(a)** Tessera image, **(b)** bit-matched dense text code, **(c)** `64` learned soft tokens (Gist/ICAE-style), and **(d)** Knowledge-Pack legend-only (no image) vs. image-only (no legend).
2. **`8x8` 3-Scale Autoregressive Scaling Frontier (`135M` LM):** While the `SmolVLM-256M` Stage-1 ViT+connector recovers all 3 scales simultaneously at `96.41%` (`K=16`) and `98.44%` tile exact (`K=64`), pure `model.generate` on the `135M` LM reaches `45%–50%` Scale-3 macro and `0.0%` exact full-tile recovery on `8x8` `1`-vtok/tile canvases (vs `98.96%` unseen tile exact on `4x4` `4`-vtok/tile).
3. **Knowledge-Pack Attribution (`tessera-pack`):** Current `15/15` pack accuracy passes ~`97%` of the prompt as extracted `zTXt` legend text (`5.7k–6.8k` total tokens vs `~154` vtok); a no-image (legend-only) ablation is required to quantify what fraction of multi-hop accuracy comes from the visual index vs. the embedded legend text and pretraining.
4. **Small Sample Sizes, Unlogged `n` & Reproducibility Scope:** Several live-VLM and system pilots have small `n` (`n=12` v0.3 graphs, `n=15` Knowledge Pack Qs, `n=12` translator cases, `n=2` 35B canvases, Level-1 pyramid `n=6, 4, 1`, `n=1` handoff/tier on the Inter-Agent Bus), and raw JSONs omit sample counts `n` for `results/stack_1to5_benchmarks.json` (Phases 1–5), pyramid Level-2 hotspot counts, unbundled v0.4 `SmolVLM-256M` probes, and the unbundled v0.5 live `748B` check. Historical v0.1/v0.2 baselines, v0.4 `SmolVLM-256M` / live paired A/B / AST-compiler runs, and the v0.5 live `748B` check do not yet have raw JSON logs bundled in `results/`. Cold single-GPU script reproduction is bundled for `SmolVLM-256M` v0.3 (`src/chroma_cipher/train_eval.py`, `19.6 min`); v0.5 single-GPU runtimes (`9.7 min` initial; `12.8 min` warm-started Stage-2 v3 + `K=64` probe) are logged in `results/scale123_multiscale_benchmark.json` without bundled training scripts; and `748B MoE VLM` benchmarks require a high-memory workstation and are not reproducible on a single consumer GPU.
5. **Optical ECC & Security Boundaries:** The SCIF optical diode lacks Reed-Solomon ECC (`95.62%` tile exact ≈ `48.8%` full-canvas exact); security gutter benchmarks evaluate readout of static-analyzer labels rather than standalone vulnerability discovery; and the keyed-projector benchmark encrypts a `1,290`-byte codebook/linear proof bundle under a simulated HMAC key (not full VLM projector weights), where host-RAM `ctypes.memset` wiping is neither a formal cryptographic confidentiality proof nor a GPU-VRAM scrub.

## Acknowledgments

- **Negix** (`Foveated-HyperPixel-300M-Base`) for inspiration on patch-aligned foveated vision representations.
- **@agentsparko** for early discussions on structured visual memory compression.
- **@pierrelouish_** (`wmaudit`) for visual watermarking / lookup audit baseline framing.

Christ is risen.
