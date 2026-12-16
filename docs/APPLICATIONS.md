In the name of The Father, and of The Son, and of The Holy Spirit, Amen.

# Tessera Compression — Practical Applications Catalog

**32 Concrete Real-World Applications Across 7 Domains, Grounded in Measured Primitives & Explicit Non-Goals**

Modern Vision-Language Models (VLMs) process 2D image patches in parallel into dense visual tokens far more compactly than 1D text tokenizers serialize relational graphs. **Tessera Compression** aligns a structured, three-scale chromatic grammar directly onto native ViT patch boundaries (`do_resize=False, do_pad=False`, `0.00000` max-abs pixel error), decoupling universal pixel perception from swappable in-context domain dictionaries.

This catalog documents **32 distinct, non-overlapping applications** across 7 technical pillars. Every entry separates verified repository benchmarks (**`[Benchmarked]`**) from direct architectural extensions built on the same primitives (**`[Architecture Extension]`**), specifies the exact bottleneck, maps what Scale 1, Scale 2, and Scale 3 carry, and states the grounded benefit. The final section explicitly defines where Tessera should **not** be used.

---

## Quick Reference: The Three Visual Scales & Core Primitives

| Primitive | Capacity & Measured Properties | Role in Applications |
|---|---|---|
| **Scale 1 — Micro Atoms** | `K=16` (`min dE = 42.96`), `K=64` (`100.0%` clean/jitter/JPEG-Q50 in v0.5 `scale123_multiscale_benchmark.json`; `99.22%`/`99.41%` in unbundled 25-step v0.4), or `K=256` (`260` CIE-Lab colors, `min dE = 13.68`, `100.0%` PNG & JPEG-Q50, `n` unlogged) disjoint concept colors | Encodes ordered entity, asset, control, or state pairs `(Color A, Color B)` inside pure single-color ViT patches |
| **Scale 2 — Meso Operators & Contrasting Gutters** | `4` base topologies (`X`, `F`, `N`, `P`) up to `12` zero-A/B-seam topologies (`48` operators) x `4` contrasting structural gutters: `K` Black (`#000000`, critical/unmitigated), `W` White (`#FFFFFF`, guarded/nominal), `S` Silver (`#848A94`, latent/watch), `G` Gold (`#F5C400`, escalation/chain) | Encodes exact directional relation + severity/policy state inside the same `1`–`4` vision tokens/tile (`3,840` to `1,044,480` clauses/tile [`19.99` bits/tile, 16-op `K=256`] and up to `3,133,440` clauses/tile [`21.58` bits/tile, 48-op `K=256`]) |
| **Scale 3 — Macro Canvas Topologies** | Global spatial arrangements across `4x4`, `8x8`, `16x16`, or `32x32` grids (`MACRO_RING`, `MACRO_X`, `MACRO_ARROW_R`, `MACRO_HUB_CORE`, `MACRO_SPLIT_V/H`, `MACRO_LADDER`, `MACRO_SWARM`, `MACRO_CROSS`, `MACRO_DIAMOND`) | Encodes whole-system regimes at zero extra vision tokens (`93.13x` vs verbose English / `8.68x` vs wire at `K=16` on Stage-1 encoder probe; `135M` Stage-2 E2E reaches `45%–50%` S3 macro and `0.0%` full-tile exact; nominal codebook capacity `17.56` bits/vtok at `K=64×48-op` (`1`-vtok/tile `SmolVLM`), `19.99` bits/tile [`8.31` bits/vtok on `748B` `154`-vtok `8x8` / `19.99` bits/vtok on `1`-vtok/tile `SmolVLM`; `354.3x`–`987.9x` logged] at `K=256×16-op`, and `21.58` bits/vtok at `K=256×48-op`) |
| **Zero-Retrain Dictionaries** | In-context domain mappings (`DICT_SEC_V1`, `DICT_FINANCE_V1`, `DICT_LEGAL_V1`, `DICT_ROBOTICS_V1`) swapped with `0` gradient steps: `100.0%` frozen visual primitive fidelity / `56.3%` mean (`37.5%–75.0%`) live cross-domain decode | Reuses one frozen visual stem across arbitrary industries and evolving schemas |
| **Container & Security Layer** | `tessera-pack` self-contained `~16–17 KB` PNG (`tEXt` + zlib `zTXt` legend + SHA-256; ~97% prompt is extracted legend text); AES-256-GCM + HKDF-SHA256 `mlock()` RAM `1,290`-byte simulated-HMAC codebook/linear proof bundle; 4-corner fiducial optical-diode homography | Zero-RAG distribution, hardware-keyed access revocation, prompt-injection immunity, and physical screen/print reading |

---

## Summary Index (32 Applications)

| # | Pillar | Application | Status | Primary Compression / Security Property |
|---:|---|---|---|---|
| 1 | AI Systems | KV-Cache & Quadratic Attention Compression | `Benchmarked` | `13.5x` proven E2E v0.3 vs English (`3.42x` vs wire; ~192 bits); `54.07x`–`93.13x` Stage-1 probes; `17.56–21.58` bits/vtok (`354.3x`–`987.9x` logged 16-op) nominal codebook |
| 2 | AI Systems | Immutable CoW Visual KV Trunks | `Benchmarked` | `6.97x` prompt shrink (`5,963->855` tok); `96.7%` warm KV hit; `272.5 ms` min prefill (`n` unlogged) |
| 3 | AI Systems | Two-Way Hierarchical Semantic Decoding | `Benchmarked` | `10.8x` output compression; `9.7x` heavy-slot speedup (`91.7%` vs `83.3%`, `n=12` from notes) |
| 4 | AI Systems | Portable Single-File Knowledge Packs (`tessera-pack`) | `Benchmarked` | `16–17 KB` PNG+`zTXt` legend (`5.7k–6.8k` total tok, ~97% legend); `15/15` (`n=15`) in `1.44s` warm / `4.7–5.6s` cold |
| 5 | AI Systems | Compressed Visual Inter-Agent Message Buses | `Benchmarked` | `24.14x`–`114.36x` vision-only (`18.13x` medium w/ `51`-tok header, `n=1`/tier, `11–15 KB` PNG); `100%` lossless & `100%` live `K`-recall on medium (`2.56s`); `0`-leak human-boundary English |
| 6 | Cyber & Defense | Whole-Repo `AST-to-Tessera` Security Auditing | `Benchmarked` | `64.52x` AST / `73.0x` 64-func canvas; `98.5%` visual K/G F1 (unbundled v0.4 runs) |
| 7 | Cyber & Defense | Air-Gapped SCIF Optical Diodes | `Benchmarked` | `100.0%` at `+/-8°` skew; `95.62%` tile exact combined SCIF (~`48.8%` full-canvas w/o ECC) |
| 8 | Cyber & Defense | Hardware-Keyed "AI YubiKey" / Neural HSM | `Benchmarked` | `0.081 ms` `mlock()` decrypt (`1,290 B` sim-HMAC codebook/linear bundle); `100.0%` unlocked vs `0.0%` wiped RAM |
| 9 | Cyber & Defense | Architectural Prompt-Injection Firewall | `Benchmarked` | `0.0%` (`0/50`) passthrough; `0.0%` vs `32.0%` live LLM jailbreaks |
| 10 | Cyber & Defense | SOC / SIEM / Cloud-IAM & Network Graph Triage | `Architecture Extension` | Thousands of IAM/firewall rules in `64`–`154` vtok; macro-breach shapes |
| 11 | Cyber & Defense | Rugged Low-Bandwidth Tactical, Drone & Satcom Telemetry | `Benchmarked` | `100.0%` JPEG Q40/Q50 & `4px` survival; `98.44%` at `2px` (`64x` fewer px) |
| 12 | Robotics & IoT | Physical Printed Tessera Tags for Robots & AR Glasses | `Architecture Extension` | 1-inch offline sticker; inherits optical fiducial & glare recovery |
| 13 | Robotics & IoT | Multi-Camera & Video Scene-Graph Compression | `Architecture Extension` | Multi-camera / 30s semantic state collapsed into `66`–`154` vtok |
| 14 | Robotics & IoT | JEPA + Tessera Spatial-Symbolic Robotics Memory Bus | `Architecture Extension` | Unified vision-token bus pairing continuous dynamics with `DICT_ROBOTICS` |
| 15 | Robotics & IoT | Industrial PLC, SCADA & Smart-Grid Edge Compression | `Architecture Extension` | 64–256 control loops in one air-gapped frame; zero text-injection vector |
| 16 | Robotics & IoT | Offline Assistive Environment Memory for Smart Glasses | `Architecture Extension` | On-device `SmolVLM-256M` spatial & safety recall with zero cloud upload |
| 17 | Desktop & SWE | Desktop & Mobile Computer-Use Agents (`AX-to-Tessera`) | `Benchmarked` | `136.3x` vision compression (`1.97 KB` PNG); `100%` click & `K` guard |
| 18 | Desktop & SWE | CI/CD Diff & Monorepo Call-Graph Impact Pyramids | `Benchmarked` | 2-level `128x128` lossy triage pyramid on `6k–15.9k` fn repos (`1,563x`–`16,202x` raw/vtok excl. text prompt, `100%` L1 rec/prec `n=6,4,1`, `3.92s–8.06s`, `24x–124x` fewer frames) |
| 19 | Desktop & SWE | Database Schema, Lineage & Microservice Trace Frames | `Architecture Extension` | Multi-MB DDL + OpenTelemetry spans distilled into `64`–`154` vtok |
| 20 | Desktop & SWE | Datacenter Rack & Cluster Fault Mosaics | `Architecture Extension` | Native 2D rack/fabric coordinates for sub-second thermal/GPU/NIC triage |
| 21 | Games & Sim | Offline World-State-to-Tessera for Game NPCs | `Architecture Extension` | Factions, map, quests & memory in `66` vtok for low-latency local GPU AI |
| 22 | Games & Sim | Real-Time RTS, Grand-Strategy & Wargaming State | `Architecture Extension` | Native 2D theater geometry (`MACRO_RING` encirclement, supply cuts) |
| 23 | Games & Sim | Physics, Traffic & Supply-Chain Digital Twins | `Architecture Extension` | Live spatio-temporal graph states compressed for LLM-in-the-loop control |
| 24 | Science & Med | Bio-Compute: Protein Contact Maps & Gene Networks | `Architecture Extension` | Preserves 2D residue/regulatory locality in `64`–`256` vtok |
| 25 | Science & Med | Hardware / EDA: PCB/VLSI Routing & Timing Heatmaps | `Architecture Extension` | Unifies `(x, y)` die/board coordinates with DRC/crosstalk/IR-drop graphs |
| 26 | Science & Med | Geospatial, Aviation & Maritime Corridor Mosaics | `Architecture Extension` | LiDAR terrain + NOTAM/METAR/TFR conflicts packed for narrowband EFBs |
| 27 | Science & Med | Clinical On-Premises EHR, Drug-Interaction & ICU Graphs | `Architecture Extension` | 100% local hospital inference; polypharmacy & sepsis cascades in `<154` vtok |
| 28 | Science & Med | Offline Field-Repair, Maritime & Disaster Reference Cards | `Architecture Extension` | `15–50 KB` static manuals or laminated optical cards for zero-net ops |
| 29 | Enterprise & IP | Model-Keyed Proprietary Knowledge & Dataset Licensing | `Benchmarked` | `100.0%` authorized decode vs `0.0%` unkeyed scraper opacity |
| 30 | Enterprise & IP | Quantitative Finance, Risk & Order-Book Rule Graphs | `Architecture Extension` | Zero-retrain `DICT_FINANCE_V1`; real-time limit & contagion cascades |
| 31 | Enterprise & IP | Legal Contract Clause-Dependency & Compliance Matrices | `Architecture Extension` | Zero-retrain `DICT_LEGAL_V1`; cross-clause overrides & statutory conflicts |
| 32 | Enterprise & IP | Public-Sector Procurement & Multi-Document Audit Graphs | `Architecture Extension` | Cross-document RFP, grant & regulatory compliance graphs in static PNGs |

---

## Pillar 1: AI Systems, Datacenter & Local Compute

### 1. KV-Cache & Quadratic Attention Compression for Multi-Agent Swarms & Long-Horizon Memory `[Benchmarked]`
- **Bottleneck Today:** Self-attention scales quadratically ($O(N^2)$) with sequence length while KV-cache memory scales linearly ($O(N)$) per active request. Long-horizon coding, research, and multi-agent swarms exhaust GPU VRAM on consumer desktop GPUs and rack servers, slashing batch concurrency and inflating per-token API spend.
- **Tessera Encoding:**
  - *Scale 1:* Recurring entities, tool outputs, memory records, and state predicates map to disjoint CIE-Lab concept pairs (`K=16`, `K=64`, or `K=256`).
  - *Scale 2:* Inside-tile geometric operators (`F`, `X`, `P`, `N`, expandable to 12 shapes) encode causal dependencies, conflicts, and parallel states; contrasting gutters (`K/W/S/G`) encode priority, verification status, or failure severity.
  - *Scale 3:* Spatial placement across `4x4`, `8x8`, `16x16`, or `32x32` grids represents subsystem partitioning and macro-level execution state.
- **Grounded Benefit:** Measured end-to-end compression vs. verbose English prose (pure `model.generate`, zero aux heads): `13.48x` on `4x4` (`3.42x` vs compact wire; `64` vtok, `98.96%` unseen tile exact on `n=192` tiles; note at ~192 encoded bits this is >5x more tokens than entropy-coded dense text before ViT FLOPs), `73.0x` vision-only compression on live 748B MoE VLM `8x8` risk-tag canvases (unbundled v0.4 run), and `1,563x`–`16,202x` vision-only lossy triage across 2-level `128x128` zoom pyramids (excluding ~750 text prompt tokens/turn). Stage-1 encoder probes measure `54.07x` (`13.65x` vs wire, unbundled v0.4 `8x8`, `99.02%` encoder / `23.05%` 2-ep E2E) and `93.13x` (`8.68x` vs wire, v0.5 `8x8` `K=16`, `96.41%` encoder / `45%–50%` S3 macro & `0.0%` full-tile E2E on `135M` LM). Nominal symbolic codebook capacity scales from `17.56` bits/vtok (`193,536` cl/vtok at `K=64` × 48-op, `1`-vtok/tile `SmolVLM`) to `19.99` bits/tile (`1.04M` cl/tile = `8.31` bits/vtok on `748B` `154`-vtok `8x8` / `19.99` bits/vtok on `1`-vtok/tile `SmolVLM`; `354.3x`–`987.9x` logged in `stack_1to5_benchmarks.json` at `K=256` × 16-op) and `21.58` bits/vtok (`3.13M` cl/vtok at `K=256` × 48-op, `1`-vtok/tile `SmolVLM`) (`results/metrics_v03.json`, `results/stack_1to5_benchmarks.json`, `results/scale123_multiscale_benchmark.json`).

### 2. Immutable Copy-on-Write (CoW) Visual KV Trunks `[Benchmarked]`
- **Bottleneck Today:** Swarms running dozens of parallel queries against the same large repository, policy corpus, or telemetry baseline repeatedly prefill identical text prefixes or maintain bloated, fragmented KV caches that evict under memory pressure.
- **Tessera Encoding:**
  - *Scale 1 & Scale 2:* Shared domain knowledge compiles into canonical, deterministic Tessera PNG frames pinned at prefix offset `0`. Because pixel-aligned inputs produce identical patch embeddings on every call, KV-cache prefix hashing stays stable across workers.
  - *Scale 3:* Multiple thematic trunks (architecture, security rules, runtime topology) sit as compact visual blocks in the immutable prefix; only the short natural-language question changes per request.
- **Grounded Benefit:** Measured in `results/stack_1to5_benchmarks.json` (`phase2_cow_kv_trunk`): `6.97x` smaller total prompt (`5,963 -> 855` tokens), `96.7%` average warm KV-cache hit rate, `272.5 ms` minimum warm prefill (`396.6 ms` avg), and `100.0%` vs `60.0%` multi-query accuracy compared to raw text baselines (small pilot; sample size `n` not logged in JSON).

### 3. Two-Way Hierarchical Semantic Decoding (Breaking Memory-Bandwidth Decode Walls) `[Benchmarked]`
- **Bottleneck Today:** Large autoregressive models are strictly memory-bandwidth-bound during token generation: every output token requires streaming model weights across HBM/unified memory. Having a heavyweight frontier or 700B-class reasoning model emit verbose English explanations or repetitive JSON schemas wastes expensive slot time.
- **Tessera Encoding:**
  - *Input (Read):* Heavy VLM ingests the compressed `64`–`154` vision-token Tessera canvas.
  - *Output (Write):* Instead of verbose prose, the heavy VLM emits dense hierarchical macro-opcodes referencing exact Scale 1/2/3 coordinates (e.g., `K:R1C3:F:AUTH>PRIV`). A fast, lightweight local expander (`35B` MoE or smaller) deterministically expands those opcodes against the active dictionary into full human-readable reports or strict JSON.
- **Grounded Benefit:** Measured in `results/stack_1to5_benchmarks.json` (`phase3_hierarchical_translator`, `n=12` cases): `10.8x` heavy-model output token compression, `9.7x` heavy-slot wall-clock speedup, and `91.7%` vs `83.3%` (`11/12` vs `10/12`, a 1-item gap).

### 4. Portable Single-File Knowledge Packs (`tessera-pack`) `[Benchmarked]`
- **Bottleneck Today:** Giving an LLM reliable mastery over static technical knowledge (API docs, security standards, cloud architectures, compliance handbooks) conventionally requires standing up vector databases, chunking pipelines, embedding models, and rerankers—introducing deployment complexity, retrieval blind spots on multi-hop questions, and stale indexes.
- **Tessera Encoding:**
  - *Scale 1:* Canonical domain concepts, CWEs, API endpoints, or subsystem primitives.
  - *Scale 2:* Multi-hop chains, prerequisites, mitigations, and failure relations encoded via `X/F/N/P` + `K/W/S/G` gutters.
  - *Scale 3:* Domain clusters arranged spatially across the mosaic, bundled into a single `~16–17 KB` static PNG containing standard `tEXt` metadata, zlib-compressed `zTXt` (`tessera:legend`), and a SHA-256 integrity digest (`scripts/tessera_pack.py`).
- **Grounded Benefit & Honest Scope:** Measured on two public packs (`results/knowledge_packs_benchmark.json`, `n=15` total questions): `owasp-cwe-top50-pack.png` (`17.09 KB`, `6,792` cold prompt tokens [~97% extracted `zTXt` legend + ~154 vtok], `10/10` multi-hop accuracy, `5.61s` cold prefill, `302.4 ms` warm prefill, `1.39s` warm avg inference) and `k8s-linux-architecture-pack.png` (`16.25 KB`, `5,722` cold prompt tokens, `5/5`, `4.71s` cold prefill, `333.8 ms` warm prefill, `1.53s` warm avg inference)—combined `15/15` (`100.0%`) in `1.44s` warm avg (`99.4%` KV hit) without an external RAG server or vector DB. Note: this is a portable PNG+legend container (NOT a 154-token image-only store), and a legend-only (no-image) ablation has not yet been run.

### 5. Compressed Visual Inter-Agent Message Buses & Deterministic Checkpoints `[Benchmarked]`
- **Bottleneck Today:** Multi-agent orchestrators exchanging long JSON transcripts, tool traces, and scratchpads suffer quadratic context bloat, runaway token costs, and lossy handoffs as intermediate agents summarize away critical constraints.
- **Tessera Encoding:**
  - *Scale 1:* Task IDs, artifact states, resource locks, and assigned worker lanes.
  - *Scale 2:* Handoff states (blocked, racing, verified, escalated) with `K` (hard blocker/failure), `G` (dependency chain), `S` (in-progress watch), `W` (verified complete).
  - *Scale 3:* Global swarm execution graph showing bottleneck lanes or completed phases.
- **Grounded Benefit:** Measured in `results/pyramid_128x128_and_bus_benchmark.json` (`n=1` handoff per tier): short pings (`<=80` tok) remain compact text (`0` encode overhead), while heavy structured handoffs (`>150` tok) compile into `~11–15 KB` `8x8` PNGs (`11,338 B` / `14,887 B`, `154` vtok): `24.14x` vision-only (`18.13x` total with `51`-tok header) at `3,717` raw tok and `114.36x` vision-only at `17,612` raw tok (header tokens unlogged for large tier), with `100.0%` lossless round-trip on both, `100.0%` live `K`-tile critical recall (`2.56s`, measured on the `1` medium handoff only), and `0` raw opcode leaks at the human boundary.

---

## Pillar 2: Cybersecurity, Defense & Air-Gapped Systems

### 6. Whole-Repo `AST-to-Tessera` Visual Security & Trust-Boundary Auditing `[Benchmarked]`
- **Bottleneck Today:** Raw source code buries subtle cross-file taint paths, missing authorization checks, and TOCTOU races beneath thousands of tokens of syntax boilerplate, causing LLM reviewers to hit context limits or miss high-severity findings in large multi-language repositories.
- **Tessera Encoding:**
  - *Scale 1:* Static AST/dataflow extraction maps untrusted sources (HTTP params, deserializers, archive paths, IPC inputs) and sensitive sinks (SQL/JPQL, shell exec, privilege mutations, metadata URLs) to concept colors.
  - *Scale 2:* Directional taint flows (`F`), auth bypasses (`X`), race windows (`P`), and boundary escapes (`N`) render with `K` (unmitigated CRIT), `G` (multi-hop CHAIN), `S` (LATN), or `W` (GUARD) gutters.
  - *Scale 3:* Whole-repository trust-boundary posture surfaces systemic patterns (`MACRO_RING` perimeter gaps, `MACRO_HUB_CORE` central auth compromise).
- **Grounded Benefit:** Verified `64.52x` AST vision-only compression (`16,518 -> 256` vtok across 256 functions in Java, TypeScript, Go, and Python with `100.0%` preservation of static-analyzer ground-truth tags, `9/9` TP). Live zero-shot 748B MoE VLM paired A/B (`n=10` repos) achieves `98.5%` visual K/G F1 (`33/33` tagged-tile recall, `97.1%` precision), `90.0%` (`9/10`) target recall matching raw text at `1.72x`–`2.88x` lower wall latency, and `73.0x` vision-only compression (`95.0%` tagged `K`-gutter recall `19/20`, `84.4%` F1 in `3.62s`) on 64-function `8x8` canvases. **Scope & provenance:** measures visual readout of compiler-assigned risk tags rather than standalone raw-code vulnerability discovery; raw JSON logs for these unbundled v0.4 silicon/AST runs are archived in `assets/tessera_silicon_benchmark.png` and `assets/tessera_compression_v04.png` (not yet in `results/`).

### 7. Air-Gapped SCIF Optical Diodes (Screen-to-Camera Cross-Domain Transfer) `[Benchmarked]`
- **Bottleneck Today:** Transferring structured intelligence, alerts, or telemetry across air-gapped security enclaves without physical copper/fiber cables or removable USB media requires expensive bespoke optical diodes or fragile QR-code carousels that fail under off-axis camera skew, screen glare, and moire interference.
- **Tessera Encoding:**
  - *Scale 1, 2 & 3:* High-margin CIE-Lab palette and contrasting gutters encode full relational intelligence graphs directly into a single patch-aligned frame surrounded by 4-corner fiducial markers and a bezel gamut-calibration strip (`examples/bench_optical_diode.py`).
  - *Receiver Pipeline:* Pure computer-vision 4-corner fiducial lock + 2D homography rectification + per-frame gamut calibration restores the exact canvas before VLM ingestion.
- **Grounded Benefit:** Measured across `320` unseen `4x4` tiles per regime (`results/defense_optical_diode.json`): `100.0%` exact tile recovery at `+/-4°` and `+/-8°` perspective skew (vs `0.31%` unrectified), `100.0%` under `-25%` dark shift, sensor noise (`sigma=12`) + optical defocus + moire, and `JPEG Q40`, `78.12%` tile exact (`95.62%` 16-way operator) under extreme `+25%` specular glare, and `95.62%` tile exact (`100.0%` 16-way operator) under the combined SCIF optical diode profile (**ECC note:** without Reed-Solomon ECC, `95.62%` tile exact corresponds to ~`48.8%` full 16-tile canvas exact).

### 8. Hardware-Keyed "AI YubiKey" / Neural HSM Access Control `[Benchmarked]`
- **Bottleneck Today:** Standard model weights and plaintext vector stores remain permanently readable once copied or left mounted on an unattended workstation; physical key removal does not instantly revoke neural comprehension of stored domain graphs.
- **Tessera Encoding:**
  - *Crypto Layer:* In the runnable proof benchmark (`examples/tessera_keyed_projector.py`, `results/defense_keyed_projector.json`), a **`1,290`-byte (`1.29 KB`) codebook permutation + compact linear projector proof bundle** (NOT full multi-MB neural VLM projector weights) is encrypted at rest with **AES-256-GCM + HKDF-SHA256** under a **simulated hardware-token HMAC key** (`key_source: "hardware_token_hmac_sim"`, with a live YubiKey slot-2 `--yubikey` hook supported).
  - *Volatile Execution:* The decrypted `1,290`-byte bundle loads into `mlock()`-pinned host RAM with zero plaintext disk writes and Python-level `ctypes.memset()` scrubbing on unplug or exit.
- **Grounded Benefit & Security Boundary:** Measured on `192` unseen JPEG-Q50 `4x4` tiles (`results/defense_keyed_projector.json`, deterministic keyed-codebook lookup): `0.081 ms` RAM unlock, `0` plaintext disk writes, `0` non-zero host buffer bytes post-wipe, `InvalidTag` AEAD rejection on wrong keys, and `100.0%` exact decode unlocked vs `0.0%` unplugged/wiped vs `0.0%` stock unkeyed codebook. **Boundary:** `0%` unplugged reflects absence of the `1,290`-byte codebook/linear bundle in host RAM (not full neural-weight encryption, not cryptographic resistance against frequency analysis on a 16-symbol alphabet, and Python `memset` does not scrub third-party GPU VRAM).

### 9. AST-Stripped Prompt-Injection Firewall for Untrusted Data & Tool Handoffs `[Benchmarked]`
- **Bottleneck Today:** LLMs processing untrusted text (third-party source code, inbound emails, scraped web pages, customer tickets, CI logs) concatenate instructions and untrusted strings into a single 1D token stream, exposing models to direct overrides, role/delimiter hijacks, Unicode BiDi Trojan Source attacks, and JSON schema breakouts.
- **Tessera Encoding:**
  - *Closed-Grammar Channel:* A deterministic compiler strips freeform comments and string literals and extracts strictly typed relational facts into a finite chromatic canvas (`K` colors x `16`–`48` operators x `4` gutters).
  - *Scale 1/2/3 Preservation:* Static security or operational tags pass through untouched while injected prose, comments, and BiDi control characters vanish at compile time.
- **Grounded Benefit & Boundary:** Measured across `n=50` adversarial payloads spanning 5 attack families (`examples/bench_prompt_injection_firewall.py`, `results/defense_prompt_injection.json`): `0.0%` (`0/50`) payload passthrough, `100.0%` (`50/50`) bit-exact `0.00000` pixel invariance between clean and injected inputs, `100.0%` static-tag preservation, reducing live `Qwen3.5-4B` jailbreaks from `32.0%` (`16/50`) on raw text to `0.0%` (`0/50`) through the Tessera firewall. **Boundary:** `0%` passthrough is a structural property of stripping comments/strings during AST compilation (shared by AST-to-JSON pipelines); attacks targeting the AST parser itself are out of scope.

### 10. SOC / SIEM / Cloud-IAM Graph & Network-Topology Anomaly Compression `[Architecture Extension]`
- **Bottleneck Today:** Cloud IAM policies, Kubernetes RBAC manifests, VPC/firewall tables, and SIEM alert streams routinely exceed tens of thousands of JSON lines, burying multi-hop privilege escalation paths and east-west lateral movement inside alert fatigue.
- **Tessera Encoding:**
  - *Scale 1:* Principals, service accounts, subnets, storage buckets, and identity providers (`K=64` or `K=256`).
  - *Scale 2:* `AssumeRole`, `Allow`, `Egress`, and `Bind` edges framed in `K` (public wildcard/unscoped admin), `G` (multi-hop escalation path), `S` (stale/over-provisioned grant), or `W` (least-privilege guarded).
  - *Scale 3:* Macro-breach geometry (`MACRO_RING` perimeter misconfiguration, `MACRO_LADDER` cross-tier lateral movement, `MACRO_HUB_CORE` central identity-provider compromise).
- **Grounded Benefit:** Packs thousands of IAM/firewall rules into `64`–`154` vision tokens (extending the verified `16.25 KB` Kubernetes/Linux RBAC `tessera-pack` container that scored `5/5` multi-hop accuracy in `1.53s` warm KV-cached inference / `4.71s` cold prefill, where `5,722` total prompt tokens are ~`97%` extracted `zTXt` legend text + ~`154` vtok; no-image ablation open), enabling continuous autonomous SOC posture triage with zero prompt-injection exposure from attacker-controlled log fields.

### 11. Rugged Low-Bandwidth Tactical, Drone & Satellite Telemetry `[Benchmarked]`
- **Bottleneck Today:** Contested RF links, narrowband satcom, LoRa mesh networks, and subsea acoustic channels cannot carry HD video or verbose JSON mission telemetry under high packet loss, severe bitrate caps, and aggressive lossy compression.
- **Tessera Encoding:**
  - *Scale 1:* Friendly/hostile/neutral asset classes, sensor contacts, fuel/battery/comms states, and waypoint types.
  - *Scale 2:* Threat vectors, intercept paths, jamming corridors, and clearance boundaries with `K/G/S/W` urgency gutters.
  - *Scale 3:* Immediate theater-level posture (`MACRO_SWARM`, `MACRO_ARROW_R`, `MACRO_SPLIT_V`) legible even under extreme downscaling.
- **Grounded Benefit:** Separately verified across deterministic CV optical decoding (`100.0%` tile exact under `JPEG Q50` and `JPEG Q40`, `n=320` unseen tiles, `results/defense_optical_diode.json`) and `SmolVLM-256M` pure E2E LM decoding (`100.0%` tile & full-graph exact under `JPEG Q50` and `4px` bilinear downscaling, and `98.44%` tile exact / `75.0%` full-graph exact down to `2px` cells [`64x` fewer pixels than `512x512`] on the `n=4`-graph / `64`-tile sweep in `results/metrics_v03.json`), fitting structured mission snapshots into `~1–3 KB` frames over kilobit-scale links.

---

## Pillar 3: Robotics, Embodied AI, Vision & IoT

### 12. Physical Printed Tessera Tags ("QR Codes on Steroids" for Robots, Factories & AR Glasses) `[Architecture Extension]`
- **Bottleneck Today:** Conventional QR codes store small URLs or flat ASCII strings that require network lookups or rigid schema parsers; human-readable machine plaques and binders cannot be absorbed instantly by mobile robots, warehouse pickers, or AR smart glasses operating offline.
- **Tessera Encoding:**
  - *Physical Container:* A 1-inch printed, anodized, or laser-etched Tessera badge framed by 4-corner optical fiducials and a gamut-calibration border.
  - *Scale 1:* Part classes, voltage/pressure ratings, chemical hazards, and required tooling.
  - *Scale 2:* Lockout-tagout interlocks, assembly sequences (`F`), incompatible pairings (`X`), and live hazard boundaries (`K` = lethal/energized, `W` = safe touch/guarded, `G` = multi-step shutdown chain).
  - *Scale 3:* Machine family or emergency state class recognizable from across an aisle.
- **Grounded Benefit:** Delivers complete offline equipment specs, wiring relations, and safety interlocks in a single camera glance directly into the robot's vision tokens, inheriting the optical diode suite's measured `100.0%` `+/-8°` skew rectification and `95.62%` glare/noise/blur resilience.

### 13. Multi-Camera & Video Scene-Graph-to-Tessera Compression `[Architecture Extension]`
- **Bottleneck Today:** Feeding 4–8 synchronized RGB cameras (mobile manipulators, autonomous vehicles, warehouse security arrays) or 30 seconds of video directly into a VLM generates `5,000`–`30,000+` visual tokens per second, exhausting edge GPU VRAM and destroying closed-loop reaction times.
- **Tessera Encoding:**
  - *Edge Front-End:* Lightweight real-time object/pose/tracking detectors extract structured entity-relation tuples per camera or temporal window.
  - *Scale 1:* Tracked object classes, human actors, manipulators, and spatial zones.
  - *Scale 2:* Relative kinematics and interactions (approaching, grasping, occluding, crossing safety perimeter) framed in `K` (collision/safety breach), `G` (multi-actor handover chain), `S` (watch/occluded), `W` (clear).
  - *Scale 3:* Top-down spatial scene layout or temporal anomaly trajectory across a single `66`–`154` vision-token frame.
- **Grounded Benefit:** Collapses multi-camera or multi-second semantic state by `50x`–`200x` in vision tokens (`~2 KB` per frame), enabling long-horizon episodic memory and continuous high-level reasoning on constrained edge hardware.

### 14. JEPA + Tessera Unified Spatial-Symbolic Memory Bus for Humanoid & Mobile Robotics `[Architecture Extension]`
- **Bottleneck Today:** Continuous latent world models (JEPA-family predictors) excel at short-horizon physical dynamics and spatial geometry, while symbolic planners excel at multi-step task goals, permissions, and safety invariants. Bridging them through natural-language text prompts introduces high tokenization latency and hallucinated constraint drift.
- **Tessera Encoding:**
  - *Scale 1 & Scale 2:* Symbolic task goals, object affordances, tool preconditions, and hard safety rules compile under `DICT_ROBOTICS_V1` (`100.0%` frozen visual primitive readout / `43.8%` live end-to-end cross-domain decode with `0` gradient steps in `results/stack_1to5_benchmarks.json`; per-domain `n` unlogged).
  - *Scale 3:* Workspace task phase and safety envelope topology, injected as `64` vision tokens alongside continuous visual/proprioceptive latents inside the same multimodal token stream.
- **Grounded Benefit:** Eliminates text serialization overhead between high-level symbolic executives and low-level visuomotor policies while keeping hard safety rules visually invariant and prompt-injection-free.

### 15. Industrial PLC, SCADA & Smart-Grid Edge State Compression `[Architecture Extension]`
- **Bottleneck Today:** Manufacturing lines, substations, water plants, and HVAC chillers stream hundreds of Modbus/OPC-UA sensor and breaker registers per second; feeding raw CSV/JSON dumps into an LLM for fault triage floods context windows and misses cross-loop cascades.
- **Tessera Encoding:**
  - *Scale 1:* Paired sensor/actuator subsystems (pressure, temperature, current, valve, breaker, VFD).
  - *Scale 2:* Control-loop state, interlock bypass (`X`), oscillation/race (`P`), and load transfer (`F`) framed in `K` (trip/fault), `G` (cascading overload), `S` (drift warning), `W` (nominal).
  - *Scale 3:* Plant-wide fault geometry (`MACRO_LADDER` cascading breaker trip, `MACRO_HUB_CORE` main bus fault, `MACRO_SPLIT_H` upstream supply outage).
- **Grounded Benefit:** Compresses `64`–`256` industrial control loops into a single `64`–`256` vision-token snapshot (`~2–5 KB`), runnable 100% air-gapped on an industrial edge node with strict immunity against malformed or spoofed SCADA text metadata.

### 16. Offline Assistive Environment Memory for Low-Vision Smart Glasses `[Architecture Extension]`
- **Bottleneck Today:** Wearable assistive smart glasses operate under strict battery, thermal, and connectivity limits; streaming continuous first-person video to cloud APIs adds seconds of round-trip latency, monthly subscription costs, and home privacy exposure.
- **Tessera Encoding:**
  - *Static Packs:* Pre-compiled `~15 KB` home/office/transit layout packs plus micro-printed Tessera tags on breaker panels, appliances, and medication containers.
  - *Scale 1/2/3:* Spatial landmarks, appliance controls, dosage/allergy warnings (`K` critical, `W` safe), and step-by-step operating sequences decoded locally by a `SmolVLM-256M`-class edge model.
- **Grounded Benefit:** Sub-second, zero-cloud, zero-API-cost assistive recall that keeps domestic environments strictly private on-device.

---

## Pillar 4: Desktop Computer Use & Software Engineering

### 17. Ultra-Low-Latency Desktop & Mobile Computer-Use Agents (`AX-to-Tessera`) `[Benchmarked]`
- **Bottleneck Today:** GUI computer-use agents conventionally feed full 1080p screenshots plus raw OS accessibility trees (`6,000`–`13,000+` tokens per step), causing sluggish multi-second action loops, high API bills, and dangerous misclicks on destructive controls (send, delete, transfer funds).
- **Tessera Encoding:**
  - *Scale 1:* UI element roles, action types, and semantic targets extracted directly from the OS accessibility tree.
  - *Scale 2:* Element interactivity, focus/hierarchy relations, user gaze cones, and taught rule pointers framed in contrasting gutters—specifically tagging every irreversible/sensitive control with a `K` (pure black) guardrail gutter.
  - *Scale 3:* Spatial viewport mapping inside a `256x256` (`66` vtok, `1.97 KB` avg PNG) grid.
- **Grounded Benefit:** Measured across 12 real desktop applications (`results/ax_computer_use_benchmark.json`, deterministic codec/AX benchmark): `136.3x` vision-only compression (`8,996 -> 66` vtok; up to `191.08x` on Xcode and `200.09x` on Blender), `21.57x` mean per-app total prompt compression (`21.50x` ratio of averages: `8,996 -> 418` tokens), `100.0%` pixel tile exact, `100.0%` tile-indexed click hit (`75.66%` pure-pixel bbox, `83.06%` role-snap), `100.0%` gaze cone recovery, `100.0%` rule pointer recovery, and `100.0%` sensitive-element (`K` gutter) guardrail recall.

### 18. CI/CD Diff & Monorepo Call-Graph Impact Maps (`128x128` 2-Level Zoom Pyramids) `[Benchmarked]`
- **Bottleneck Today:** Large pull requests in `10,000+`-function monorepos alter shared interfaces whose downstream effects span dozens of services; raw git diffs truncate distant callers and burn review tokens on formatting churn.
- **Tessera Encoding:**
  - *2-Level Pyramid:* Level 1 (`8x8` overview, `154` vtok) maps up to 64 subsystems; Level 2 selectively drills into ONLY VLM-flagged hot subsystems.
  - *Scale 1:* Caller/callee signatures, data schemas, and test targets.
  - *Scale 2:* Breaking contract change (`X`), concurrency race (`P`), taint/nullability flow (`F`), and boundary violation (`N`) with `K` (untested breaking caller), `G` (transitive downstream impact), `S` (indirect watch), `W` (covered by passing tests).
  - *Scale 3:* Repository-wide regression pattern (shared library blast vs isolated feature).
- **Grounded Benefit:** Measured live across 3 real monorepos (`33,289` functions, `7.43M` raw code tokens, `results/pyramid_128x128_and_bus_benchmark.json`): `1,563x`–`16,202x` vision-only lossy triage ratio (`308`–`616` vtok excluding ~750 text prompt tokens/turn; `100%` L1 rec/prec with `n=6,4,1`, `83%–100%` L2 recall in `3.92s–8.06s`, `24x–124x` fewer frames than flat `8x8` tiling), complementing the `32x32` multi-frame run (`56,320 -> 3,080` total tokens = `2,464` vtok across `16` frames + `616` prompt/framing tokens, `18.3x`, `7.85s` in `results/stack_1to5_benchmarks.json`).

### 19. Database Schema, Data-Lineage & Distributed Microservice Trace Compression `[Architecture Extension]`
- **Bottleneck Today:** Production incident triage and migration planning require correlating hundreds of SQL tables, ETL jobs, message queues, and nested OpenTelemetry spans—megabytes of JSON/DDL that overflow context windows and obscure root-cause fan-out.
- **Tessera Encoding:**
  - *Scale 1:* Microservices, database tables, caches, queues, and ETL stages (`K=64` or `K=256`).
  - *Scale 2:* Foreign-key constraints, RPC calls (`F`), lock contention (`P`), retry amplification, and schema drift (`X`) framed in `K` (deadlock/5xx outage), `G` (cascading timeout chain), `S` (elevated p99 latency), `W` (healthy).
  - *Scale 3:* Distributed failure topology (`MACRO_CROSS` message-bus stall, `MACRO_HUB_CORE` primary DB lock, `MACRO_ARROW_R` cascading retry storm).
- **Grounded Benefit:** Distills megabytes of DDL and distributed trace trees into a single `64`–`154` vision-token diagnostic canvas for sub-2-second incident root-cause localization.

### 20. Datacenter Rack & Cluster Fault Mosaics (Thermal, Power, Fabric & GPU Health) `[Architecture Extension]`
- **Bottleneck Today:** Training and inference clusters generate continuous telemetry across thousands of GPUs, HBM stacks, optical transceivers, PDUs, and liquid-cooling manifolds; flattening physical 2D rack layouts into 1D log streams hides spatially correlated hardware failures.
- **Tessera Encoding:**
  - *Native Coordinates:* Physical rack columns and node rows map directly to canvas `(R, C)` tiles.
  - *Scale 1:* Component domain pairs (GPU/HBM/NIC/PDU/coolant loop).
  - *Scale 2:* Degradation operator (`P` collective straggler, `F` thermal bleed, `X` link flap) framed in `K` (uncorrectable ECC / link down), `G` (job-wide AllReduce stall), `S` (thermal throttle), `W` (nominal).
  - *Scale 3:* Physical failure geometry (`MACRO_SPLIT_V` PDU rack-column outage, `MACRO_SPLIT_H` top-of-rack switch fault).
- **Grounded Benefit:** Preserves true physical datacenter geometry in `64`–`256` vision tokens so lightweight cluster-ops VLMs isolate correlated fabric, power, or cooling faults in milliseconds.

---

## Pillar 5: Video Games & Real-Time Simulation

### 21. Offline World-State-to-Tessera for Emergent AAA & Indie Game NPCs `[Architecture Extension]`
- **Bottleneck Today:** Running LLM-driven NPCs locally on a player's desktop GPU alongside a real-time 3D renderer leaves minimal VRAM and strict sub-100 ms latency budgets; serializing world maps, faction standings, inventories, quests, and episodic memories into `2,000+` text tokens stalls frame pacing and makes cloud API costs unviable for single-player titles.
- **Tessera Encoding:**
  - *Scale 1:* NPCs, factions, locations, items, quests, and player reputation predicates (`K=64` or `K=256`).
  - *Scale 2:* Social and narrative operators (ally, rival, owes debt, witnessed crime, patrolling, trading) framed in `K` (hostile/urgent threat), `G` (active quest chain), `S` (suspicious/rumor), `W` (peaceful/trusted).
  - *Scale 3:* Regional faction control, weather/time-of-day regime, or active town crisis encoded across the grid.
- **Grounded Benefit:** Compresses rich per-NPC world state into `66` vision tokens (`~1.5–2 KB` rendered directly in RAM—matching the `AX-to-Tessera` frame budget), enabling fast local GPU inference for truly emergent, zero-cloud, zero-subscription NPCs.

### 22. Real-Time RTS, Grand-Strategy & Wargaming Tactical State Compression `[Architecture Extension]`
- **Bottleneck Today:** Strategy games and military/emergency wargames unfold over 2D spatial theaters with overlapping supply corridors, terrain choke points, fog-of-war, and multi-domain forces; converting 2D maps into 1D coordinate text strips away spatial adjacency and blows token budgets.
- **Tessera Encoding:**
  - *Scale 1:* Unit compositions, terrain types, supply hubs, and diplomatic factions.
  - *Scale 2:* Tactical maneuvers (flanking, encirclement, supply interdiction, fortification) with `K` (breached/collapsed sector), `G` (active offensive spearhead), `S` (contested/fog-of-war), `W` (fortified/supplied).
  - *Scale 3:* Theater-level operational geometry (`MACRO_RING` encirclement, `MACRO_ARROW_R` armored breakthrough, `MACRO_SPLIT_V` severed front).
- **Grounded Benefit:** Preserves native 2D spatial relationships inside `64`–`256` vision tokens so VLM commanders and wargaming decision aids read fronts, flanks, and logistics directly from geometry.

### 23. Autonomous Physics, Traffic & Supply-Chain Digital Twins `[Architecture Extension]`
- **Bottleneck Today:** Urban traffic grids, container-port digital twins, and multi-tier supply-chain simulators emit dense spatio-temporal state graphs across hundreds of intersections, berths, or warehouses that are too verbose for real-time LLM scenario steering and root-cause explanation.
- **Tessera Encoding:**
  - *Scale 1:* Node classes (intersections, cranes, warehouses, carriers, inventory SKUs).
  - *Scale 2:* Flow saturation (`F`), bottleneck contention (`P`), reroute bypass (`X`), and capacity lock (`N`) framed in `K` (gridlock/stockout), `G` (bullwhip cascade), `S` (approaching threshold), `W` (within SLA).
  - *Scale 3:* Network-wide congestion regimes (corridor spillover, port-hub saturation, regional isolation).
- **Grounded Benefit:** Lets operations teams and autonomous policy controllers query and steer live 2D/graph digital twins in natural language at sub-second latency on local hardware.

---

## Pillar 6: Science, Medicine, Engineering & Native 2D Domains

### 24. Bio-Compute: 2D Protein Contact Maps, Gene-Regulatory Networks & Molecular Interaction Matrices `[Architecture Extension]`
- **Bottleneck Today:** Protein/peptide residue contact maps, chromatin Hi-C interaction matrices, gene-regulatory networks, and drug-target affinity graphs are inherently 2D relational structures; flattening them into 1D sequence or edge-list text destroys spatial adjacency and inflates token counts.
- **Tessera Encoding:**
  - *Scale 1:* Amino-acid residue classes, secondary-structure motifs, gene modules, or ligand functional groups (`K=64` or `K=256`).
  - *Scale 2:* Binding, allosteric coupling, activation/inhibition, and mutation-induced disruption operators framed in `K` (pathogenic/loss-of-fold), `G` (epistatic cascade), `S` (variant of uncertain significance), `W` (conserved/stabilizing).
  - *Scale 3:* Domain fold topology, active-site pocket geometry, or pathway-wide perturbation motifs.
- **Grounded Benefit:** Feeds native 2D biochemical interaction matrices directly into VLMs in `64`–`256` vision tokens without 1D flattening overhead, pairing seamlessly with static `tessera-pack` pathway libraries.

### 25. Hardware & EDA: PCB/VLSI Routing Graphs, Timing-Violation Heatmaps & Schematic Netlists `[Architecture Extension]`
- **Bottleneck Today:** Silicon static timing analysis (STA), DRC/LVS logs, IR-drop reports, and multi-layer PCB netlists produce huge text dumps detached from physical `(x, y)` die or board geometry, slowing automated floorplan debugging.
- **Tessera Encoding:**
  - *Scale 1:* Clock domains, macro blocks, power rails, and high-speed differential nets.
  - *Scale 2:* Setup/hold violations, crosstalk coupling (`P`), routing congestion, and clock-domain crossings (`X`) framed in `K` (hard timing/DRC failure), `G` (multi-stage critical path), `S` (marginal slack), `W` (closed/shielded).
  - *Scale 3:* Macro die/board failure geometry (`MACRO_CROSS` clock-spine skew, `MACRO_HUB_CORE` central routing congestion, `MACRO_RING` I/O pad-ring noise).
- **Grounded Benefit:** Keeps physical `(x, y)` chip/board coordinates unified with typed EDA violation graphs inside `64`–`256` vision tokens for rapid automated layout critique before opening full netlists.

### 26. Geospatial, Aviation & Maritime Corridor Hazard Mosaics `[Architecture Extension]`
- **Bottleneck Today:** Flight dispatchers, UAV corridor operators, and maritime routers must reconcile LiDAR/SRTM terrain elevation grids, cryptic text NOTAMs, METAR/TAF weather cells, TFRs, and AIS vessel traffic—fragmented across incompatible text bulletins and heavy raster tiles.
- **Tessera Encoding:**
  - *Scale 1:* Terrain elevation bands, airspace classes, convective weather cells, nav-aids, and sea-lane traffic classes.
  - *Scale 2:* Conflict vectors, icing/turbulence shears, exclusion boundaries (`N`), and diversion corridors (`F`) with `K` (hard TFR/terrain/grounding conflict), `G` (cascading alternate-airport saturation), `S` (SIGMET/caution), `W` (clear VFR/IFR corridor).
  - *Scale 3:* Macro corridor weather-front or airspace-closure shapes across the planned route.
- **Grounded Benefit:** Packs multi-source geospatial grids + textual NOTAM/weather rules into `~2–10 KB` frames resilient to narrowband satcom/ACARS links and readable offline on electronic flight bags (EFBs) or bridge tablets.

### 27. Clinical & Healthcare: On-Premises Patient EHR Timelines, Drug-Interaction Matrices & ICU Vitals Graphs `[Architecture Extension]`
- **Bottleneck Today:** Structured FHIR/HL7 electronic health records span hundreds of labs, medication orders, allergy lists, and continuous ICU alarm streams; transmitting PHI to cloud LLMs creates strict HIPAA/governance barriers, while small on-premises hospital models choke on raw FHIR JSON verbosity.
- **Tessera Encoding:**
  - *Scale 1:* Medication classes, organ systems, lab biomarkers, comorbidities, and allergy codes (`K=64` or `K=256`).
  - *Scale 2:* Drug-drug contraindications (`X`), dosage/renal interactions (`P`), biomarker deterioration (`F`), and protocol guardrails (`N`) framed in `K` (critical allergy/sepsis/hyperkalemia alert), `G` (multi-organ deterioration chain), `S` (trending abnormal), `W` (stable/within protocol).
  - *Scale 3:* Whole-patient physiological trajectory across ICU shift windows.
- **Grounded Benefit:** Keeps 100% of PHI inside local hospital hardware, strips freeform-note noise and injection artifacts, and fits polypharmacy + timeline triage into `<154` vision tokens as a high-speed decision-support layer alongside clinician review of raw notes.

### 28. Offline Field-Repair, Maritime & Disaster-Response Reference Cards `[Architecture Extension]`
- **Bottleneck Today:** Remote aviation/generator mechanics, shipboard engineers, wilderness medics, and disaster-response crews operate without cellular or internet connectivity and cannot host RAG clusters or flip through 3,000-page troubleshooting manuals during emergencies.
- **Tessera Encoding:**
  - *Static Digital & Printed Packs:* Fault-isolation trees, wiring matrices, emergency triage protocols, and hazmat isolation tables compiled into `~15–50 KB` `tessera-pack` PNGs stored locally on a rugged tablet/phone or printed onto waterproof laminated cards with optical fiducials.
  - *Scale 1/2/3:* Symptoms, subsystems, test points, hazard lockouts (`K` = high-voltage/explosive/lethal), and step-by-step isolation chains (`G`).
- **Grounded Benefit:** Pairs verified `16–17 KB` portable PNG+legend knowledge pack containers (`15/15` in `1.44s` warm / `4.7–5.6s` cold on 748B) with `SmolVLM-256M`-class edge devices and optical skew/glare recovery—fitting hundreds of structured technical manuals into `<10 MB` offline.

---

## Pillar 7: Enterprise, Law, Finance & IP Licensing

### 29. Model-Keyed Proprietary Knowledge & Dataset Licensing `[Benchmarked]`
- **Bottleneck Today:** Publishers of high-value proprietary datasets (engineering standards, clinical pathways, financial risk taxonomies, specialized legal playbooks) suffer immediate scraping and unlicensed redistribution once knowledge ships as plaintext, PDFs, or open embeddings.
- **Tessera Encoding:**
  - *Keyed Codebook:* Proprietary knowledge packs are compiled under a licensee-specific permuted CIE-Lab/operator codebook and shipped as static Tessera PNGs.
  - *Cryptographic Codebook/Projector Bundle:* Access requires the licensee's AES-256-GCM hardware-keyed or license-bound codebook/projector bundle (`examples/tessera_keyed_projector.py`, benchmarked with a `1,290`-byte simulated-HMAC codebook/linear proof bundle rather than full VLM projector weights).
- **Grounded Benefit & Security Boundary:** Measured in `results/defense_keyed_projector.json` (`n=192` unseen JPEG-Q50 tiles, deterministic keyed-codebook lookup): `100.0%` exact decode for the authorized keyed bundle vs `0.0%` exact decode for wiped host RAM or an unkeyed stock codebook. **Boundary:** `0%` unkeyed/wiped measures absence of the `1,290`-byte codebook mapping in host RAM — it is NOT a formal cryptographic confidentiality proof against ciphertext-only frequency analysis of a 16-symbol substitution alphabet, and Python `ctypes.memset` does not scrub GPU VRAM.

### 30. Quantitative Finance, Risk, Order-Book Regime & Compliance Rule-Graph Compression `[Architecture Extension]`
- **Bottleneck Today:** Multi-desk trading risk engines, pre-trade compliance checks, margin/collateral graphs, and market-microstructure regime monitors span thousands of interacting instruments, counterparty limits, and regulatory rules where JSON/FIX verbosity blocks low-latency LLM reasoning.
- **Tessera Encoding:**
  - *Scale 1:* Asset classes, counterparties, collateral pools, venue books, and regulatory rules under `DICT_FINANCE_V1` (`100.0%` frozen visual primitives / `75.0%` live cross-domain decode with `0` gradient steps in `results/stack_1to5_benchmarks.json`).
  - *Scale 2:* Correlation spikes (`P`), limit breaches (`X`), margin-call propagation (`F`), and ring-fencing (`N`) framed in `K` (hard risk/compliance breach), `G` (cross-desk contagion chain), `S` (approaching VaR/concentration threshold), `W` (hedged/compliant).
  - *Scale 3:* Portfolio-wide stress geometry (`MACRO_HUB_CORE` central clearing/prime-broker exposure, `MACRO_SWARM` dual-sector drawdown).
- **Grounded Benefit:** Fits entire multi-desk risk and compliance rule graphs into `64`–`256` vision tokens on private on-premises GPUs, swapping rule dictionaries instantaneously with zero retraining whenever regulations or desk limits change.

### 31. Legal Contract Clause-Dependency & Regulatory-Compliance Matrices `[Architecture Extension]`
- **Bottleneck Today:** M&A due diligence, commercial credit agreements, and cross-jurisdictional regulatory audits (GDPR, HIPAA, SOX, export controls) require tracing hundreds of defined terms, carve-outs, indemnities, and subordination clauses across 300+ page document sets where one buried override flips deal liability.
- **Tessera Encoding:**
  - *Scale 1:* Clause families, parties, obligations, definitions, and statutory controls under `DICT_LEGAL_V1` (`100.0%` frozen visual primitives / `68.8%` live cross-domain decode with `0` gradient steps in `results/stack_1to5_benchmarks.json`).
  - *Scale 2:* Supersedes/overrides (`X`), cross-default triggers (`F`), concurrent obligations (`P`), and liability caps/carve-outs (`N`) framed in `K` (unbounded exposure/conflict), `G` (multi-clause waterfall trigger), `S` (ambiguous/conditional), `W` (capped/compliant).
  - *Scale 3:* Deal-wide risk profile across schedules and amendments.
- **Grounded Benefit:** Compresses cross-document clause dependency graphs into a single static frame for instant multi-hop conflict discovery, pointing legal counsel directly to the exact conflicting clauses for verbatim human review.

### 32. Public-Sector Procurement, Grant & Multi-Document Audit Compliance Graphs `[Architecture Extension]`
- **Bottleneck Today:** Municipal, state, and federal procurement RFPs, grant applications, and public-sector compliance audits cross-reference dozens of mandatory statutory attachments, bonding thresholds, prevailing-wage rules, and vendor qualification matrices across sprawling PDF packets.
- **Tessera Encoding:**
  - *Scale 1:* Statutory mandates, budget line items, vendor attestations, deliverables, and audit controls.
  - *Scale 2:* Dependency gates (`F`), disqualifying conflicts (`X`), matching-fund constraints (`P`), and eligibility boundaries (`N`) with `K` (mandatory disqualifier/missing filing), `G` (multi-document compliance chain), `S` (clarification needed), `W` (verified compliant).
  - *Scale 3:* Full solicitation/grant packet readiness map compiled into a shareable `~15–25 KB` static `tessera-pack` PNG.
- **Grounded Benefit & Scope:** Lets local, privacy-preserving models verify cross-document compliance across entire public-sector bid and audit packets in `<2 seconds` warm KV-cached inference (`1.44s` warm avg / `4.71s–5.61s` cold prefill on the `16–17 KB` `tessera-pack` benchmarks, where `5.7k–6.8k` total prompt tokens are ~`97%` extracted `zTXt` legend text + ~`154` vtok; no-image ablation open) with zero external RAG infrastructure and reproducible SHA-256 audit trails.

---

## Honest Engineering Boundaries: Where Tessera Does NOT Replace Raw Text or Raw Pixels

Disciplined compression requires stating clear non-goals. Tessera optimizes **structured relational density inside a VLM's vision-token budget**; it is the wrong tool for the following workloads:

1. **General-Purpose Lossless Disk Archival:** Standard byte-level compressors (`zstd`, `lzma`, `brotli`) achieve superior raw disk ratios for arbitrary files and reconstruct every byte verbatim. Tessera compresses *transformer vision tokens and attention FLOPs*, whereas `zstd` compresses storage bytes.
2. **Verbatim Poetic Prose, Creative Writing & Rhetorical Nuance:** Literature, persuasive copywriting, legal drafting of exact prose, and open-ended conversation depend on exact syntax, cadence, and open-vocabulary nuance that a finite symbolic codebook intentionally discards.
3. **Fine Photographic Imagery, Art & Continuous-Tone Medical Scans:** Photorealistic scenes, design assets, textures, and raw diagnostic radiology images (MRI/CT/X-ray pixel intensities) carry continuous visual information that must remain in standard RGB/grayscale pixel pipelines.
4. **Arbitrary Exact String Literals, Secrets & Line-Level Code Patches:** Cryptographic keys, UUIDs, exact regexes, freeform customer quotes, and verbatim git patch hunks cannot live inside a fixed discrete color palette. Keep exact literals in lightweight sidecar maps or load them on demand after Tessera flags the target coordinates.
5. **Tiny Single-Turn Prompts (`<300` Tokens, Zero Reuse):** Rendering a canvas and running a vision encoder incurs a fixed floor (`64`–`154` vision tokens plus image prefill). If an entire problem already fits cleanly in a short one-off text prompt, plain text is simpler and faster.
6. **Unbounded Open-Vocabulary Discovery Without a Dictionary:** Tessera excels on structured, relational, or repeating domains where an explicit codebook or zero-retrain dictionary (`DICT_*`) defines the entities and operators. For open-ended unstructured reading, deploy Tessera as a **two-stage funnel**: visual macro-triage across the whole graph first, followed by targeted full-text drill-down strictly on flagged coordinates.
