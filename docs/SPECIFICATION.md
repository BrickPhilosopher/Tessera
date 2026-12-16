# Tessera Compression — 5-Scale Multi-Axis Architecture Specification

> **Scientific Honesty Boundary:** Scales **1, 2, 3, and Hierarchical Multi-Frame Zoom Pyramids** are **empirically tested on silicon in v1.0** (cold single-GPU reproduction script for v0.3 `SmolVLM-256M` bundled in `src/chroma_cipher/train_eval.py`; v0.5 codec in `src/chroma_cipher/scale123_codec.py`). Throughout all benchmarks, **Measured End-to-End Compression vs. Verbose English** (pure autoregressive `model.generate` with zero auxiliary heads: `13.48x` proven on `4x4` `SmolVLM-256M` [`3.42x` vs wire; ~192 bits], `73.0x` vision-only `8x8` risk-tag readout on `748B MoE VLM` [unbundled v0.4 run], and `1,563x`–`16,202x` vision-only lossy triage on 2-level zoom pyramids excluding ~750 text prompt tokens/turn) is reported separately from **Stage-1 Encoder Capacity Probes** (`54.07x` v0.4 `8x8` [unbundled] / `93.13x` v0.5 `K=16` 3-scale vs English; `135M` Stage-2 E2E on `8x8` 3-scale reaches `45%–50%` Scale-3 macro and `0.0%` full-tile exact) and **Nominal Symbolic Codebook Capacity** (`193,536` cl/vtok [`17.56` bits/vtok] at `K=64`×48-op on `1`-vtok/tile `SmolVLM`, `1,044,480` cl/tile [`19.99` bits/tile = `8.31` bits/vtok on `748B` `154`-vtok `8x8` / `19.99` bits/vtok on `1`-vtok/tile `SmolVLM`; `354.3x`–`987.9x` logged in `stack_1to5_benchmarks.json`] at `K=256`×16-op, and `3,133,440` cl/vtok [`21.58` bits/vtok on `1`-vtok/tile `SmolVLM`] at `K=256`×48-op). Scales **4 and 5** are published here as the **formal architectural specification and v2.0 research roadmap** to establish the complete theoretical taxonomy cleanly from day one.

---

## The Five Orthogonal Information Axes

Standard 1D language models read sequences along a single discrete axis (token IDs). **Tessera** exploits the continuous 2D/3D spatial-chromatic bandwidth of vision-language patch encoders across **five orthogonal axes** without inflating vision-token count:

| Scale | Axis / Mechanism | Information Carried | v1.0 Status |
|---|---|---|---|
| **Scale 1** | **Perceptual Chromatic Atoms + Contrasting Structural Gutters** | CIE-Lab maximally separated concept colors (`K=16, 64, 256`) framed by disjoint high-contrast structural gutters (`K/W/S/G`) that eliminate inter-cell patch bleed while acting as a 3rd modifier channel (`100.0%` clean & JPEG Q50). | **Verified on Silicon (`v1.0`)** |
| **Scale 2** | **Intra-Tile 2D Spatial Operators** | Bijective zero-seam geometric shapes inside each patch-aligned tile (`4 -> 12` shapes × `4` gutters = `16 -> 48` operators/tile), ensuring Color A and Color B never touch across a patch seam (`99.8%–100.0%` unseen). | **Verified on Silicon (`v1.0`)** |
| **Scale 3** | **Canvas-Wide 2D Gestalt Macro-Patterns & Zoom Pyramids** | Global patterns formed *across* the `8x8` tile grid itself (`10` orthogonal macro-topologies at `100.0%` unseen ViT recovery, `0` extra vision tokens) plus 2-level hierarchical **Zoom Pyramids** (`8x8` overview -> selective `8x8` hot-subsystem drilldown frames [`1`–`3` frames, `154`–`462` vtok, `3.92`–`8.06s`; `128x128` = `16,384` is tier capacity, not full L2 coverage]). | **Verified on Silicon (`v1.0`)** |
| **Scale 4** | **Sub-Channel & Negative-Space Layer (Invisible & Missing Pixels)** | **(4a) Native 4-Channel `RGBA` Stem:** Widening patch-embedding `Conv2d(3 -> 4)` (+0.1% params) turns the Alpha channel (`0..255`) into an invisible 4th metadata/semantic layer unseen by standard RGB viewers/VLMs.<br>**(4b) Negative-Space Void Punctures (RGB-compatible):** Deliberate missing-pixel cutouts inside tiles/grids act as a 2D punch-card / Braille stencil encoding orthogonal bitmasks (confidence, hop-depth, priority, temporal flags) purely by *where* pixels are absent. | **Formal Spec / `v2.0` Roadmap** |
| **Scale 5** | **Temporal / Z-Axis Stack Order (3D Tessera Volumes & Permutation Grammar)** | Stacking `N` Tessera frames `[T_1, T_2, ..., T_N]` along a Z-axis / multi-frame sequence encodes meaning directly in **stack order, permutation, and frame-to-frame deltas**. Identical frames in different orders carry distinct causal or logical states (e.g., `[Auth -> Access]` vs `[Access -> Auth]` = TOCTOU bypass), adding `log2(N!)` bits of pure order-encoded state and enabling 3D volumetric visual memory across multi-frame/video VLMs at zero extra spatial tokens. | **Formal Spec / `v2.0` Roadmap** |

---

## Why Separating Perception From Meaning Matters (Adaptive Dictionaries)

Across all five scales, the vision encoder only needs to perceive **abstract structural IDs** (`Gutter`, `Shape`, `Color_A`, `Color_B`, `Macro_ID`, `Void_Mask`, `Z_Index`). Domain meaning is bound dynamically at inference time via a compact versioned legend (or pre-warmed immutable CoW KV trunk), allowing a single visual stem to parse unseen domains—cybersecurity, legal, finance, robotics, genomics, game world-states—with **zero gradient updates** (`100.0%` frozen visual primitive readout and `56.3%` mean [`37.5%` SEC, `75.0%` FINANCE, `68.8%` LEGAL, `43.8%` ROBOTICS] live end-to-end cross-domain decode across 4 domains in `results/stack_1to5_benchmarks.json`).

---

## Versioning & Attribution

- **v1.0 (Published):** Scales 1–3, Adaptive Zero-Retrain Dictionaries, 2-Level `128x128` Zoom Pyramid, `tessera-pack` Static Knowledge Libraries, Two-Way Hierarchical Semantic Translation, Computer-Use `AX-to-Tessera`, and Defense Proof Suite (Blind-on-Unplug, Prompt-Injection Firewall, SCIF Optical Diode).
- **v2.0 (Next Wave):** End-to-end silicon benchmarks for **Scale 4 (RGBA Invisible Alpha & Negative-Space Void Stencils)** and **Scale 5 (Z-Axis Stack-Order Permutation Grammar & 3D Tessera Volumes)** targeting `1,500x–4,000x+` effective single-volume compression.

---

## Geometric Extensions: Rotation Symmetry (`D4`), Asymmetric Shapes & Non-Square Tessellations

1. **Discrete Rotations & Reflections (`D4` Dihedral Group — `0° / 90° / 180° / 270°` + Chiral Flips):**
   - Any asymmetric Scale-2 intra-tile shape (arrows, L-brackets, T-gates, chevrons) or Scale-3 macro-pattern automatically yields **4 rotational states** (up to **8 states** with mirror reflections) at zero extra pixels or colors—naturally encoding **directionality** (`A -> B` forward taint, `B -> A` reverse callback, upward privilege escalation, downward data exfiltration) and multiplying operator vocabulary `4x–8x`.
   - **Global Canvas Orientation:** Using a reserved corner anchor (analogous to QR alignment marks), rotating an entire Tessera frame (`0° / 90° / 180° / 270°`) encodes a global 2-bit frame mode (e.g., `STATE`, `DIFF`, `QUERY`, `EXEC`) across the whole mosaic.
2. **Expanded Shape Primitives & Non-Square Tessellations (Hexagonal / Triangular Lattices):**
   - While `v1.0` aligns strictly to square grids to achieve `0.00000` patch-boundary bleed on standard rectangular ViT patchifiers (`16x16px`), future patch-aligned or custom-kernel encoders can extend Tessera onto **hexagonal (6-neighbor)** and **triangular (3-neighbor)** tessellations—ideal for isotropic spatial graphs (molecular meshes, robotics navigation, geospatial/RF maps)—as well as rich sub-patch geometric primitives (diamonds, diagonals, concentric rings, wedges).
