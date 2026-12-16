# Tessera Compression — 5-Scale Multi-Axis Architecture Specification

> **Scientific Honesty Boundary:** Scales **1, 2, 3, and Hierarchical Multi-Frame Zoom Pyramids** are **empirically verified on silicon in v1.0** (reproducible scripts and checkpoints included in this repository). Scales **4 and 5** are published here as the **formal architectural specification and v2.0 research roadmap** to establish the complete theoretical taxonomy cleanly from day one.

---

## The Five Orthogonal Information Axes

Standard 1D language models read sequences along a single discrete axis (token IDs). **Tessera** exploits the continuous 2D/3D spatial-chromatic bandwidth of vision-language patch encoders across **five orthogonal axes** without inflating vision-token count:

| Scale | Axis / Mechanism | Information Carried | v1.0 Status |
|---|---|---|---|
| **Scale 1** | **Perceptual Chromatic Atoms + Contrasting Structural Gutters** | CIE-Lab maximally separated concept colors (`K=16, 64, 256`) framed by disjoint high-contrast structural gutters (`K/W/S/G`) that eliminate inter-cell patch bleed while acting as a 3rd modifier channel (`100.0%` clean & JPEG Q50). | **Verified on Silicon (`v1.0`)** |
| **Scale 2** | **Intra-Tile 2D Spatial Operators** | Bijective zero-seam geometric shapes inside each patch-aligned tile (`4 -> 12` shapes × `4` gutters = `16 -> 48` operators/tile), ensuring Color A and Color B never touch across a patch seam (`99.8%–100.0%` unseen). | **Verified on Silicon (`v1.0`)** |
| **Scale 3** | **Canvas-Wide 2D Gestalt Macro-Patterns & Zoom Pyramids** | Global patterns formed *across* the `8x8` tile grid itself (`10` orthogonal macro-topologies at `100.0%` unseen ViT recovery, `0` extra vision tokens) plus 2-level hierarchical **Zoom Pyramids** (`8x8` overview -> hot `16x16` drilldown covering `128x128` = `16,384` entities in `3.9–8.1s`). | **Verified on Silicon (`v1.0`)** |
| **Scale 4** | **Sub-Channel & Negative-Space Layer (Invisible & Missing Pixels)** | **(4a) Native 4-Channel `RGBA` Stem:** Widening patch-embedding `Conv2d(3 -> 4)` (+0.1% params) turns the Alpha channel (`0..255`) into an invisible 4th metadata/semantic layer unseen by standard RGB viewers/VLMs.<br>**(4b) Negative-Space Void Punctures (RGB-compatible):** Deliberate missing-pixel cutouts inside tiles/grids act as a 2D punch-card / Braille stencil encoding orthogonal bitmasks (confidence, hop-depth, priority, temporal flags) purely by *where* pixels are absent. | **Formal Spec / `v2.0` Roadmap** |
| **Scale 5** | **Temporal / Z-Axis Stack Order (3D Tessera Volumes & Permutation Grammar)** | Stacking `N` Tessera frames `[T_1, T_2, ..., T_N]` along a Z-axis / multi-frame sequence encodes meaning directly in **stack order, permutation, and frame-to-frame deltas**. Identical frames in different orders carry distinct causal or logical states (e.g., `[Auth -> Access]` vs `[Access -> Auth]` = TOCTOU bypass), adding `log2(N!)` bits of pure order-encoded state and enabling 3D volumetric visual memory across multi-frame/video VLMs at zero extra spatial tokens. | **Formal Spec / `v2.0` Roadmap** |

---

## Why Separating Perception From Meaning Matters (Adaptive Dictionaries)

Across all five scales, the vision encoder only needs to perceive **abstract structural IDs** (`Gutter`, `Shape`, `Color_A`, `Color_B`, `Macro_ID`, `Void_Mask`, `Z_Index`). Domain meaning is bound dynamically at inference time via a compact versioned legend (or pre-warmed immutable CoW KV trunk), allowing a single trained vision stem to decode unseen domains—cybersecurity, legal, finance, robotics, genomics, game world-states—with **zero gradient updates** (`100.0%` across 4 domains proven in `v1.0`).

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
