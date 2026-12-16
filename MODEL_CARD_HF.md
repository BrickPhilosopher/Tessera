---
license: mit
base_model: HuggingFaceTB/SmolVLM-256M-Instruct
tags:
  - vision-language
  - tessera-compression
  - visual-compression
  - smolvlm
  - patch-aligned
library_name: transformers
---

In the name of The Father, and of The Son, and of The Holy Spirit, Amen.

# He Who Has Eyes to See — Tessera Compression v0.3 (`SmolVLM-256M`)

Patch-aligned 2D chromatic-pattern visual language model trained on `HuggingFaceTB/SmolVLM-256M-Instruct` with **4 contrasting structural color gutters** (`Black/White/Silver/Gold`) and **16 disjoint CIE-Lab concept colors** (`min concept-gutter dE = 45.90`).

## Highlights
- **13.48x token compression vs. verbose English (`3.42x` vs. compact wire):** 16 relational tiles (`32` full preset statements + `16` compound operators; ~192 encoded bits) packed into **64 vision tokens** (`512x512` native pass-through with `do_resize=False, do_pad=False`, `0.00000` max-abs pixel error). Note: at ~192 bits, `64` vision tokens is larger than entropy-coded dense text (~12 optimal BPE tokens) before ViT FLOPs.
- **98.96% Strictly Unseen 4x4 Tile Exact (`0%` Pair Overlap, `n=12` graphs / `192` tiles):** `83.33%` full 16-tile graph exact (`10/12` entire graphs bit-exact), `95.83%` row exact (`46/48`), `100.0%` 16-way operator (`100%` pattern, `100%` gutter), `100.0%` Color A, `98.96%` Color B (`99.48%` avg color), pure end-to-end `model.generate`.
- **100.0% 20-Color Foundation & Degradation Sweep:** `100.0%` clean, `+-6` RGB jitter, and `JPEG Q50` (`n=512` cells); on the 4-graph (`64`-tile) degradation sweep (`test_grids[:4]`), `100.0%` 4x4 tile exact under Native 512px, Default Lanczos, `JPEG Q50`, and `4px` bilinear, and `98.44%` (`75%` full-graph) down to `2px` bilinear.
- **56.67% Unseen 4x4 Compositional Graph QA (`n=60` queries, 5 tasks):** `100.0%` coordinate decode, `66.67%` 16-way operator search (`86.1%` F1), `58.33%` gutter search (`86.4%` F1), `50.0%` pattern search (`85.1%` F1), **`8.33%` concept search (`8.33%` F1)**.

## Usage

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

proc = AutoProcessor.from_pretrained("BrickPhilosopher/he-who-has-eyes-to-see-v03")
proc.image_processor.do_image_splitting = False
proc.image_processor.do_resize = False
proc.image_processor.do_pad = False
model = AutoModelForImageTextToText.from_pretrained("BrickPhilosopher/he-who-has-eyes-to-see-v03")
```

## Acknowledgments
`Negix` (`Foveated-HyperPixel-300M-Base`), `@agentsparko`, and `@pierrelouish_` (`wmaudit`).
