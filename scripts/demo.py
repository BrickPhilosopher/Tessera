#!/usr/bin/env python3
"""1-command Chroma-Cipher v0.3 demo: encode an unseen 4x4 graph canvas and verify geometry."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chroma_cipher import (
    GUTTER_KEYS,
    PALETTE_STATS,
    PATTERN_KEYS,
    ChromaTileV3,
    build_strict_compositional_split,
    render_macro_canvas_v3,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Chroma-Cipher v0.3 quick demo")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--out", type=Path, default=Path("sample_4x4_unseen.png"))
    ap.add_argument("--checkpoint", type=Path, default=None, help="Optional HF model dir for live VLM decode")
    args = ap.parse_args()

    split = build_strict_compositional_split(seed=args.seed)
    rng = random.Random(args.seed)
    tiles = [
        ChromaTileV3(rng.choice(PATTERN_KEYS), rng.choice(GUTTER_KEYS), *rng.choice(split["test_pairs"]))
        for _ in range(16)
    ]
    img = render_macro_canvas_v3(tiles, grid_dim=4, canvas_px=512)
    img.save(args.out)

    print(f"Chroma-Cipher v0.3 | Palette min dE={PALETTE_STATS['min_all20_de']} (concept-gutter={PALETTE_STATS['min_concept_gutter_de']})")
    print(f"Rendered 512x512 4x4 canvas (64 SmolVLM vision tokens = 16 tiles = 32 preset sentences) -> {args.out}")
    print("\nGround-truth 4x4 wire graph (strictly unseen pairs):")
    for r in range(4):
        print(f"  Row {r}: " + " | ".join(tiles[r * 4 + c].wire_token() for c in range(4)))

    if args.checkpoint is not None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        proc = AutoProcessor.from_pretrained(args.checkpoint)
        proc.image_processor.do_image_splitting = False
        proc.image_processor.do_resize = False
        proc.image_processor.do_pad = False
        model = AutoModelForImageTextToText.from_pretrained(args.checkpoint, dtype=dtype).to(device).eval()

        print(f"\nLive end-to-end VLM decode ({args.checkpoint} on {device}):")
        for r in range(4):
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Decode row {r}."}]}]
            prompt = proc.apply_chat_template(msgs, add_generation_prompt=True)
            inputs = proc(text=[prompt], images=[[img]], return_tensors="pt").to(device)
            in_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
            pred = proc.tokenizer.decode(out[0][in_len:], skip_special_tokens=True).strip()
            print(f"  Pred Row {r}: {pred}")


if __name__ == "__main__":
    main()
