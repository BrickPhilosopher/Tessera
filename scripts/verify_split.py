#!/usr/bin/env python3
"""Deterministic verification of zero-overlap split, patch purity, and CIE-Lab separation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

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
    split = build_strict_compositional_split(seed=20261215)
    tr = set(split["train_pairs"])
    te = set(split["test_pairs"])
    assert len(tr) == 180 and len(te) == 60
    assert tr.isdisjoint(te), "Overlap detected between train and test ordered pairs!"
    tr_unord = {tuple(sorted(p)) for p in tr}
    te_unord = {tuple(sorted(p)) for p in te}
    assert tr_unord.isdisjoint(te_unord), "Overlap detected between unordered pairs!"

    # Verify every 16x16px SigLIP patch in a 512x512 4x4 canvas is 100% pure single color
    tiles = [
        ChromaTileV3(PATTERN_KEYS[i % 4], GUTTER_KEYS[(i // 4) % 4], *split["test_pairs"][i])
        for i in range(16)
    ]
    arr = np.asarray(render_macro_canvas_v3(tiles, grid_dim=4, canvas_px=512))
    assert arr.shape == (512, 512, 3)
    for py in range(32):
        for px in range(32):
            patch = arr[py * 16 : (py + 1) * 16, px * 16 : (px + 1) * 16]
            assert np.all(patch == patch[0, 0]), f"Mixed-color pixel inside 16x16 patch ({px},{py})!"

    assert PALETTE_STATS["min_concept_gutter_de"] >= 45.0
    assert PALETTE_STATS["min_all20_de"] >= 42.0
    print(f"PASS: 0% pair overlap (180/60), 1024/1024 pure 16x16 patches, palette={PALETTE_STATS}")


if __name__ == "__main__":
    main()
