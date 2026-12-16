"""Chroma-Cipher v0.3 — Patch-Aligned 2D Chromatic-Pattern Visual Language Codec."""

from .codec import (
    CODEBOOK,
    CODE_TO_IDX,
    GUTTER_KEYS,
    GUTTERS,
    PALETTE_16,
    PALETTE_20,
    PALETTE_STATS,
    PATTERN_KEYS,
    PATTERNS,
    TILE_TEMPLATES_8X8,
    ChromaTileV3,
    build_disjoint_palette,
    build_strict_compositional_split,
    render_macro_canvas_v3,
    render_tile_v3,
)

__all__ = [
    "CODEBOOK",
    "CODE_TO_IDX",
    "GUTTER_KEYS",
    "GUTTERS",
    "PALETTE_16",
    "PALETTE_20",
    "PALETTE_STATS",
    "PATTERN_KEYS",
    "PATTERNS",
    "TILE_TEMPLATES_8X8",
    "ChromaTileV3",
    "build_disjoint_palette",
    "build_strict_compositional_split",
    "render_macro_canvas_v3",
    "render_tile_v3",
]
