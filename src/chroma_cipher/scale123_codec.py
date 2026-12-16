#!/usr/bin/env python3
"""Tessera v0.5 Simultaneous Scale-1 + Scale-2 (48-Op) + Scale-3 (10-Macro) Multi-Scale Codec.

Packs three simultaneous visual scales into the exact same 512x512 native 8x8 canvas
(64 tiles = 64 vision tokens = 1 vision token/tile, 1024/1024 pure 16x16px SigLIP patches):
  - Scale 1 (Micro Atoms): K=16 (or K=64 / K=256) CIE-Lab disjoint concept colors (ordered pair A, B).
  - Scale 2 (Meso Inside-Tile Grammar): 12 maximally orthogonal, zero-A-B-seam, 100% bijective
    4x4 pure-patch shapes (F, P, X, N + T, U, L, J, D, C, Z, S; min pairwise M-mask Hamming = 3)
    x 4 contrasting structural gutters (K/W/S/G) = 48 operators per single vision token!
  - Scale 3 (Macro Canvas Gestalt): 10 orthogonal global 8x8 macro-topologies
    (MACRO_X, MACRO_RING, MACRO_ARROW_R, MACRO_HUB_CORE, MACRO_SPLIT_V, MACRO_SPLIT_H,
     MACRO_LADDER, MACRO_SWARM, MACRO_CROSS, MACRO_DIAMOND; min pairwise Hamming = 10 tiles)
    encoded via spatial placement of high-alert (K/G) vs baseline (W/S) gutters with zero extra pixels.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from .codec import (
    CODEBOOK,
    CONCEPT_SPECS,
    GUTTER_KEYS,
    GUTTERS,
    PALETTE_16,
    build_strict_compositional_split,
)

SHAPE12_KEYS: list[str] = ["F", "P", "X", "N", "T", "U", "L", "J", "D", "C", "Z", "S"]

SHAPE12_META: dict[str, dict[str, str]] = {
    "F": {"name": "FLOW_R", "meaning": "direct directional taint flow from source to sink"},
    "P": {"name": "PARALLEL_RACE", "meaning": "concurrent parallel race window between two state paths"},
    "X": {"name": "X_BYPASS", "meaning": "diagonal authorization or check bypass crossing trust boundary"},
    "N": {"name": "NESTED_BOUNDARY", "meaning": "nested privilege boundary inversion or scope escape"},
    "T": {"name": "TRI_GATE", "meaning": "three-way conditional guard bypass under malformed predicate"},
    "U": {"name": "U_ESCALATE", "meaning": "upward privilege escalation relay chaining source into target"},
    "L": {"name": "L_PIVOT", "meaning": "lateral pivot across sibling tenant or service boundary"},
    "J": {"name": "J_HOOK", "meaning": "callback or reflection hook hijacking downstream execution"},
    "D": {"name": "DIAMOND_SPLIT", "meaning": "split-brain validation mismatch between parser and enforcer"},
    "C": {"name": "CLAMP_LEAK", "meaning": "bounds clamp failure leaking sensitive state into sink"},
    "Z": {"name": "ZIGZAG_SMUGGLE", "meaning": "desynchronized protocol or request smuggling across layers"},
    "S": {"name": "SINK_AMPLIFY", "meaning": "unbounded fan-out or resource amplification into sink"},
}

TEMPLATES_12: dict[str, list[str]] = {
    "F": ["MMMM", "MAMB", "MAMB", "MAMB"],
    "P": ["MMMM", "MAAA", "MMMM", "MBBB"],
    "X": ["MMMM", "MAAM", "MAMB", "MMBB"],
    "N": ["MMMM", "MMAA", "MBMA", "MBBM"],
    "T": ["MMMM", "MMMA", "MMAM", "MBMB"],
    "U": ["MMMM", "MMMA", "MAMM", "MMBB"],
    "L": ["MMMM", "MMAM", "MMMB", "MAMB"],
    "J": ["MMMM", "MAMM", "MMMA", "MBBM"],
    "D": ["MMMM", "MAMA", "MMBM", "MMBM"],
    "C": ["MMMM", "MMAA", "MBMM", "MBMA"],
    "Z": ["MMMM", "MAMM", "MMBB", "MAMB"],
    "S": ["MMMM", "MAMB", "MAMB", "MMAM"],
}

SCALE3_KEYS: list[str] = [
    "MACRO_X",
    "MACRO_RING",
    "MACRO_ARROW_R",
    "MACRO_HUB_CORE",
    "MACRO_SPLIT_V",
    "MACRO_SPLIT_H",
    "MACRO_LADDER",
    "MACRO_SWARM",
    "MACRO_CROSS",
    "MACRO_DIAMOND",
]

SCALE3_SPECS: dict[str, dict[str, Any]] = {
    "MACRO_X": {
        "short": "MX",
        "coords": {(r, c) for r in range(8) for c in range(8) if r == c or r + c == 7},
        "english": (
            "systemic dual-diagonal trust bypass forming an X across all eight architectural tiers, "
            "linking perimeter ingress modules diagonally through shared core auth into every downstream sink"
        ),
    },
    "MACRO_RING": {
        "short": "MR",
        "coords": {(r, c) for r in range(8) for c in range(8) if r in (0, 7) or c in (0, 7)},
        "english": (
            "full perimeter boundary breach encircling the outer twenty-eight gateway and edge modules "
            "while leaving the interior sixteen core modules isolated behind guarded boundaries"
        ),
    },
    "MACRO_ARROW_R": {
        "short": "MA",
        "coords": (
            {(r, c) for r in (3, 4) for c in range(7)}
            | {(1, 4), (2, 4), (2, 5), (3, 6), (4, 6), (5, 5), (5, 4), (6, 4), (3, 7), (4, 7)}
        ),
        "english": (
            "cascading directional privilege-escalation chain sweeping left to right across the central "
            "pipeline and fanning out into critical control-plane endpoints on the eastern boundary"
        ),
    },
    "MACRO_HUB_CORE": {
        "short": "MH",
        "coords": {(r, c) for r in range(2, 6) for c in range(2, 6)},
        "english": (
            "central sixteen-module authentication and session hub compromise concentrated inside the "
            "core enclave while perimeter ingress filters remain intact around the outer ring"
        ),
    },
    "MACRO_SPLIT_V": {
        "short": "MV",
        "coords": {(r, c) for r in range(8) for c in range(3)},
        "english": (
            "vertical dual-tenant isolation breach affecting the entire western twenty-four-module "
            "tenant shard while the eastern production shard stays partitioned under guarded policies"
        ),
    },
    "MACRO_SPLIT_H": {
        "short": "MZ",
        "coords": {(r, c) for r in range(3) for c in range(8)},
        "english": (
            "horizontal control-plane compromise spanning the top three orchestration rows across all "
            "eight services while lower data-plane workers remain guarded"
        ),
    },
    "MACRO_LADDER": {
        "short": "ML",
        "coords": (
            {(r, c) for r in range(8) for c in (1, 6)}
            | {(r, c) for r in (1, 4, 6) for c in range(1, 7)}
        ),
        "english": (
            "multi-stage lateral-movement ladder connecting two parallel vertical service rails via "
            "three horizontal cross-tier escalation rungs across the deployment graph"
        ),
    },
    "MACRO_SWARM": {
        "short": "MS",
        "coords": (
            {(r, c) for r in range(3) for c in range(3)}
            | {(r, c) for r in range(5, 8) for c in range(5, 8)}
        ),
        "english": (
            "twin opposing microservice cluster compromise hitting isolated northwest ingress and "
            "southeast storage clusters simultaneously with uncompromised middleware between them"
        ),
    },
    "MACRO_CROSS": {
        "short": "MC",
        "coords": {(r, c) for r in range(8) for c in range(8) if r in (3, 4) or c in (3, 4)},
        "english": (
            "central cross-service message-bus compromise bisecting all four quadrants along both "
            "central horizontal and vertical routing spines simultaneously"
        ),
    },
    "MACRO_DIAMOND": {
        "short": "MD",
        "coords": {(r, c) for r in range(8) for c in range(8) if abs(r - 3.5) + abs(c - 3.5) in (2.0, 3.0)},
        "english": (
            "hollow zero-trust enclave diamond breach compromising the twenty-module trust-broker "
            "ring immediately surrounding the protected inner four-module vault"
        ),
    },
}


@dataclass(frozen=True)
class MultiScaleTile:
    shape: str
    gutter: str
    a: int
    b: int

    def wire(self) -> str:
        return f"{self.shape}{self.gutter}:{CODEBOOK[self.a]['code']}>{CODEBOOK[self.b]['code']}"


@dataclass(frozen=True)
class MultiScaleCanvas:
    macro: str
    tiles: list[MultiScaleTile]
    noise_flips: int


def verify_scale123_invariants() -> dict[str, Any]:
    seen_biject = set()
    m_masks = []
    for sk in SHAPE12_KEYS:
        grid = TEMPLATES_12[sk]
        assert len(grid) == 4 and all(len(r) == 4 for r in grid)
        counts = {"M": 0, "A": 0, "B": 0}
        ab_seams = 0
        for r in range(4):
            for c in range(4):
                ch = grid[r][c]
                counts[ch] += 1
                if r == 0 or c == 0:
                    assert ch == "M"
                for dr, dc in ((0, 1), (1, 0)):
                    nr, nc = r + dr, c + dc
                    if nr < 4 and nc < 4 and {ch, grid[nr][nc]} == {"A", "B"}:
                        ab_seams += 1
        assert ab_seams == 0 and counts["A"] >= 2 and counts["B"] >= 2
        interior = "".join(grid[r][1:] for r in range(1, 4))
        m_masks.append(tuple(1 if ch == "M" else 0 for ch in interior))
        for a in range(3):
            for b in range(3):
                if a == b:
                    continue
                sig = tuple(-1 if ch == "M" else (a if ch == "A" else b) for ch in interior)
                assert sig not in seen_biject
                seen_biject.add(sig)

    min_s2_h = min(
        sum(x != y for x, y in zip(m_masks[i], m_masks[j]))
        for i in range(len(m_masks))
        for j in range(i + 1, len(m_masks))
    )
    s3_masks = []
    for mk in SCALE3_KEYS:
        m = np.zeros((8, 8), dtype=int)
        for r, c in SCALE3_SPECS[mk]["coords"]:
            m[r, c] = 1
        s3_masks.append(m)
    min_s3_h = min(
        int((s3_masks[i] != s3_masks[j]).sum())
        for i in range(len(s3_masks))
        for j in range(i + 1, len(s3_masks))
    )
    return {
        "n_scale2_shapes": len(SHAPE12_KEYS),
        "n_gutters": len(GUTTER_KEYS),
        "operators_per_tile": len(SHAPE12_KEYS) * len(GUTTER_KEYS),
        "min_scale2_m_mask_hamming": min_s2_h,
        "ab_seams": 0,
        "bijective_collision_free": True,
        "n_scale3_macros": len(SCALE3_KEYS),
        "min_scale3_hamming_tiles": min_s3_h,
        "clauses_per_vtok_k16": 16 * 15 * 48,
        "clauses_per_vtok_k64": 64 * 63 * 48,
        "clauses_per_vtok_k256": 256 * 255 * 48,
        "bits_per_vtok_k16": round(math.log2(16 * 15 * 48), 2),
        "bits_per_vtok_k64": round(math.log2(64 * 63 * 48), 2),
        "bits_per_vtok_k256": round(math.log2(256 * 255 * 48), 2),
    }


def sample_multiscale_canvas(
    rng: random.Random,
    pairs: list[tuple[int, int]],
    macro: str | None = None,
    noise_flips: int | None = None,
) -> MultiScaleCanvas:
    mk = macro if macro is not None else rng.choice(SCALE3_KEYS)
    active = set(SCALE3_SPECS[mk]["coords"])
    n_flips = noise_flips if noise_flips is not None else rng.choice((0, 1, 2))
    flipped = set(rng.sample([(r, c) for r in range(8) for c in range(8)], n_flips)) if n_flips > 0 else set()
    tiles: list[MultiScaleTile] = []
    for r in range(8):
        for c in range(8):
            is_act = ((r, c) in active) ^ ((r, c) in flipped)
            gut = rng.choice(("K", "G")) if is_act else rng.choice(("W", "S"))
            tiles.append(MultiScaleTile(rng.choice(SHAPE12_KEYS), gut, *rng.choice(pairs)))
    return MultiScaleCanvas(macro=mk, tiles=tiles, noise_flips=n_flips)


def render_multiscale_8x8(
    canvas: MultiScaleCanvas,
    canvas_px: int = 512,
    concept_palette: list[tuple[int, int, int]] = PALETTE_16,
) -> Image.Image:
    assert len(canvas.tiles) == 64 and canvas_px % 32 == 0
    cell_px = canvas_px // 32
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    for idx, t in enumerate(canvas.tiles):
        tr, tc = divmod(idx, 8)
        tmpl = TEMPLATES_12[t.shape]
        cmap = {"M": GUTTERS[t.gutter]["rgb"], "A": concept_palette[t.a], "B": concept_palette[t.b]}
        for pr in range(4):
            for pc in range(4):
                arr[tr * 4 + pr, tc * 4 + pc] = cmap[tmpl[pr][pc]]
    return Image.fromarray(np.repeat(np.repeat(arr, cell_px, axis=0), cell_px, axis=1), mode="RGB")


def verify_pure_patches(img: Image.Image, patch_px: int = 16) -> tuple[int, int]:
    arr = np.asarray(img, dtype=np.uint8)
    h, w, _ = arr.shape
    pure = total = 0
    for r in range(0, h, patch_px):
        for c in range(0, w, patch_px):
            total += 1
            blk = arr[r : r + patch_px, c : c + patch_px]
            if np.all(blk == blk[0, 0]):
                pure += 1
    return pure, total
