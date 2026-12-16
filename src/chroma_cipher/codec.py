#!/usr/bin/env python3
r"""Chroma-Cipher v0.3 — Contrasting Structural Gutters + Pure Patch-Aligned 16-Operator Codec.

Multi-scale 2D chromatic-pattern visual language aligned directly to Vision Transformer (ViT)
patch geometry (SigLIP 16x16 patches + 4x4 pixel-shuffle -> 64 vision tokens per 512x512 canvas):

  Scale 1 (20-Color CIE-Lab Disjoint Codebook, min dE >= 42.9):
    - 16 interior concept colors (each mapping to a full structured preset statement)
    - 4 strictly disjoint contrasting structural gutter colors:
        K = Pure Black (#000000) -> CRIT  (unmitigated / live severity)
        W = Pure White (#FFFFFF) -> GUARD (mitigated / guarded boundary)
        S = Silver     (#848A94) -> LATN  (latent / conditional watch)
        G = Gold       (#F5C400) -> CHAIN (multi-hop escalation chain)
      Min concept-to-gutter CIE-Lab delta-E = 45.90; min pairwise gutter dE = 43.14.

  Scale 2 (4 Base Topologies x 4 Contrasting Gutters = 16 Operators, Zero Extra Tokens):
    Every 128x128 tile maps onto an exact 8x8 grid of 16x16px SigLIP patches ->
    an exact 2x2 block of 4 vision tokens (with do_resize=False, do_pad=False -> 0.0 diff).
    - Every single 16x16px SigLIP patch is 100% pure single color (A, B, or Gutter M).
    - Outer 1-patch (16px) gutter frame M around every tile gives a 2-patch (32px) barrier
      between neighboring tiles (zero cross-tile bleed).
    - Interior 1-to-2-patch gutter M isolates Color A from Color B in all 4 topologies
      (zero intra-tile A/B seam bleed):
        X (X_BYPASS):        2x2 Vision Signature [A, B; B, A] (diagonal cross)
        F (FLOW_ARROW):      2x2 Vision Signature [A, B; A, B] (left->right chevron flow)
        P (PARALLEL_RACE):   2x2 Vision Signature [A, A; B, B] (top/bottom parallel lanes)
        N (NESTED_BOUNDARY): 2x2 Vision Signature [A+B, A+B; A+B, A+B] (concentric frame)
    - Multiplies distinct operators by 4x (16 operators, 3,840 unique clauses/tile)
      inside the exact same 4 vision tokens per tile (12 bits/tile).

  Scale 3 (Macro 4x4 Multi-Tile Canvas = 64 Vision Tokens):
    - 16 tiles = 32 preset statements + 16 topologies + 16 gutter modifiers in 64 vision tokens.
"""

from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass
from typing import Any

from PIL import Image

CONCEPT_SPECS: list[dict[str, str]] = [
    {
        "id": "C00",
        "code": "AUTH",
        "short": "auth_bypass",
        "english": "unauthenticated external caller bypasses role middleware into privileged admin endpoint",
        "shorthand": "V auth crit 863 ; in:ext->admin!chk(auth)=>bypass",
    },
    {
        "id": "C01",
        "code": "SIGM",
        "short": "sig_bitmap_skip",
        "english": "empty multikey signature bitmap skips verification loop and returns valid true",
        "shorthand": "V sign crit 347 ; in:tx->verify!chk(len)=>forge",
    },
    {
        "id": "C02",
        "code": "SQLI",
        "short": "sql_injection",
        "english": "untrusted query filter parameter concatenates directly into dynamic JPQL or SQL execution",
        "shorthand": "V sql high 89 ; in:req->query!param=>sqli",
    },
    {
        "id": "C03",
        "code": "PRIV",
        "short": "cross_region_priv",
        "english": "regional administrator escalates scope to mutate or delete global administrator accounts",
        "shorthand": "V priv crit 269 ; in:regAdmin->global!chk=>takeover",
    },
    {
        "id": "C04",
        "code": "JEXL",
        "short": "jexl_reflect_rce",
        "english": "unrestricted JEXL expression permissions allow arbitrary Java reflection invocation from user query",
        "shorthand": "V eval crit 917 ; in:expr->jexl!sandbox=>rce",
    },
    {
        "id": "C05",
        "code": "RACE",
        "short": "toctou_race",
        "english": "concurrent non-atomic check then write race allows double spend or JWT replay bypass",
        "shorthand": "V race high 362 ; in:req->state!mutex=>replay",
    },
    {
        "id": "C06",
        "code": "OOBW",
        "short": "oob_buffer_write",
        "english": "unbounded attacker length triggers out of bounds slice write and remote process crash",
        "shorthand": "V mem high 787 ; in:pkt->buf!bound=>oob_write",
    },
    {
        "id": "C07",
        "code": "PATH",
        "short": "path_traversal",
        "english": "unnormalized archive filename traverses directory segments to overwrite files outside sandbox root",
        "shorthand": "V path high 22 ; in:zip->extract!clean=>overwrite",
    },
    {
        "id": "C08",
        "code": "CMDI",
        "short": "cmd_injection",
        "english": "unsanitized shell argument interpolates into privileged subprocess execution with root permissions",
        "shorthand": "V cmd crit 78 ; in:arg->exec!quote=>shell_exec",
    },
    {
        "id": "C09",
        "code": "SSRF",
        "short": "ssrf_metadata",
        "english": "user controlled webhook URL reaches internal cloud metadata service without egress allowlist",
        "shorthand": "V val high 918 ; in:url->fetch!cidr=>ssrf_meta",
    },
    {
        "id": "C10",
        "code": "LEAK",
        "short": "token_leak",
        "english": "error handler reflects bearer OIDC tokens and HttpOnly session cookies in response headers",
        "shorthand": "V leak high 200 ; in:err->resp!redact=>cred_leak",
    },
    {
        "id": "C11",
        "code": "TENT",
        "short": "tenant_export_leak",
        "english": "misspelled role predicate defaults to unfiltered export across isolated customer tenant boundaries",
        "shorthand": "V role high 863 ; in:export->db!tenant=>data_leak",
    },
    {
        "id": "C12",
        "code": "DESR",
        "short": "unsafe_deser",
        "english": "untrusted binary payload deserializes arbitrary gadget classes before signature validation runs",
        "shorthand": "V parse crit 502 ; in:blob->unmarshal!type=>rce",
    },
    {
        "id": "C13",
        "code": "MATH",
        "short": "int_overflow",
        "english": "unchecked integer wraparound underflows fee accounting and passes solvency balance invariant",
        "shorthand": "V math high 190 ; in:amt->bal!overflow=>drain",
    },
    {
        "id": "C14",
        "code": "DOSL",
        "short": "unbounded_dos",
        "english": "unbounded decompression bomb exhausts worker memory and stalls consensus block validation",
        "shorthand": "V dos med 400 ; in:msg->inflate!cap=>oom_dos",
    },
    {
        "id": "C15",
        "code": "KEYL",
        "short": "key_confusion",
        "english": "symmetric HMAC verification accepts public RSA key bytes causing algorithm confusion forgery",
        "shorthand": "V key crit 347 ; in:jwt->alg!pin=>forged_jwt",
    },
]

PATTERNS: dict[str, dict[str, str]] = {
    "X": {
        "name": "X_BYPASS",
        "english": "conflicts with and bypasses guard on",
        "shorthand": "!x!",
    },
    "F": {
        "name": "FLOW_ARROW",
        "english": "flows untrusted taint directly into",
        "shorthand": "->",
    },
    "N": {
        "name": "NESTED_BOUNDARY",
        "english": "breaches privilege boundary enclosing",
        "shorthand": "[>]",
    },
    "P": {
        "name": "PARALLEL_RACE",
        "english": "races concurrently against",
        "shorthand": "||",
    },
}
PATTERN_KEYS = ("X", "F", "N", "P")

GUTTERS: dict[str, dict[str, Any]] = {
    "K": {
        "name": "BLACK",
        "tag": "CRIT",
        "rgb": (0, 0, 0),
        "hex": "#000000",
        "english": "under live unmitigated exploit severity",
        "shorthand": "@crit",
    },
    "W": {
        "name": "WHITE",
        "tag": "GUARD",
        "rgb": (255, 255, 255),
        "hex": "#FFFFFF",
        "english": "under active guarded mitigation boundary",
        "shorthand": "@guard",
    },
    "S": {
        "name": "SILVER",
        "tag": "LATN",
        "rgb": (132, 138, 148),
        "hex": "#848A94",
        "english": "under latent conditional audit watch",
        "shorthand": "@latn",
    },
    "G": {
        "name": "GOLD",
        "tag": "CHAIN",
        "rgb": (245, 196, 0),
        "hex": "#F5C400",
        "english": "inside a multi-hop privilege escalation chain",
        "shorthand": "@chain",
    },
}
GUTTER_KEYS = ("K", "W", "S", "G")


def rgb_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """Convert sRGB (0-255) to CIE L*a*b* (D65)."""
    def lin(c: int) -> float:
        v = c / 255.0
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = lin(rgb[0]), lin(rgb[1]), lin(rgb[2])
    x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047
    y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000
    z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883

    def f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 0.008856 else (7.787 * t) + (16.0 / 116.0)

    fx, fy, fz = f(x), f(y), f(z)
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def delta_e(lab1: tuple[float, float, float], lab2: tuple[float, float, float]) -> float:
    return math.sqrt(
        (lab1[0] - lab2[0]) ** 2
        + (lab1[1] - lab2[1]) ** 2
        + (lab1[2] - lab2[2]) ** 2
    )


def build_disjoint_palette(
    n_colors: int,
    reserved_rgbs: list[tuple[int, int, int]],
    min_reserved_de: float = 34.0,
) -> tuple[list[tuple[int, int, int]], dict[str, float]]:
    """Deterministic greedy max-min CIE-Lab palette strictly disjoint from all gutter colors."""
    res_labs = [rgb_to_lab(rgb) for rgb in reserved_rgbs]
    step = 16 if n_colors <= 64 else 12
    vals = list(range(0, 256, step))
    if 255 not in vals:
        vals.append(255)

    cands: list[tuple[tuple[int, int, int], tuple[float, float, float]]] = []
    for r in vals:
        for g in vals:
            for b in vals:
                lab = rgb_to_lab((r, g, b))
                if min(delta_e(lab, rl) for rl in res_labs) < min_reserved_de:
                    continue
                cands.append(((r, g, b), lab))

    if n_colors > len(cands):
        raise ValueError(f"Requested {n_colors} colors but disjoint lattice has only {len(cands)}")

    chosen_rgb: list[tuple[int, int, int]] = []
    chosen_lab: list[tuple[float, float, float]] = []
    min_dists = [min(delta_e(lab, rl) for rl in res_labs) for _, lab in cands]

    for _ in range(n_colors):
        best_i = max(range(len(cands)), key=lambda i: min_dists[i])
        rgb_sel, lab_sel = cands[best_i]
        chosen_rgb.append(rgb_sel)
        chosen_lab.append(lab_sel)
        for i, (_, lab) in enumerate(cands):
            d = delta_e(lab, lab_sel)
            if d < min_dists[i]:
                min_dists[i] = d

    min_cc = min(delta_e(chosen_lab[i], chosen_lab[j]) for i in range(n_colors) for j in range(i + 1, n_colors))
    min_cg = min(delta_e(c, g) for c in chosen_lab for g in res_labs)
    min_gg = min(delta_e(res_labs[i], res_labs[j]) for i in range(len(res_labs)) for j in range(i + 1, len(res_labs)))
    stats = {
        "min_concept_concept_de": round(min_cc, 2),
        "min_concept_gutter_de": round(min_cg, 2),
        "min_gutter_gutter_de": round(min_gg, 2),
        "min_all20_de": round(min(min_cc, min_cg, min_gg), 2),
    }
    return chosen_rgb, stats


GUTTER_RGBS = [GUTTERS[k]["rgb"] for k in GUTTER_KEYS]
PALETTE_16, PALETTE_STATS = build_disjoint_palette(16, reserved_rgbs=GUTTER_RGBS, min_reserved_de=34.0)
PALETTE_20 = PALETTE_16 + GUTTER_RGBS

CODEBOOK: list[dict[str, Any]] = []
CODE_TO_IDX: dict[str, int] = {}
for idx, spec in enumerate(CONCEPT_SPECS):
    entry = dict(spec)
    entry["idx"] = idx
    entry["rgb"] = PALETTE_16[idx]
    entry["hex"] = "#{:02X}{:02X}{:02X}".format(*PALETTE_16[idx])
    CODEBOOK.append(entry)
    CODE_TO_IDX[entry["code"]] = idx

TILE_TEMPLATES_8X8: dict[str, tuple[str, ...]] = {
    "X": (
        "MMMMMMMM",
        "MAAMMBBM",
        "MAAMMBBM",
        "MMMMMMMM",
        "MMMMMMMM",
        "MBBMMAAM",
        "MBBMMAAM",
        "MMMMMMMM",
    ),
    "F": (
        "MMMMMMMM",
        "MAAMBBBM",
        "MAAAMBBM",
        "MAAAMBBM",
        "MAAAMBBM",
        "MAAAMBBM",
        "MAAMBBBM",
        "MMMMMMMM",
    ),
    "P": (
        "MMMMMMMM",
        "MAAAAAAM",
        "MAAAAAAM",
        "MMMMMMMM",
        "MMMMMMMM",
        "MBBBBBBM",
        "MBBBBBBM",
        "MMMMMMMM",
    ),
    "N": (
        "MMMMMMMM",
        "MAAAAAAM",
        "MAMMMMAM",
        "MAMBBMAM",
        "MAMBBMAM",
        "MAMMMMAM",
        "MAAAAAAM",
        "MMMMMMMM",
    ),
}

for _pk, _rows in TILE_TEMPLATES_8X8.items():
    assert len(_rows) == 8 and all(len(r) == 8 for r in _rows)
    assert all(ch == "M" for ch in _rows[0]) and all(ch == "M" for ch in _rows[7])
    assert all(r[0] == "M" and r[7] == "M" for r in _rows)
    for _y in range(8):
        for _x in range(8):
            _c = _rows[_y][_x]
            if _c in ("A", "B"):
                _opp = "B" if _c == "A" else "A"
                for _dy, _dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    assert _rows[_y + _dy][_x + _dx] != _opp, f"A/B touch in {_pk} at ({_x},{_y})"


@dataclass(frozen=True)
class ChromaTileV3:
    pattern: str  # 'X', 'F', 'N', 'P'
    gutter: str   # 'K', 'W', 'S', 'G'
    a: int        # concept idx 0..15
    b: int        # concept idx 0..15

    def op_code(self) -> str:
        return f"{self.pattern}{self.gutter}"

    def wire_token(self) -> str:
        return f"{self.pattern}{self.gutter}:{CODEBOOK[self.a]['code']}>{CODEBOOK[self.b]['code']}"

    def to_english(self) -> str:
        ca, cb = CODEBOOK[self.a], CODEBOOK[self.b]
        rel = PATTERNS[self.pattern]["english"]
        gmod = GUTTERS[self.gutter]["english"]
        return f"[{ca['english']}] {rel} [{cb['english']}] ({gmod})"

    def to_shorthand(self) -> str:
        ca, cb = CODEBOOK[self.a], CODEBOOK[self.b]
        op = PATTERNS[self.pattern]["shorthand"]
        gtag = GUTTERS[self.gutter]["shorthand"]
        return f"{ca['shorthand']} {op} {cb['shorthand']} {gtag}"


def render_tile_v3(tile: ChromaTileV3, tile_px: int = 128) -> Image.Image:
    """Render a crisp 8x8 patch-aligned tile with contrasting structural gutter M."""
    col_a = CODEBOOK[tile.a]["rgb"]
    col_b = CODEBOOK[tile.b]["rgb"]
    col_m = GUTTERS[tile.gutter]["rgb"]
    cmap = {"M": col_m, "A": col_a, "B": col_b}

    grid = Image.new("RGB", (8, 8), col_m)
    px = grid.load()
    rows = TILE_TEMPLATES_8X8[tile.pattern]
    for y in range(8):
        row = rows[y]
        for x in range(8):
            px[x, y] = cmap[row[x]]

    if tile_px == 8:
        return grid
    return grid.resize((tile_px, tile_px), Image.Resampling.NEAREST)


def render_macro_canvas_v3(
    tiles: list[ChromaTileV3],
    grid_dim: int = 4,
    canvas_px: int = 512,
    degrade_cell_px: int | None = None,
    resample_mode: str = "nearest",
    jpeg_quality: int | None = None,
) -> Image.Image:
    """Render a 4x4 macro canvas where each tile's own contrasting gutter forms a 2-patch barrier."""
    assert len(tiles) == grid_dim * grid_dim

    if degrade_cell_px is not None:
        sub_tile = 8 * degrade_cell_px
        small_w = grid_dim * sub_tile
        small = Image.new("RGB", (small_w, small_w), (0, 0, 0))
        for idx, tile in enumerate(tiles):
            r, c = divmod(idx, grid_dim)
            small.paste(render_tile_v3(tile, tile_px=sub_tile), (c * sub_tile, r * sub_tile))
        resamp = Image.Resampling.BILINEAR if resample_mode == "bilinear" else Image.Resampling.NEAREST
        img = small.resize((canvas_px, canvas_px), resamp)
    else:
        cell_stride = canvas_px // grid_dim
        assert cell_stride * grid_dim == canvas_px
        img = Image.new("RGB", (canvas_px, canvas_px), (0, 0, 0))
        for idx, tile in enumerate(tiles):
            r, c = divmod(idx, grid_dim)
            img.paste(render_tile_v3(tile, tile_px=cell_stride), (c * cell_stride, r * cell_stride))

    if jpeg_quality is not None:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_quality)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return img


def build_strict_compositional_split(seed: int = 20261215) -> dict[str, list[tuple[int, int]]]:
    """Strict zero-overlap split: 180 train / 60 unseen test ordered pairs (0% unordered overlap)."""
    rng = random.Random(seed)
    unordered = [(i, j) for i in range(16) for j in range(i + 1, 16)]
    rng.shuffle(unordered)
    test_unordered = set(unordered[:30])
    train_unordered = set(unordered[30:])
    train_pairs = [(a, b) for (i, j) in sorted(train_unordered) for (a, b) in ((i, j), (j, i))]
    test_pairs = [(a, b) for (i, j) in sorted(test_unordered) for (a, b) in ((i, j), (j, i))]
    assert len({a for a, _ in train_pairs}) == 16
    assert len({b for _, b in train_pairs}) == 16
    assert set(train_pairs).isdisjoint(set(test_pairs))
    return {"train_pairs": train_pairs, "test_pairs": test_pairs}
