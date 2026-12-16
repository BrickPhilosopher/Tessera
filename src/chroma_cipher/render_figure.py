#!/usr/bin/env python3
"""Render publication-grade Tessera Compression v0.3 visual proof card (dark text on light bg)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from chroma_cipher.codec import (
    CODEBOOK,
    GUTTER_KEYS,
    GUTTERS,
    PALETTE_STATS,
    ChromaTileV3,
    render_macro_canvas_v3,
    render_tile_v3,
)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for p in cands:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def load_mono(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"]
        if bold
        else ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]
    )
    for p in cands:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return load_font(size, bold)


def render_v03_figure(v02: dict[str, Any], v03: dict[str, Any], out_path: str | Path) -> Path:
    W, H = 1480, 960
    bg = (246, 248, 252)
    card_bg = (255, 255, 255)
    ink = (18, 22, 32)
    muted = (84, 94, 112)
    border = (210, 218, 230)
    accent = (22, 92, 186)
    good = (16, 128, 66)
    warn = (196, 128, 16)
    bad = (194, 48, 48)
    v02_bar = (140, 162, 198)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_title = load_font(26, bold=True)
    f_sub = load_font(14, bold=False)
    f_h2 = load_font(16, bold=True)
    f_body = load_font(13, bold=False)
    f_mono = load_mono(13, bold=True)
    f_small = load_mono(11, bold=False)
    f_xs = load_font(11, bold=False)

    # Header
    draw.text((28, 16), "HE WHO HAS EYES TO SEE — Tessera Compression v0.3", fill=ink, font=f_title)
    draw.text(
        (28, 50),
        (
            "SmolVLM-256M (Unfrozen Patch-Aligned SigLIP + Full 135M LM)  |  "
            "4 Contrasting Structural Gutters (Black/White/Silver/Gold) -> 16 Operators in 64 Vision Tokens  |  Strict 0%-Overlap Unseen Split"
        ),
        fill=muted,
        font=f_sub,
    )
    draw.line([(28, 76), (W - 28, 76)], fill=border, width=2)

    # Left Card: Sample Strictly Unseen 4x4 Canvas with Contrasting Gutters
    lx, ly, lw, lh = 28, 90, 504, 704
    draw.rounded_rectangle([lx, ly, lx + lw, ly + lh], radius=10, fill=card_bg, outline=border, width=2)
    draw.text((lx + 18, ly + 12), "Strictly Unseen 4x4 Graph (64 Vision Tokens)", fill=ink, font=f_h2)

    sample_tiles = [
        ChromaTileV3(t["pattern"], t["gutter"], int(t["a"]), int(t["b"]))
        for t in v03.get("sample_unseen_grid_tiles", [])
    ]
    if len(sample_tiles) == 16:
        canvas = render_macro_canvas_v3(sample_tiles, grid_dim=4, canvas_px=416)
        img.paste(canvas, (lx + 46, ly + 42))
        draw.rectangle([lx + 45, ly + 41, lx + 462, ly + 458], outline=border, width=2)
        for i in range(4):
            draw.text((lx + 46 + i * 104 + 42, ly + 464), f"C{i}", fill=muted, font=f_mono)
            draw.text((lx + 14, ly + 42 + i * 104 + 44), f"R{i}", fill=muted, font=f_mono)

    comp = v03.get("compression", {})
    draw.text(
        (lx + 18, ly + 488),
        "16 tiles (32 sentences + 16 ops) -> 64 vision tokens",
        fill=accent,
        font=f_mono,
    )
    draw.text(
        (lx + 18, ly + 508),
        f"vs English: {comp.get('raw_english_tokens', 0):.0f} tok ({comp.get('vs_english_x', 0):.1f}x) | vs Wire: {comp.get('compact_wire_tokens', 0):.0f} tok ({comp.get('vs_wire_x', 0):.1f}x)",
        fill=muted,
        font=f_small,
    )

    # Scale 2 mini legend: 4 topologies x 4 contrasting gutters
    draw.line([(lx + 16, ly + 532), (lx + lw - 16, ly + 532)], fill=border, width=1)
    draw.text((lx + 18, ly + 540), "4 Topologies x 4 Gutters = 16 Operators (3,840 clauses/tile)", fill=ink, font=f_small)
    demo_ops = [
        ("X", "K", 0, 1, "XK:BYPASS"),
        ("F", "G", 2, 3, "FG:FLOW"),
        ("P", "W", 4, 5, "PW:RACE"),
        ("N", "S", 6, 7, "NS:NESTED"),
    ]
    for i, (pk, gk, a, b, pname) in enumerate(demo_ops):
        ox = lx + 18 + i * 120
        oy = ly + 564
        t_im = render_tile_v3(ChromaTileV3(pk, gk, a, b), tile_px=64)
        img.paste(t_im, (ox + 18, oy))
        draw.rectangle([ox + 18, oy, ox + 82, oy + 64], outline=ink, width=1)
        draw.text((ox + 10, oy + 70), pname, fill=ink, font=f_small)

    # Gutter swatch row inside left card bottom
    draw.line([(lx + 16, ly + 654), (lx + lw - 16, ly + 654)], fill=border, width=1)
    for i, gk in enumerate(GUTTER_KEYS):
        g = GUTTERS[gk]
        gx = lx + 18 + i * 120
        gy = ly + 664
        draw.rectangle([gx, gy + 2, gx + 18, gy + 20], fill=g["rgb"], outline=ink, width=1)
        draw.text((gx + 24, gy), f"{gk}:{g['tag']}", fill=ink, font=f_small)
        draw.text((gx + 24, gy + 14), g["name"].lower(), fill=muted, font=f_xs)

    # Top-Right Card: v0.2 vs v0.3 Head-to-Head Bars (End-to-End model.generate)
    rx, ry, rw, rh = 550, 90, 902, 434
    draw.rounded_rectangle([rx, ry, rx + rw, ry + rh], radius=10, fill=card_bg, outline=border, width=2)
    draw.text((rx + 18, ry + 10), "End-to-End Unseen 4x4 Evaluation (Pure model.generate, 0% Pair Overlap)", fill=ink, font=f_h2)

    ev2 = v02.get("unseen_eval", {})
    ev3 = v03.get("unseen_eval", {})
    qa3 = ev3.get("grid_qa_detail", {})
    k20_after = v03.get("color_foundation_k20", {}).get("after_stage2", {}).get("proto_clean_pct", 0.0)
    k16_v02 = v02.get("color_foundation_k16", {}).get("after_stage2", {}).get("proto_clean_pct", 100.0)

    # Legend cleanly on its own sub-row below panel title (zero overlap)
    draw.rectangle([rx + 18, ry + 34, rx + 32, ry + 46], fill=v02_bar, outline=border)
    draw.text((rx + 38, ry + 32), "v0.2 Unfrozen ViT (4 ops, no gutters, 11.3x)", fill=muted, font=f_small)
    draw.rectangle([rx + 380, ry + 34, rx + 394, ry + 46], fill=good, outline=border)
    draw.text((rx + 400, ry + 32), "v0.3 Contrasting Gutters + Scan-Filter QA (16 ops, 13.5x)", fill=good, font=f_small)

    metrics_rows = [
        ("Unseen 4x4 Tile-by-Tile Exact (192 tiles)", float(ev2.get("grid_tile_exact", 0.0)), float(ev3.get("grid_tile_exact", 0.0))),
        ("Unseen 4x4 Row Exact (48 rows / 8 sent)", float(ev2.get("grid_row_exact", 0.0)), float(ev3.get("grid_row_exact", 0.0))),
        ("Unseen 4x4 Full 16-Tile Graph Exact", float(ev2.get("grid_full_graph_exact", 0.0)), float(ev3.get("grid_full_graph_exact", 0.0))),
        ("Unseen 4x4 Operator (Pat + Gutter 16-way)", float(ev2.get("grid_pat", 0.0)), float(ev3.get("grid_op16", 0.0))),
        ("Unseen 4x4 Color Accuracy (A & B)", float(ev2.get("grid_col", 0.0)), float(ev3.get("grid_col", 0.0))),
        ("Unseen Single-Tile Exact (N=48, 16 ops)", float(ev2.get("single_exact", 0.0)), float(ev3.get("single_exact", 0.0))),
        ("Unseen 4x4 Compositional Graph QA", float(ev2.get("grid_qa_exact", 0.0)), float(ev3.get("grid_qa_exact", 0.0))),
        ("Color Foundation (16+4=20 Disjoint Cols)", float(k16_v02), float(k20_after)),
    ]

    bar_x = rx + 365
    bar_w = 365
    y_cur = ry + 56
    for label, m2, m3 in metrics_rows:
        draw.text((rx + 18, y_cur + 6), label, fill=ink, font=f_body)
        # v0.2 bar (top thin)
        draw.rectangle([bar_x, y_cur + 2, bar_x + bar_w, y_cur + 13], fill=(238, 241, 247), outline=border)
        w2 = int(bar_w * max(0.0, min(100.0, m2)) / 100.0)
        if w2 > 0:
            draw.rectangle([bar_x, y_cur + 2, bar_x + w2, y_cur + 13], fill=v02_bar)
        # v0.3 bar (bottom bold)
        draw.rectangle([bar_x, y_cur + 15, bar_x + bar_w, y_cur + 28], fill=(238, 241, 247), outline=border)
        w3 = int(bar_w * max(0.0, min(100.0, m3)) / 100.0)
        c3 = good if m3 >= 90.0 else (accent if m3 >= 70.0 else (warn if m3 >= 40.0 else bad))
        if w3 > 0:
            draw.rectangle([bar_x, y_cur + 15, bar_x + w3, y_cur + 28], fill=c3)
        draw.text((bar_x + bar_w + 10, y_cur + 1), f"v0.2:{m2:5.1f}%", fill=muted, font=f_small)
        draw.text((bar_x + bar_w + 10, y_cur + 14), f"v0.3:{m3:5.1f}%", fill=c3, font=f_mono)
        y_cur += 41

    # QA & Color A/B breakdown footer inside top-right card
    draw.line([(rx + 16, ry + 390), (rx + rw - 16, ry + 390)], fill=border, width=1)
    qa_line = (
        f"4x4 QA -> Coord:{qa3.get('coord_decode_pct', 0):.0f}% | Pat:{qa3.get('find_pattern_pct', 0):.0f}% "
        f"| Gut:{qa3.get('find_gutter_pct', 0):.0f}% | Conc:{qa3.get('find_concept_pct', 0):.0f}% "
        f"| Op16:{qa3.get('find_op16_pct', 0):.0f}%   (ColA:{ev3.get('grid_col_a', 0):.1f}% ColB:{ev3.get('grid_col_b', 0):.1f}%)"
    )
    draw.text((rx + 18, ry + 402), qa_line, fill=accent, font=f_small)

    # Bottom-Right Card: Native 512px vs Default SmolVLM Lanczos Upscaling & Bleed Sweep
    bx, by, bw, bh = 550, 538, 902, 256
    draw.rounded_rectangle([bx, by, bx + bw, by + bh], radius=10, fill=card_bg, outline=border, width=2)
    draw.text((bx + 18, by + 12), "Native 512px Zero-Blur vs Lanczos Upscaling & Bleed Sweep (4x4 Unseen)", fill=ink, font=f_h2)
    na = v03.get("native_alignment", {})
    draw.text(
        (bx + 18, by + 34),
        (
            f"Native 512px (do_resize=False): {na.get('native_max_abs_error', 0.0):.5f} max-abs error  vs  "
            f"SmolVLM Default Lanczos 512->2048->512: {na.get('default_lanczos_max_abs_error', 0.38):.4f} edge ringing"
        ),
        fill=muted,
        font=f_xs,
    )

    bleed = v03.get("bleed_sweep", [])
    by_cur = by + 60
    b_bar_x = bx + 295
    b_bar_w = 375
    for item in bleed[:6]:
        lbl = item["label"]
        ex = float(item["exact_pct"])
        op16 = float(item.get("op16_pct", 0.0))
        col = float(item.get("color_pct", 0.0))
        draw.text((bx + 18, by_cur + 2), f"{lbl:<33}", fill=ink, font=f_small)
        draw.rectangle([b_bar_x, by_cur + 2, b_bar_x + b_bar_w, by_cur + 18], fill=(238, 241, 247), outline=border)
        fw = int(b_bar_w * max(0.0, min(100.0, ex)) / 100.0)
        bc = good if ex >= 90 else (accent if ex >= 70 else (warn if ex >= 40 else bad))
        if fw > 0:
            draw.rectangle([b_bar_x, by_cur + 2, b_bar_x + fw, by_cur + 18], fill=bc)
        draw.text((b_bar_x + b_bar_w + 10, by_cur + 2), f"{ex:5.1f}% (Op:{op16:4.0f} C:{col:4.0f})", fill=ink, font=f_small)
        by_cur += 30

    # Bottom Footer: Disjoint 16-Color Concept Codebook
    sx, sy, sw, sh = 28, 808, 1424, 132
    draw.rounded_rectangle([sx, sy, sx + sw, sy + sh], radius=10, fill=card_bg, outline=border, width=2)
    draw.text(
        (sx + 18, sy + 10),
        (
            f"Scale 1: 16 Concept Colors Strictly Disjoint from 4 Contrasting Gutters "
            f"(min concept-gutter dE={PALETTE_STATS['min_concept_gutter_de']:.1f}, min all-20 dE={PALETTE_STATS['min_all20_de']:.1f})"
        ),
        fill=ink,
        font=f_h2,
    )
    for i, entry in enumerate(CODEBOOK):
        ci = i % 8
        ri = i // 8
        cx = sx + 18 + ci * 176
        cy = sy + 40 + ri * 42
        draw.rectangle([cx, cy, cx + 26, cy + 26], fill=entry["rgb"], outline=ink, width=1)
        draw.text((cx + 32, cy + 1), f"{entry['code']}", fill=ink, font=f_mono)
        draw.text((cx + 32, cy + 15), entry["short"][:15], fill=muted, font=f_small)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_p, format="PNG")
    return out_p


if __name__ == "__main__":
    v02_p = Path(sys.argv[1])
    v03_p = Path(sys.argv[2])
    out_p = Path(sys.argv[3])
    v02 = json.loads(v02_p.read_text())
    v03 = json.loads(v03_p.read_text())
    render_v03_figure(v02, v03, out_p)
    print(f"Rendered {out_p}")
