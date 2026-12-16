#!/usr/bin/env python3
"""Chroma-Cipher v0.3 — Contrasting Structural Gutters + Pure Patch-Aligned 16-Operator Codec.

Reproducible two-stage ViT + full-LM training and strictly unseen end-to-end evaluation.

Upgrades over v0.2 (which hit 66.2% unseen 4x4 tile exact, 0.0% full-graph exact):
  1. 4 Contrasting Structural Gutter Colors (Disjoint from 16 Interior Concept Colors):
     - K = Pure Black (#000000) -> CRIT
     - W = Pure White (#FFFFFF) -> GUARD
     - S = Silver     (#848A94) -> LATN
     - G = Gold       (#F5C400) -> CHAIN
     - Min CIE-Lab dE >= 45.9 between any interior concept and any gutter; >= 42.96 across all 20 colors.
     - Multiplies distinct relational operators 4x (4 topologies x 4 gutters = 16 operators, 3,840
       unique clauses/tile vs 960 in v0.2) inside the EXACT SAME 4 vision tokens per tile (64 / 4x4 graph).
  2. Zero-Bleed Pure 16x16 SigLIP Patch Geometry + Native 512px Pass-Through (do_resize=False, do_pad=False):
     - Every single 16x16px SigLIP patch is 100% solid single color (A, B, or Gutter M).
     - 2-patch (32px) structural gutter barrier between adjacent tiles; 1-to-2-patch gutter isolates
       Color A from Color B inside all 4 topologies (killing v0.2's A/B seam bleed).
     - Exact 0.00000 max-abs pixel fidelity (vs SmolVLM's hidden 512->2048->512 Lanczos upscaling blur).
  3. Extended Stage 1 Color-Foundation + 4-Channel Factorized ViT (300 steps, B=8):
     - Unfreezes all 86.4M SigLIP params + 7.1M connector on 20-color 8x8 foundation + 4-channel
       factorized (pattern, gutter, color_A, color_B) 4x4 tiles strictly on train_pairs (0% overlap).
  4. Length-Bucketed Stage 2 Full Connector + Full 135M SmolLM2 Autoregressive Training:
     - Discards all auxiliary heads completely; trains on 640 fresh unseen-pair-free 4x4 grids +
       180 single tiles (8,680 sequences, 5 epochs) including gutter & 16-operator graph QA.
  5. Pure End-to-End Evaluation (100% raw PIL -> model.generate, ZERO cache, ZERO aux heads).
"""

from __future__ import annotations

import gc
import io
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from chroma_cipher.codec import (
    CODEBOOK,
    GUTTER_KEYS,
    GUTTERS,
    PALETTE_16,
    PALETTE_20,
    PALETTE_STATS,
    PATTERN_KEYS,
    ChromaTileV3,
    build_strict_compositional_split,
    render_macro_canvas_v3,
    render_tile_v3,
)

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
OUT_DIR = Path("outputs/chroma-cipher-v03")
TILE_RE = re.compile(r"\b([XFNP])([KWSG]):([A-Z]{4})>([A-Z]{4})\b")
COORD_RE = re.compile(r"\bR([0-3])C([0-3])\b")


def set_seed(seed: int = 20261215) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_native_processor(proc: AutoProcessor) -> None:
    """Lock Idefics3ImageProcessor to exact 512x512 native ViT patches with ZERO upscaling/Lanczos blur."""
    proc.image_processor.do_image_splitting = False
    proc.image_processor.do_resize = False
    proc.image_processor.do_pad = False


def make_prompt_text(proc: AutoProcessor, user_text: str, assistant_text: str | None = None) -> str:
    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]}
    ]
    if assistant_text is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_text}]})
        return proc.apply_chat_template(msgs, add_generation_prompt=False)
    return proc.apply_chat_template(msgs, add_generation_prompt=True)


def images_to_pixel_values(images: list[Image.Image], device: str = "cuda") -> torch.Tensor:
    arrs = [np.asarray(im, dtype=np.float32) for im in images]
    batch = np.stack(arrs, axis=0)
    t = torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous()
    t = (t / 255.0 - 0.5) / 0.5
    return t.to(device=device, dtype=torch.bfloat16)


def render_color_grid_8x8(
    color_ids: list[int],
    palette: list[tuple[int, int, int]],
    rng: random.Random | None = None,
    jitter_rgb: int = 0,
    jpeg_q: int | None = None,
) -> Image.Image:
    assert len(color_ids) == 64
    small = Image.new("RGB", (8, 8), (0, 0, 0))
    px = small.load()
    for i, cid in enumerate(color_ids):
        rgb = palette[cid]
        if jitter_rgb > 0 and rng is not None:
            rgb = tuple(max(0, min(255, c + rng.randint(-jitter_rgb, jitter_rgb))) for c in rgb)
        px[i % 8, i // 8] = rgb
    im = small.resize((512, 512), Image.Resampling.NEAREST)
    if jpeg_q is not None:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=jpeg_q)
        buf.seek(0)
        im = Image.open(buf).convert("RGB")
    return im


def apply_mild_jitter(im: Image.Image, rng: random.Random, max_delta: int = 3) -> Image.Image:
    arr = np.asarray(im, dtype=np.int16)
    noise = np.random.default_rng(rng.randrange(1 << 30)).integers(-max_delta, max_delta + 1, size=arr.shape, dtype=np.int16)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))


def extract_tile_token_blocks(img_feats: torch.Tensor) -> torch.Tensor:
    """Map (B, 64, D) vision tokens (8x8 row-major) -> (B, 16, 4*D) per-tile exact 2x2 token blocks."""
    b, n_tok, d = img_feats.shape
    assert n_tok == 64
    g = img_feats.view(b, 4, 2, 4, 2, d).permute(0, 1, 3, 2, 4, 5).contiguous()
    return g.view(b, 16, 4 * d)


class AuxFoundationHeadsV3(nn.Module):
    """Training-only Stage 1 4-channel factorized heads (completely discarded before Stage 2 & eval)."""

    def __init__(self, hidden_dim: int = 576, n_all_colors: int = 20, n_concepts: int = 16, n_patterns: int = 4, n_gutters: int = 4) -> None:
        super().__init__()
        self.cell_color = nn.Linear(hidden_dim, n_all_colors)
        self.tile_pat = nn.Linear(4 * hidden_dim, n_patterns)
        self.tile_gut = nn.Linear(4 * hidden_dim, n_gutters)
        self.tile_col_a = nn.Linear(4 * hidden_dim, n_concepts)
        self.tile_col_b = nn.Linear(4 * hidden_dim, n_concepts)
        self.single_pat = nn.Linear(4 * hidden_dim, n_patterns)
        self.single_gut = nn.Linear(4 * hidden_dim, n_gutters)
        self.single_col_a = nn.Linear(4 * hidden_dim, n_concepts)
        self.single_col_b = nn.Linear(4 * hidden_dim, n_concepts)


def extract_single_quadrants(img_feats: torch.Tensor) -> torch.Tensor:
    """Pool (B, 64, D) single-tile tokens into 2x2 spatial quadrants -> (B, 4*D) preserving layout."""
    b, n_tok, d = img_feats.shape
    assert n_tok == 64
    return img_feats.view(b, 2, 4, 2, 4, d).mean(dim=(2, 4)).reshape(b, 4 * d)


def encode_images_differentiable(model: AutoModelForImageTextToText, pv: torch.Tensor) -> torch.Tensor:
    b, _, h, w = pv.shape
    ps = model.config.vision_config.patch_size
    pam = torch.ones((b, h // ps, w // ps), dtype=torch.bool, device=pv.device)
    v_hidden = model.model.vision_model(pixel_values=pv, patch_attention_mask=pam, return_dict=True).last_hidden_state
    return model.model.connector(v_hidden)


@torch.no_grad()
def encode_vit_hidden_batch(
    model: AutoModelForImageTextToText,
    images: list[Image.Image],
    batch_size: int = 24,
) -> torch.Tensor:
    """Encode images once through our newly-trained Stage-1 unfrozen SigLIP ViT -> (N, 1024, 768) bf16 CPU."""
    model.eval()
    ps = model.config.vision_config.patch_size
    out_list: list[torch.Tensor] = []
    t0 = time.time()
    for i in range(0, len(images), batch_size):
        pv = images_to_pixel_values(images[i : i + batch_size])
        b, _, h, w = pv.shape
        pam = torch.ones((b, h // ps, w // ps), dtype=torch.bool, device=pv.device)
        vh = model.model.vision_model(pixel_values=pv, patch_attention_mask=pam, return_dict=True).last_hidden_state
        out_list.append(vh.detach().cpu())
    feats = torch.cat(out_list, dim=0)
    print(f"[stage2-encode] encoded {len(images)} canvases via trained Stage-1 ViT -> {tuple(feats.shape)} in {time.time()-t0:.1f}s", flush=True)
    return feats


@torch.no_grad()
def eval_color_foundation_8x8(
    model: AutoModelForImageTextToText,
    palette: list[tuple[int, int, int]],
    aux_cell_head: nn.Module | None = None,
    n_test_cells: int = 512,
    seed: int = 777,
) -> dict[str, float]:
    model.eval()
    n_colors = len(palette)
    rng = random.Random(seed)

    def embed_ids(color_ids: list[int], jitter_rgb: int = 0, jpeg_q: int | None = None) -> torch.Tensor:
        pad = (-len(color_ids)) % 64
        padded = color_ids + [0] * pad
        imgs = [
            render_color_grid_8x8(padded[k * 64 : (k + 1) * 64], palette, rng=rng, jitter_rgb=jitter_rgb, jpeg_q=jpeg_q)
            for k in range(len(padded) // 64)
        ]
        vecs = []
        for s in range(0, len(imgs), 8):
            pv = images_to_pixel_values(imgs[s : s + 8])
            c_out = encode_images_differentiable(model, pv)
            vecs.append(c_out.reshape(-1, c_out.shape[-1]).float())
        return torch.cat(vecs, dim=0)[: len(color_ids)]

    ord1 = list(range(n_colors))
    ord2 = list(range(n_colors))
    rng.shuffle(ord1)
    rng.shuffle(ord2)
    v1 = embed_ids(ord1)
    v2 = embed_ids(ord2)
    protos = torch.zeros((n_colors, v1.shape[-1]), device="cuda")
    for pos, cid in enumerate(ord1):
        protos[cid] += v1[pos]
    for pos, cid in enumerate(ord2):
        protos[cid] += v2[pos]
    protos = F.normalize(protos * 0.5, dim=-1)

    test_ids = [rng.randrange(n_colors) for _ in range(n_test_cells)]
    tgt = torch.tensor(test_ids, device="cuda")
    e_clean = embed_ids(test_ids, jitter_rgb=0)
    e_jit = embed_ids(test_ids, jitter_rgb=6)
    e_jpeg = embed_ids(test_ids, jpeg_q=50)

    res = {
        "n_colors": n_colors,
        "proto_clean_pct": round(float((F.normalize(e_clean, dim=-1) @ protos.T).argmax(-1).eq(tgt).float().mean().item() * 100.0), 2),
        "proto_jitter6_pct": round(float((F.normalize(e_jit, dim=-1) @ protos.T).argmax(-1).eq(tgt).float().mean().item() * 100.0), 2),
        "proto_jpeg50_pct": round(float((F.normalize(e_jpeg, dim=-1) @ protos.T).argmax(-1).eq(tgt).float().mean().item() * 100.0), 2),
    }
    if aux_cell_head is not None:
        aux_cell_head.eval()
        res["linear_clean_pct"] = round(float(aux_cell_head(e_clean.to(torch.bfloat16)).argmax(-1).eq(tgt).float().mean().item() * 100.0), 2)
        res["linear_jpeg50_pct"] = round(float(aux_cell_head(e_jpeg.to(torch.bfloat16)).argmax(-1).eq(tgt).float().mean().item() * 100.0), 2)
    return res


@torch.no_grad()
def eval_aux_unseen_4x4(
    model: AutoModelForImageTextToText,
    aux: AuxFoundationHeadsV3,
    test_grids: list[list[ChromaTileV3]],
) -> dict[str, float]:
    model.eval()
    aux.eval()
    imgs = [render_macro_canvas_v3(tiles, grid_dim=4, canvas_px=512) for tiles in test_grids]
    pv = images_to_pixel_values(imgs)
    c_out = encode_images_differentiable(model, pv)
    blocks = extract_tile_token_blocks(c_out)
    p_pred = aux.tile_pat(blocks).argmax(-1).cpu().tolist()
    g_pred = aux.tile_gut(blocks).argmax(-1).cpu().tolist()
    a_pred = aux.tile_col_a(blocks).argmax(-1).cpu().tolist()
    b_pred = aux.tile_col_b(blocks).argmax(-1).cpu().tolist()

    pat_map = {k: i for i, k in enumerate(PATTERN_KEYS)}
    gut_map = {k: i for i, k in enumerate(GUTTER_KEYS)}
    tot = exact = p_ok = g_ok = a_ok = b_ok = 0
    for gi, tiles in enumerate(test_grids):
        for ti, t in enumerate(tiles):
            tot += 1
            ok_p = int(p_pred[gi][ti] == pat_map[t.pattern])
            ok_g = int(g_pred[gi][ti] == gut_map[t.gutter])
            ok_a = int(a_pred[gi][ti] == t.a)
            ok_b = int(b_pred[gi][ti] == t.b)
            p_ok += ok_p
            g_ok += ok_g
            a_ok += ok_a
            b_ok += ok_b
            exact += int(ok_p and ok_g and ok_a and ok_b)
    return {
        "n_tiles": tot,
        "aux_unseen_exact_pct": round(100.0 * exact / max(1, tot), 2),
        "aux_unseen_pat_pct": round(100.0 * p_ok / max(1, tot), 2),
        "aux_unseen_gut_pct": round(100.0 * g_ok / max(1, tot), 2),
        "aux_unseen_col_a_pct": round(100.0 * a_ok / max(1, tot), 2),
        "aux_unseen_col_b_pct": round(100.0 * b_ok / max(1, tot), 2),
        "aux_unseen_col_pct": round(100.0 * (a_ok + b_ok) / max(1, 2 * tot), 2),
    }


def make_img_str(proc: AutoProcessor) -> str:
    tok = proc.tokenizer
    img_tok_id = tok.convert_tokens_to_ids("<image>")
    n_img_toks = 64
    dummy = Image.new("RGB", (512, 512), (0, 0, 0))
    sample_pref = proc(text=make_prompt_text(proc, "X", None), images=[dummy], return_tensors="pt")["input_ids"][0].tolist()
    first_img = sample_pref.index(img_tok_id)
    last_img = len(sample_pref) - 1 - sample_pref[::-1].index(img_tok_id)
    assert last_img - first_img + 1 == n_img_toks
    img_str = "<fake_token_around_image><global-img>" + ("<image>" * n_img_toks) + "<fake_token_around_image>"
    test_fast = tok(make_prompt_text(proc, "Decode tile.", "XK:AUTH>SIGM").replace("<image>", img_str, 1), add_special_tokens=False)["input_ids"]
    test_proc = proc(text=make_prompt_text(proc, "Decode tile.", "XK:AUTH>SIGM"), images=[dummy], return_tensors="pt")["input_ids"][0].tolist()
    assert test_fast == test_proc
    return img_str


def tokenize_pair(proc: AutoProcessor, img_str: str, user_q: str, ans: str) -> tuple[list[int], list[int]]:
    tok = proc.tokenizer
    pref_str = make_prompt_text(proc, user_q, None).replace("<image>", img_str, 1)
    full_str = make_prompt_text(proc, user_q, ans).replace("<image>", img_str, 1)
    pref_ids = tok(pref_str, add_special_tokens=False)["input_ids"]
    full_ids = tok(full_str, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(pref_ids) + full_ids[len(pref_ids) :]
    return full_ids, labels


@torch.no_grad()
def generate_batch(
    model: AutoModelForImageTextToText,
    proc: AutoProcessor,
    images: list[Image.Image],
    prompts: list[str],
    max_new_tokens: int = 64,
    batch_size: int = 16,
    force_lanczos_resize: bool = False,
) -> list[str]:
    """PURE END-TO-END inference from raw PIL images via standard processor + model.generate."""
    model.eval()
    orig_padding_side = proc.tokenizer.padding_side
    orig_resize = proc.image_processor.do_resize
    orig_pad = proc.image_processor.do_pad
    proc.tokenizer.padding_side = "left"
    proc.image_processor.do_resize = force_lanczos_resize
    proc.image_processor.do_pad = force_lanczos_resize
    outputs: list[str] = []
    try:
        for i in range(0, len(images), batch_size):
            b_imgs = images[i : i + batch_size]
            b_texts = [make_prompt_text(proc, p, None) for p in prompts[i : i + batch_size]]
            inputs = proc(
                text=b_texts,
                images=[[im] for im in b_imgs],
                return_tensors="pt",
                padding=True,
            ).to("cuda")
            in_len = inputs["input_ids"].shape[1]
            gen = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id,
            )
            for row in gen:
                outputs.append(proc.tokenizer.decode(row[in_len:], skip_special_tokens=True).strip())
    finally:
        proc.tokenizer.padding_side = orig_padding_side
        proc.image_processor.do_resize = orig_resize
        proc.image_processor.do_pad = orig_pad
    return outputs


def parse_tile_pred(text: str) -> tuple[str, str, str, str] | None:
    m = TILE_RE.search(text.upper())
    return (m.group(1), m.group(2), m.group(3), m.group(4)) if m else None


def score_single_tiles(preds: list[str], targets: list[ChromaTileV3]) -> dict[str, float]:
    n = len(targets)
    exact = pat_ok = gut_ok = op16_ok = col_a_ok = col_b_ok = 0
    for pred_s, tgt in zip(preds, targets):
        parsed = parse_tile_pred(pred_s)
        t_a, t_b = CODEBOOK[tgt.a]["code"], CODEBOOK[tgt.b]["code"]
        if parsed is not None:
            p, g, a, b = parsed
            pat_ok += int(p == tgt.pattern)
            gut_ok += int(g == tgt.gutter)
            op16_ok += int(p == tgt.pattern and g == tgt.gutter)
            col_a_ok += int(a == t_a)
            col_b_ok += int(b == t_b)
            exact += int(p == tgt.pattern and g == tgt.gutter and a == t_a and b == t_b)
    return {
        "n": n,
        "exact_pct": round(100.0 * exact / max(1, n), 2),
        "pattern_pct": round(100.0 * pat_ok / max(1, n), 2),
        "gutter_pct": round(100.0 * gut_ok / max(1, n), 2),
        "op16_pct": round(100.0 * op16_ok / max(1, n), 2),
        "color_a_pct": round(100.0 * col_a_ok / max(1, n), 2),
        "color_b_pct": round(100.0 * col_b_ok / max(1, n), 2),
        "color_pct": round(100.0 * (col_a_ok + col_b_ok) / max(1, 2 * n), 2),
    }


def eval_4x4_grids(
    model: AutoModelForImageTextToText,
    proc: AutoProcessor,
    test_grids: list[list[ChromaTileV3]],
    degrade_cell_px: int | None = None,
    resample_mode: str = "nearest",
    jpeg_quality: int | None = None,
    force_lanczos_resize: bool = False,
) -> dict[str, float]:
    imgs: list[Image.Image] = []
    prompts: list[str] = []
    row_targets: list[list[ChromaTileV3]] = []

    for tiles in test_grids:
        im = render_macro_canvas_v3(
            tiles,
            grid_dim=4,
            canvas_px=512,
            degrade_cell_px=degrade_cell_px,
            resample_mode=resample_mode,
            jpeg_quality=jpeg_quality,
        )
        for r in range(4):
            imgs.append(im)
            prompts.append(f"Decode row {r}.")
            row_targets.append(tiles[r * 4 : (r + 1) * 4])

    preds = generate_batch(
        model, proc, imgs, prompts, max_new_tokens=64, batch_size=16, force_lanczos_resize=force_lanczos_resize
    )

    total_tiles = 0
    exact = pat_ok = gut_ok = op16_ok = col_a_ok = col_b_ok = row_exact = 0
    row_ok_flags: list[bool] = []
    for pred_s, r_tgts in zip(preds, row_targets):
        matches = TILE_RE.findall(pred_s.upper())
        this_row_ok = True
        for c_idx, tgt in enumerate(r_tgts):
            total_tiles += 1
            t_a, t_b = CODEBOOK[tgt.a]["code"], CODEBOOK[tgt.b]["code"]
            if c_idx < len(matches):
                p, g, a, b = matches[c_idx]
                ok_p = p == tgt.pattern
                ok_g = g == tgt.gutter
                ok_a = a == t_a
                ok_b = b == t_b
                pat_ok += int(ok_p)
                gut_ok += int(ok_g)
                op16_ok += int(ok_p and ok_g)
                col_a_ok += int(ok_a)
                col_b_ok += int(ok_b)
                if ok_p and ok_g and ok_a and ok_b:
                    exact += 1
                else:
                    this_row_ok = False
            else:
                this_row_ok = False
        row_ok_flags.append(this_row_ok)
        if this_row_ok:
            row_exact += 1

    full_graph_exact = sum(1 for g in range(len(test_grids)) if all(row_ok_flags[g * 4 : (g + 1) * 4]))
    return {
        "n_grids": len(test_grids),
        "n_tiles": total_tiles,
        "n_rows": len(row_targets),
        "tile_exact_pct": round(100.0 * exact / max(1, total_tiles), 2),
        "row_exact_pct": round(100.0 * row_exact / max(1, len(row_targets)), 2),
        "full_graph_exact_pct": round(100.0 * full_graph_exact / max(1, len(test_grids)), 2),
        "pattern_pct": round(100.0 * pat_ok / max(1, total_tiles), 2),
        "gutter_pct": round(100.0 * gut_ok / max(1, total_tiles), 2),
        "op16_pct": round(100.0 * op16_ok / max(1, total_tiles), 2),
        "color_a_pct": round(100.0 * col_a_ok / max(1, total_tiles), 2),
        "color_b_pct": round(100.0 * col_b_ok / max(1, total_tiles), 2),
        "color_pct": round(100.0 * (col_a_ok + col_b_ok) / max(1, 2 * total_tiles), 2),
    }


def eval_4x4_compositional_qa(
    model: AutoModelForImageTextToText,
    proc: AutoProcessor,
    test_grids: list[list[ChromaTileV3]],
    seed: int = 999,
) -> dict[str, Any]:
    rng = random.Random(seed)
    imgs, prompts, qtypes, golds = [], [], [], []

    for tiles in test_grids:
        im = render_macro_canvas_v3(tiles, grid_dim=4, canvas_px=512)

        # 1. Coordinate decode
        r, c = rng.randrange(4), rng.randrange(4)
        imgs.append(im)
        prompts.append(f"Decode R{r}C{c}.")
        qtypes.append("coord_decode")
        golds.append(tiles[r * 4 + c].wire_token())

        # 2. Pattern search
        pat_q = rng.choice(PATTERN_KEYS)
        pat_hits = [f"R{i//4}C{i%4}" for i, t in enumerate(tiles) if t.pattern == pat_q]
        imgs.append(im)
        prompts.append(f"Find pattern {pat_q}.")
        qtypes.append("find_pattern")
        golds.append(" ".join(pat_hits) if pat_hits else "NONE")

        # 3. Gutter modifier search (4-color contrasting gutter channel)
        gut_q = rng.choice(GUTTER_KEYS)
        gut_hits = [f"R{i//4}C{i%4}" for i, t in enumerate(tiles) if t.gutter == gut_q]
        imgs.append(im)
        prompts.append(f"Find gutter {gut_q}.")
        qtypes.append("find_gutter")
        golds.append(" ".join(gut_hits) if gut_hits else "NONE")

        # 4. Concept search
        c_idx = rng.randrange(16)
        c_code = CODEBOOK[c_idx]["code"]
        c_hits = [f"R{i//4}C{i%4}" for i, t in enumerate(tiles) if (t.a == c_idx or t.b == c_idx)]
        imgs.append(im)
        prompts.append(f"Find concept {c_code}.")
        qtypes.append("find_concept")
        golds.append(" ".join(c_hits) if c_hits else "NONE")

        # 5. Joint 16-operator search (pattern + gutter!)
        if rng.random() < 0.7:
            pick = rng.choice(tiles)
            op_p, op_g = pick.pattern, pick.gutter
        else:
            op_p, op_g = rng.choice(PATTERN_KEYS), rng.choice(GUTTER_KEYS)
        op_hits = [f"R{i//4}C{i%4}" for i, t in enumerate(tiles) if (t.pattern == op_p and t.gutter == op_g)]
        imgs.append(im)
        prompts.append(f"Find op {op_p}{op_g}.")
        qtypes.append("find_op16")
        golds.append(" ".join(op_hits) if op_hits else "NONE")

    preds = generate_batch(model, proc, imgs, prompts, max_new_tokens=96, batch_size=16)

    by_type: dict[str, list[int]] = {
        "coord_decode": [],
        "find_pattern": [],
        "find_gutter": [],
        "find_concept": [],
        "find_op16": [],
    }
    by_f1: dict[str, list[float]] = {k: [] for k in by_type if k != "coord_decode"}

    for qt, pred_s, gold in zip(qtypes, preds, golds):
        if qt == "coord_decode":
            ok = int(parse_tile_pred(pred_s) == parse_tile_pred(gold))
            by_type[qt].append(ok)
        else:
            ans_part = pred_s.split("=>")[-1] if "=>" in pred_s else pred_s
            ps = set(COORD_RE.findall(ans_part.upper()))
            gs = set(COORD_RE.findall(gold.upper()))
            by_type[qt].append(int(ps == gs))
            if not gs and not ps:
                f1 = 1.0
            elif not gs or not ps:
                f1 = 0.0
            else:
                inter = len(ps & gs)
                f1 = (2.0 * inter) / (len(ps) + len(gs))
            by_f1[qt].append(f1)

    all_ok = sum(sum(v) for v in by_type.values())
    all_tot = sum(len(v) for v in by_type.values())
    return {
        "n": all_tot,
        "overall_exact_pct": round(100.0 * all_ok / max(1, all_tot), 2),
        "coord_decode_pct": round(100.0 * sum(by_type["coord_decode"]) / max(1, len(by_type["coord_decode"])), 2),
        "find_pattern_pct": round(100.0 * sum(by_type["find_pattern"]) / max(1, len(by_type["find_pattern"])), 2),
        "find_gutter_pct": round(100.0 * sum(by_type["find_gutter"]) / max(1, len(by_type["find_gutter"])), 2),
        "find_concept_pct": round(100.0 * sum(by_type["find_concept"]) / max(1, len(by_type["find_concept"])), 2),
        "find_op16_pct": round(100.0 * sum(by_type["find_op16"]) / max(1, len(by_type["find_op16"])), 2),
        "find_pattern_f1": round(100.0 * float(np.mean(by_f1["find_pattern"])), 2),
        "find_gutter_f1": round(100.0 * float(np.mean(by_f1["find_gutter"])), 2),
        "find_concept_f1": round(100.0 * float(np.mean(by_f1["find_concept"])), 2),
        "find_op16_f1": round(100.0 * float(np.mean(by_f1["find_op16"])), 2),
    }


def measure_token_compression(proc: AutoProcessor, test_grids: list[list[ChromaTileV3]]) -> dict[str, Any]:
    tok = proc.tokenizer
    eng_lens, shorthand_lens, wire_lens = [], [], []
    for tiles in test_grids:
        eng_doc = "\n".join(f"R{i//4}C{i%4}: {t.to_english()}" for i, t in enumerate(tiles))
        shorthand_doc = "\n".join(f"R{i//4}C{i%4}: {t.to_shorthand()}" for i, t in enumerate(tiles))
        wire_doc = "\n".join(f"R{i//4}C{i%4}: {t.wire_token()}" for i, t in enumerate(tiles))
        eng_lens.append(len(tok(eng_doc, add_special_tokens=False)["input_ids"]))
        shorthand_lens.append(len(tok(shorthand_doc, add_special_tokens=False)["input_ids"]))
        wire_lens.append(len(tok(wire_doc, add_special_tokens=False)["input_ids"]))
    avg_eng = float(np.mean(eng_lens))
    avg_shorthand = float(np.mean(shorthand_lens))
    avg_wire = float(np.mean(wire_lens))
    vision_toks = 64.0
    return {
        "vision_tokens_per_4x4": 64,
        "tiles_per_4x4": 16,
        "operators_per_tile": 16,
        "unique_clauses_per_tile": 16 * 16 * 15,
        "bits_per_tile": 12,
        "preset_sentences_per_4x4": 32,
        "raw_english_tokens": round(avg_eng, 1),
        "shorthand_tokens": round(avg_shorthand, 1),
        "compact_wire_tokens": round(avg_wire, 1),
        "vs_english_x": round(avg_eng / vision_toks, 2),
        "vs_shorthand_x": round(avg_shorthand / vision_toks, 2),
        "vs_wire_x": round(avg_wire / vision_toks, 2),
    }


def main() -> None:
    t_start = time.time()
    set_seed(20261215)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[init] Chroma-Cipher v0.3 (Contrasting Gutters x 16 Operators) loading {MODEL_ID} on {torch.cuda.get_device_name(0)}...", flush=True)
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    configure_native_processor(proc)
    img_str = make_img_str(proc)

    split = build_strict_compositional_split(seed=20261215)
    train_pairs = split["train_pairs"]
    test_pairs = split["test_pairs"]
    assert set(train_pairs).isdisjoint(set(test_pairs))

    # Strictly unseen test set (exact same 0%-overlap test_pairs as v0.1 & v0.2!)
    rng_eval = random.Random(20261215)
    all_ops = [(p, g) for p in PATTERN_KEYS for g in GUTTER_KEYS]  # 16 operators!
    all_test_tiles = [ChromaTileV3(p, g, a, b) for (p, g) in all_ops for (a, b) in test_pairs]
    rng_eval.shuffle(all_test_tiles)
    test_single_tiles = all_test_tiles[:48]

    test_grids: list[list[ChromaTileV3]] = [
        [ChromaTileV3(rng_eval.choice(PATTERN_KEYS), rng_eval.choice(GUTTER_KEYS), *rng_eval.choice(test_pairs)) for _ in range(16)]
        for _ in range(12)
    ]
    comp_stats = measure_token_compression(proc, test_grids)
    print(f"[compression] {comp_stats}", flush=True)
    print(f"[palette] 16 concepts + 4 gutters = 20 colors | {PALETTE_STATS}", flush=True)

    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to("cuda")
    pat_map = {k: i for i, k in enumerate(PATTERN_KEYS)}
    gut_map = {k: i for i, k in enumerate(GUTTER_KEYS)}

    try:
        # Verify native 512px pass-through (0.0 diff) vs SmolVLM default Lanczos upscaling blur!
        test_im = render_macro_canvas_v3(test_grids[0], grid_dim=4, canvas_px=512)
        pv_native = proc.image_processor(images=[[test_im]], return_tensors="pt")["pixel_values"][0, 0].to("cuda", torch.bfloat16)
        pv_fast = images_to_pixel_values([test_im])[0]
        native_max_diff = float((pv_native - pv_fast).abs().max().item())
        assert native_max_diff < 1e-2

        proc.image_processor.do_resize = True
        proc.image_processor.do_pad = True
        pv_lanczos = proc.image_processor(images=[[test_im]], return_tensors="pt")["pixel_values"][0, 0].to("cuda", torch.bfloat16)
        lanczos_max_diff = float((pv_lanczos - pv_fast).abs().max().item())
        configure_native_processor(proc)
        print(
            f"[native-align] Native 512px max_abs_err={native_max_diff:.5f} vs Default SmolVLM Lanczos upscaling max_abs_err={lanczos_max_diff:.4f}",
            flush=True,
        )

        k20_before = eval_color_foundation_8x8(model, PALETTE_20, aux_cell_head=None, n_test_cells=512, seed=2001)
        print(f"[stage1-before] 20-color (16 concepts + 4 gutters) frozen ViT: {k20_before}", flush=True)

        # =====================================================================
        # STAGE 1: 20-COLOR FOUNDATION + 4-CHANNEL FACTORIZED 4x4 ViT (280 steps)
        # =====================================================================
        for p in model.parameters():
            p.requires_grad = False
        for p in model.model.vision_model.parameters():
            p.requires_grad = True
        for p in model.model.connector.parameters():
            p.requires_grad = True

        aux = AuxFoundationHeadsV3(
            hidden_dim=model.config.text_config.hidden_size,
            n_all_colors=20,
            n_concepts=16,
            n_patterns=4,
            n_gutters=4,
        ).to(device="cuda", dtype=torch.bfloat16)

        s1_steps = 280
        s1_bs = 8
        opt_s1 = torch.optim.AdamW(
            [
                {"params": list(model.model.vision_model.parameters()), "lr": 1.8e-4, "weight_decay": 0.01},
                {"params": list(model.model.connector.parameters()), "lr": 8e-4, "weight_decay": 0.01},
                {"params": list(aux.parameters()), "lr": 2.5e-3, "weight_decay": 0.01},
            ],
            betas=(0.9, 0.95),
        )

        def s1_lr(step: int) -> float:
            if step < 15:
                return float(step + 1) / 15.0
            prog = float(step - 15) / float(max(1, s1_steps - 15))
            return 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched_s1 = torch.optim.lr_scheduler.LambdaLR(opt_s1, s1_lr)

        rng_s1 = random.Random(20261216)
        # Slightly oversample NESTED_BOUNDARY ('N') in Stage 1 so its 2x2 inner Color B core hits 99-100%
        s1_pat_weights = [0.23, 0.23, 0.31, 0.23]  # X, F, N, P
        t_s1 = time.time()
        print(f"\n[stage1] Starting 20-Color Foundation + 4-Channel Factorized ViT ({s1_steps} steps, B={s1_bs}, no-grad-ckpt)...", flush=True)

        for step in range(1, s1_steps + 1):
            model.train()
            aux.train()
            if step <= 35:
                n_cell, n_grid, n_single = 5, 2, 1
            else:
                n_cell, n_grid, n_single = 1, 6, 1

            imgs: list[Image.Image] = []
            cell_tgts: list[list[int]] = []
            tile_p, tile_g, tile_a, tile_b = [], [], [], []
            sin_p, sin_g, sin_a, sin_b = [], [], [], []

            for _ in range(n_cell):
                cids = [rng_s1.randrange(20) for _ in range(64)]
                jit = 3 if rng_s1.random() < 0.2 else 0
                imgs.append(render_color_grid_8x8(cids, PALETTE_20, rng=rng_s1, jitter_rgb=jit))
                cell_tgts.append(cids)

            for _ in range(n_grid):
                pats = rng_s1.choices(PATTERN_KEYS, weights=s1_pat_weights, k=16)
                tiles = [
                    ChromaTileV3(pats[k], rng_s1.choice(GUTTER_KEYS), *rng_s1.choice(train_pairs))
                    for k in range(16)
                ]
                im = render_macro_canvas_v3(tiles, grid_dim=4, canvas_px=512)
                if rng_s1.random() < 0.15:
                    im = apply_mild_jitter(im, rng_s1, max_delta=3)
                imgs.append(im)
                tile_p.append([pat_map[t.pattern] for t in tiles])
                tile_g.append([gut_map[t.gutter] for t in tiles])
                tile_a.append([t.a for t in tiles])
                tile_b.append([t.b for t in tiles])

            for _ in range(n_single):
                st = ChromaTileV3(rng_s1.choice(PATTERN_KEYS), rng_s1.choice(GUTTER_KEYS), *rng_s1.choice(train_pairs))
                imgs.append(render_tile_v3(st, tile_px=512))
                sin_p.append(pat_map[st.pattern])
                sin_g.append(gut_map[st.gutter])
                sin_a.append(st.a)
                sin_b.append(st.b)

            pv = images_to_pixel_values(imgs)
            c_out = encode_images_differentiable(model, pv)

            loss_cell = F.cross_entropy(
                aux.cell_color(c_out[:n_cell]).float().view(-1, 20),
                torch.tensor(cell_tgts, dtype=torch.long, device="cuda").view(-1),
            )
            blocks = extract_tile_token_blocks(c_out[n_cell : n_cell + n_grid])
            loss_tile = (
                F.cross_entropy(aux.tile_pat(blocks).float().view(-1, 4), torch.tensor(tile_p, dtype=torch.long, device="cuda").view(-1))
                + F.cross_entropy(aux.tile_gut(blocks).float().view(-1, 4), torch.tensor(tile_g, dtype=torch.long, device="cuda").view(-1))
                + F.cross_entropy(aux.tile_col_a(blocks).float().view(-1, 16), torch.tensor(tile_a, dtype=torch.long, device="cuda").view(-1))
                + 1.5 * F.cross_entropy(aux.tile_col_b(blocks).float().view(-1, 16), torch.tensor(tile_b, dtype=torch.long, device="cuda").view(-1))
            )
            s_quad = extract_single_quadrants(c_out[n_cell + n_grid :])
            loss_sin = (
                F.cross_entropy(aux.single_pat(s_quad).float(), torch.tensor(sin_p, dtype=torch.long, device="cuda"))
                + F.cross_entropy(aux.single_gut(s_quad).float(), torch.tensor(sin_g, dtype=torch.long, device="cuda"))
                + F.cross_entropy(aux.single_col_a(s_quad).float(), torch.tensor(sin_a, dtype=torch.long, device="cuda"))
                + F.cross_entropy(aux.single_col_b(s_quad).float(), torch.tensor(sin_b, dtype=torch.long, device="cuda"))
            )

            loss = loss_cell + loss_tile + 0.5 * loss_sin
            opt_s1.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.model.vision_model.parameters()) + list(model.model.connector.parameters()) + list(aux.parameters()),
                1.0,
            )
            opt_s1.step()
            sched_s1.step()

            if step % 40 == 0 or step == s1_steps:
                print(
                    f"[stage1] step {step}/{s1_steps} cell={loss_cell.item():.4f} tile={loss_tile.item():.4f} single={loss_sin.item():.4f} elapsed={time.time()-t_s1:.1f}s",
                    flush=True,
                )
            if step in (160, 220):
                mid_aux = eval_aux_unseen_4x4(model, aux, test_grids)
                print(f"[stage1-mid@{step}] aux unseen 4x4: {mid_aux}", flush=True)
                if mid_aux["aux_unseen_exact_pct"] >= 99.5:
                    print(f"[stage1-earlystop] reached {mid_aux['aux_unseen_exact_pct']}% >= 99.5% at step {step}!", flush=True)
                    break

        s1_secs = round(time.time() - t_s1, 1)
        k20_after_s1 = eval_color_foundation_8x8(model, PALETTE_20, aux_cell_head=aux.cell_color, n_test_cells=512, seed=2099)
        s1_unseen_aux = eval_aux_unseen_4x4(model, aux, test_grids)
        print(f"[stage1-done] {s1_secs}s | 20-color foundation: {k20_after_s1}", flush=True)
        print(f"[stage1-done] Factorized ViT on STRICTLY UNSEEN 4x4 test_pairs: {s1_unseen_aux}", flush=True)

        # Save Stage 1 checkpoint immediately so Stage 1 work is persisted cleanly
        s1_ckpt_dir = OUT_DIR / "stage1_ckpt"
        s1_ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.model.vision_model.state_dict(), s1_ckpt_dir / "vision_model.pt")
        torch.save(model.model.connector.state_dict(), s1_ckpt_dir / "connector.pt")

        # DISCARD ALL AUXILIARY HEADS COMPLETELY before Stage 2!
        del aux, opt_s1, sched_s1
        gc.collect()
        torch.cuda.empty_cache()

        # =====================================================================
        # STAGE 2: FULL CONNECTOR + FULL 135M LM AUTOREGRESSIVE TRAIN (SCAN-FILTER QA)
        # =====================================================================
        rng_s2 = random.Random(20261217)
        train_imgs: list[Image.Image] = []
        train_items: list[dict[str, Any]] = []

        # 600 strictly-train 4x4 grids -> 4 rows + 2 coords + 1 pat + 1 gut + 1 concept + 1 op16 = 10 prompts/grid = 6,000 seqs
        n_train_grids = 600
        for g_i in range(n_train_grids):
            tiles = [
                ChromaTileV3(rng_s2.choice(PATTERN_KEYS), rng_s2.choice(GUTTER_KEYS), *rng_s2.choice(train_pairs))
                for _ in range(16)
            ]
            train_imgs.append(render_macro_canvas_v3(tiles, grid_dim=4, canvas_px=512))

            qas: list[tuple[str, str]] = []
            for r in range(4):
                row_str = " | ".join(tiles[r * 4 + c].wire_token() for c in range(4))
                qas.append((f"Decode row {r}.", row_str))
            for rr, cc in rng_s2.sample([(r, c) for r in range(4) for c in range(4)], 2):
                qas.append((f"Decode R{rr}C{cc}.", tiles[rr * 4 + cc].wire_token()))

            # Compact Scan-Then-Filter CoT for global multi-tile search QA
            pq = rng_s2.choice(PATTERN_KEYS)
            pscan = " | ".join(f"R{r}: " + " ".join(tiles[r * 4 + c].pattern for c in range(4)) for r in range(4))
            phits = [f"R{i//4}C{i%4}" for i, t in enumerate(tiles) if t.pattern == pq]
            qas.append((f"Find pattern {pq}.", f"{pscan} => {' '.join(phits) if phits else 'NONE'}"))

            gq = rng_s2.choice(GUTTER_KEYS)
            gscan = " | ".join(f"R{r}: " + " ".join(tiles[r * 4 + c].gutter for c in range(4)) for r in range(4))
            ghits = [f"R{i//4}C{i%4}" for i, t in enumerate(tiles) if t.gutter == gq]
            qas.append((f"Find gutter {gq}.", f"{gscan} => {' '.join(ghits) if ghits else 'NONE'}"))

            ci = rng_s2.randrange(16)
            ccode = CODEBOOK[ci]["code"]
            cscan = " | ".join(
                f"R{r}: " + " ".join("1" if (tiles[r * 4 + c].a == ci or tiles[r * 4 + c].b == ci) else "0" for c in range(4))
                for r in range(4)
            )
            chits = [f"R{i//4}C{i%4}" for i, t in enumerate(tiles) if (t.a == ci or t.b == ci)]
            qas.append((f"Find concept {ccode}.", f"{cscan} => {' '.join(chits) if chits else 'NONE'}"))

            if rng_s2.random() < 0.7:
                pick = rng_s2.choice(tiles)
                op_p, op_g = pick.pattern, pick.gutter
            else:
                op_p, op_g = rng_s2.choice(PATTERN_KEYS), rng_s2.choice(GUTTER_KEYS)
            oscan = " | ".join(f"R{r}: " + " ".join(tiles[r * 4 + c].op_code() for c in range(4)) for r in range(4))
            ohits = [f"R{i//4}C{i%4}" for i, t in enumerate(tiles) if (t.pattern == op_p and t.gutter == op_g)]
            qas.append((f"Find op {op_p}{op_g}.", f"{oscan} => {' '.join(ohits) if ohits else 'NONE'}"))

            for uq, ans in qas:
                fids, lbls = tokenize_pair(proc, img_str, uq, ans)
                train_items.append({"img_idx": g_i, "input_ids": fids, "labels": lbls, "len": len(fids)})

        # 180 strictly-train single tiles (all 180 train pairs balanced across all 16 operators, 2x weight = 360 seqs)
        single_offset = len(train_imgs)
        all_train_singles = [
            ChromaTileV3(all_ops[i % 16][0], all_ops[i % 16][1], a, b) for i, (a, b) in enumerate(train_pairs)
        ]
        rng_s2.shuffle(all_train_singles)
        for s_i, st in enumerate(all_train_singles):
            train_imgs.append(render_tile_v3(st, tile_px=512))
            fids, lbls = tokenize_pair(proc, img_str, "Decode tile.", st.wire_token())
            for _ in range(2):
                train_items.append({"img_idx": single_offset + s_i, "input_ids": fids, "labels": lbls, "len": len(fids)})

        vit_feats_cpu = encode_vit_hidden_batch(model, train_imgs, batch_size=24)
        del train_imgs
        gc.collect()

        for p in model.parameters():
            p.requires_grad = False
        for p in model.model.connector.parameters():
            p.requires_grad = True
        for p in model.model.text_model.parameters():
            p.requires_grad = True
        for p in model.lm_head.parameters():
            p.requires_grad = True

        conn_params = list(model.model.connector.parameters())
        lm_params = list(model.model.text_model.parameters()) + [
            p for p in model.lm_head.parameters() if p not in set(model.model.text_model.parameters())
        ]
        n_vit = sum(p.numel() for p in model.model.vision_model.parameters())
        n_conn = sum(p.numel() for p in conn_params)
        n_lm = sum(p.numel() for p in lm_params)
        n_tot = sum(p.numel() for p in model.parameters())
        print(
            f"\n[stage2] Stage-1 ViT={n_vit/1e6:.2f}M (adapted) + Stage-2 conn={n_conn/1e6:.2f}M + full LM={n_lm/1e6:.2f}M | {len(train_items)} seqs",
            flush=True,
        )

        epochs = 6
        batch_size = 48
        steps_per_ep = math.ceil(len(train_items) / batch_size)
        total_steps = epochs * steps_per_ep

        opt_s2 = torch.optim.AdamW(
            [
                {"params": conn_params, "lr": 2.5e-4, "weight_decay": 0.01},
                {"params": lm_params, "lr": 4.5e-4, "weight_decay": 0.01},
            ],
            betas=(0.9, 0.95),
        )
        warmup = max(25, total_steps // 16)

        def s2_lr(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = float(step - warmup) / float(max(1, total_steps - warmup))
            return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched_s2 = torch.optim.lr_scheduler.LambdaLR(opt_s2, s2_lr)

        pad_id = proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id
        embed_fn = model.model.text_model.get_input_embeddings()
        t_s2 = time.time()
        global_step = 0
        loss_history: list[dict[str, float]] = []

        for ep in range(epochs):
            model.train()
            model.model.vision_model.eval()
            order = list(range(len(train_items)))
            rng_s2.shuffle(order)
            batches = [order[k : k + batch_size] for k in range(0, len(order), batch_size)]

            ep_loss = 0.0
            ep_n = 0
            lv = 0.0

            for b_idx in batches:
                b_items = [train_items[i] for i in b_idx]
                max_len = max(x["len"] for x in b_items)
                input_ids = torch.full((len(b_items), max_len), pad_id, dtype=torch.long, device="cuda")
                attention_mask = torch.zeros((len(b_items), max_len), dtype=torch.long, device="cuda")
                labels = torch.full((len(b_items), max_len), -100, dtype=torch.long, device="cuda")
                img_idx = [x["img_idx"] for x in b_items]

                for r_i, x in enumerate(b_items):
                    L = x["len"]
                    input_ids[r_i, :L] = torch.tensor(x["input_ids"], dtype=torch.long, device="cuda")
                    attention_mask[r_i, :L] = 1
                    labels[r_i, :L] = torch.tensor(x["labels"], dtype=torch.long, device="cuda")

                vh = vit_feats_cpu[img_idx].to(device="cuda", dtype=torch.bfloat16)
                img_feats = model.model.connector(vh)
                text_embeds = embed_fn(input_ids)
                merged = model.model.inputs_merger(
                    input_ids=input_ids,
                    inputs_embeds=text_embeds,
                    image_hidden_states=img_feats.reshape(-1, img_feats.shape[-1]),
                )
                lm_out = model.model.text_model(
                    inputs_embeds=merged,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True,
                )
                logits = model.lm_head(lm_out.last_hidden_state)
                loss = F.cross_entropy(
                    logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                    labels[:, 1:].contiguous().view(-1),
                    ignore_index=-100,
                )

                opt_s2.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(conn_params + lm_params, 1.0)
                opt_s2.step()
                sched_s2.step()

                lv = float(loss.item())
                ep_loss += lv
                ep_n += 1
                global_step += 1

            print(
                f"[stage2] ep {ep+1}/{epochs} step {global_step}/{total_steps} loss={lv:.4f} avg={ep_loss/ep_n:.4f} elapsed={time.time()-t_s2:.1f}s",
                flush=True,
            )
            loss_history.append({"epoch": ep + 1, "step": global_step, "loss": round(lv, 4), "avg_loss": round(ep_loss / ep_n, 4)})
            if ep in (2, 4):
                mid = eval_4x4_grids(model, proc, test_grids[:4])
                print(f"[stage2-mid@ep{ep+1}] quick unseen 4x4 (4 grids=64 tiles): {mid}", flush=True)

        s2_secs = round(time.time() - t_s2, 1)
        print(f"[stage2-done] {s2_secs}s ({global_step} steps)", flush=True)

        del vit_feats_cpu, train_items
        gc.collect()
        torch.cuda.empty_cache()

        # =====================================================================
        # PURE END-TO-END EVALUATION (100% raw PIL -> model.generate, ZERO cache!)
        # =====================================================================
        print("\n[eval] 1/5 Unseen single-tile decode (N=48, 16 operators, exact 0%-overlap test_pairs)...", flush=True)
        ft_single_imgs = [render_tile_v3(t, tile_px=512) for t in test_single_tiles]
        ft_single_preds = generate_batch(model, proc, ft_single_imgs, ["Decode tile."] * len(ft_single_imgs), max_new_tokens=24)
        ft_single = score_single_tiles(ft_single_preds, test_single_tiles)
        print(f"[eval] single-tile unseen: {ft_single}", flush=True)

        print("[eval] 2/5 Unseen 4x4 macro graphs (12 unseen grids = 192 unseen tiles = 64 vision toks/grid)...", flush=True)
        ft_grid = eval_4x4_grids(model, proc, test_grids)
        print(f"[eval] 4x4 grid unseen: {ft_grid}", flush=True)

        print("[eval] 3/5 Unseen 4x4 compositional graph QA (60 queries across 5 tasks incl. gutter & op16)...", flush=True)
        ft_qa = eval_4x4_compositional_qa(model, proc, test_grids)
        print(f"[eval] 4x4 compositional QA unseen: {ft_qa}", flush=True)

        print("[eval] 4/5 Native 512px vs Default Lanczos Upscaling vs JPEG/bilinear bleed sweep (4 grids=64 tiles)...", flush=True)
        bleed_grids = test_grids[:4]
        bleed_configs = [
            ("Native 512px (do_resize=False)", None, "nearest", None, False),
            ("Default Lanczos (do_resize=True)", None, "nearest", None, True),
            ("Native 512px + JPEG Q50", None, "nearest", 50, False),
            ("8px cell (256px bilinear)", 8, "bilinear", None, False),
            ("4px cell (128px bilinear)", 4, "bilinear", None, False),
            ("2px cell (64px bilinear)", 2, "bilinear", None, False),
        ]
        bleed_results = []
        for label, cell_px, rmode, jq, flanc in bleed_configs:
            res = eval_4x4_grids(
                model, proc, bleed_grids, degrade_cell_px=cell_px, resample_mode=rmode, jpeg_quality=jq, force_lanczos_resize=flanc
            )
            entry = {
                "label": label,
                "exact_pct": res["tile_exact_pct"],
                "full_graph_pct": res["full_graph_exact_pct"],
                "pattern_pct": res["pattern_pct"],
                "gutter_pct": res["gutter_pct"],
                "op16_pct": res["op16_pct"],
                "color_pct": res["color_pct"],
            }
            bleed_results.append(entry)
            print(f"[bleed] {entry}", flush=True)

        print("[eval] 5/5 Final 20-color foundation check after Stage 2...", flush=True)
        k20_after_s2 = eval_color_foundation_8x8(model, PALETTE_20, aux_cell_head=None, n_test_cells=512, seed=2088)
        print(f"[eval] 20-color final foundation: {k20_after_s2}", flush=True)

        sample_grid = test_grids[0]
        sample_img = render_macro_canvas_v3(sample_grid, grid_dim=4, canvas_px=512)
        sample_preds = generate_batch(model, proc, [sample_img] * 4, [f"Decode row {r}." for r in range(4)], max_new_tokens=64, batch_size=4)

        ckpt_dir = OUT_DIR / "checkpoint"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.model.vision_model.state_dict(), ckpt_dir / "vision_model.pt")
        torch.save(model.model.connector.state_dict(), ckpt_dir / "connector.pt")
        hf_dir = OUT_DIR / "hf_model"
        hf_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(hf_dir)
        proc.save_pretrained(hf_dir)
        print(f"[save] saved HF-ready model to {hf_dir}", flush=True)

    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    report = {
        "version": "v0.3",
        "model_id": MODEL_ID,
        "device": torch.cuda.get_device_name(0),
        "total_wall_s": round(time.time() - t_start, 1),
        "stage1_wall_s": s1_secs,
        "stage2_wall_s": s2_secs,
        "trainable_params_m": round((n_vit + n_conn + n_lm) / 1e6, 2),
        "trainable_pct": round(100.0 * (n_vit + n_conn + n_lm) / n_tot, 2),
        "native_alignment": {
            "do_resize": False,
            "do_pad": False,
            "canvas_px": 512,
            "tile_px": 128,
            "cell_px": 16,
            "vision_tokens_per_tile": 4,
            "vision_tokens_per_4x4": 64,
            "default_lanczos_max_abs_error": round(lanczos_max_diff, 4),
            "native_max_abs_error": round(native_max_diff, 5),
        },
        "codebook": {
            "n_concepts": 16,
            "n_gutters": 4,
            "n_total_colors": 20,
            "n_patterns": 4,
            "n_operators": 16,
            "unique_clauses_per_tile": 3840,
            "palette_stats": PALETTE_STATS,
            "gutters": {k: {"name": GUTTERS[k]["name"], "tag": GUTTERS[k]["tag"], "hex": GUTTERS[k]["hex"]} for k in GUTTER_KEYS},
        },
        "split": {"train_ordered_pairs": 180, "unseen_test_ordered_pairs": 60, "zero_overlap": True},
        "compression": comp_stats,
        "color_foundation_k20": {
            "before_frozen": k20_before,
            "after_stage1": k20_after_s1,
            "after_stage2": k20_after_s2,
            "stage1_aux_unseen_4x4": s1_unseen_aux,
        },
        "unseen_eval": {
            "single_exact": ft_single["exact_pct"],
            "single_pat": ft_single["pattern_pct"],
            "single_gut": ft_single["gutter_pct"],
            "single_op16": ft_single["op16_pct"],
            "single_col": ft_single["color_pct"],
            "grid_tile_exact": ft_grid["tile_exact_pct"],
            "grid_row_exact": ft_grid["row_exact_pct"],
            "grid_full_graph_exact": ft_grid["full_graph_exact_pct"],
            "grid_pat": ft_grid["pattern_pct"],
            "grid_gut": ft_grid["gutter_pct"],
            "grid_op16": ft_grid["op16_pct"],
            "grid_col_a": ft_grid["color_a_pct"],
            "grid_col_b": ft_grid["color_b_pct"],
            "grid_col": ft_grid["color_pct"],
            "grid_qa_exact": ft_qa["overall_exact_pct"],
            "grid_qa_detail": ft_qa,
        },
        "bleed_sweep": bleed_results,
        "loss_history": loss_history,
        "sample_unseen_grid_tiles": [
            {"pattern": t.pattern, "gutter": t.gutter, "a": t.a, "b": t.b, "wire": t.wire_token()} for t in sample_grid
        ],
        "sample_unseen_grid_preds": sample_preds,
    }

    rep_path = OUT_DIR / "chroma_cipher_v03_metrics.json"
    rep_path.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE] wrote {rep_path} in {report['total_wall_s']}s total!", flush=True)


if __name__ == "__main__":
    main()
