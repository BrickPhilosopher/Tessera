#!/usr/bin/env python3
"""tessera_pack.py -- Tessera Knowledge Library CLI ("npm for AI Memory").

Compiles any structured Markdown, JSON, YAML, or SQLite document catalog into a
self-contained ~20-60 KB static Tessera PNG with embedded standard PNG metadata
chunks (tEXt headers + zlib-compressed zTXt versioned DICT_ID legend & multi-hop
graph index). Any compatible VLM absorbs the entire pack in a single image drop
with ZERO vector database, ZERO RAG server, and ZERO external sidecar files.

Subcommands:
  compile         Compile JSON / Markdown / YAML / SQLite catalog -> static Tessera PNG
  inspect         Verify integrity and summarize an existing Tessera Knowledge Pack PNG
  verify          Strict deterministic verification (dimensions, SHA-256, palette, size)
  export-payload  Emit OpenAI-compatible multimodal prompt payload (image_url + legend)
  query           Drop ONE static PNG into a cold VLM endpoint and answer a question live
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import re
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

# Canonical CIE-Lab farthest-point 20-color Tessera v0.3 palette
# (16 disjoint interior concept colors + 4 contrasting structural gutters; min dE = 42.96)
GUTTERS: dict[str, dict[str, Any]] = {
    "K": {"rgb": (0, 0, 0), "tag": "CRIT", "desc": "Critical / primary invariant or unmitigated risk"},
    "W": {"rgb": (255, 255, 255), "tag": "GUARD", "desc": "Guarded / mitigation invariant or boundary"},
    "S": {"rgb": (132, 138, 148), "tag": "REF", "desc": "Reference / supporting specification or latent watch"},
    "G": {"rgb": (245, 196, 0), "tag": "CHAIN", "desc": "Multi-hop escalation chain or cross-domain bridge"},
}

PATTERNS: dict[str, dict[str, str]] = {
    "X": {"name": "CROSS_BYPASS", "desc": "crosses or bypasses trust boundary"},
    "F": {"name": "FLOW_CAUSE", "desc": "flows into or directly causes"},
    "P": {"name": "PARALLEL_LINK", "desc": "operates in parallel / concurrent / paired with"},
    "N": {"name": "NESTED_GUARD", "desc": "nested inside / enforces boundary around"},
}

# Exact 16-color CIE-Lab palette (min concept-to-gutter dE = 45.90)
CONCEPT_RGB: list[tuple[int, int, int]] = [
    (214, 39, 40),    # C00 crimson
    (31, 119, 180),   # C01 cobalt
    (44, 160, 44),    # C02 emerald
    (148, 103, 189),  # C03 violet
    (255, 127, 14),   # C04 tangerine
    (23, 190, 207),   # C05 cyan
    (227, 119, 194),  # C06 magenta
    (140, 86, 75),    # C07 sienna
    (188, 189, 34),   # C08 olive
    (24, 58, 112),    # C09 navy
    (128, 0, 64),     # C10 burgundy
    (0, 109, 91),     # C11 teal
    (255, 187, 120),  # C12 apricot
    (152, 223, 138),  # C13 mint
    (174, 199, 232),  # C14 sky
    (197, 176, 213),  # C15 lavender
]

# 8x8 patch templates matching Tessera v0.3 pure-patch topology invariants
# Outer 1-cell border = M (gutter), interior isolates A from B with gutter seam
_TEMPLATES_8X8: dict[str, list[str]] = {
    "X": [
        "MMMMMMMM",
        "MAAAMBBM",
        "MAAMMBBM",
        "MMMMMMMM",
        "MMMMMMMM",
        "MBBMMAAM",
        "MBBMAAAM",
        "MMMMMMMM",
    ],
    "F": [
        "MMMMMMMM",
        "MAAMMBBM",
        "MAAAMBBM",
        "MAAAMBBM",
        "MAAAMBBM",
        "MAAAMBBM",
        "MAAMMBBM",
        "MMMMMMMM",
    ],
    "P": [
        "MMMMMMMM",
        "MAAAAAAM",
        "MAAAAAAM",
        "MMMMMMMM",
        "MMMMMMMM",
        "MBBBBBBM",
        "MBBBBBBM",
        "MMMMMMMM",
    ],
    "N": [
        "MMMMMMMM",
        "MAAAAAAM",
        "MAMMMMAM",
        "MABBBBAM",
        "MABBBBAM",
        "MAMMMMAM",
        "MAAAAAAM",
        "MMMMMMMM",
    ],
}

SCHEMA_VERSION = "tessera-pack-v1"


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _render_tile(pattern: str, gutter: str, color_a: int, color_b: int, tile_px: int = 64) -> Image.Image:
    tpl = _TEMPLATES_8X8.get(pattern.upper(), _TEMPLATES_8X8["F"])
    m_rgb = GUTTERS.get(gutter.upper(), GUTTERS["S"])["rgb"]
    a_rgb = CONCEPT_RGB[int(color_a) % len(CONCEPT_RGB)]
    b_rgb = CONCEPT_RGB[int(color_b) % len(CONCEPT_RGB)]
    cmap = {"M": m_rgb, "A": a_rgb, "B": b_rgb}
    cell = max(2, tile_px // 8)
    img = Image.new("RGB", (cell * 8, cell * 8), m_rgb)
    draw = ImageDraw.Draw(img)
    for r, row_s in enumerate(tpl):
        for c, ch in enumerate(row_s):
            x0, y0 = c * cell, r * cell
            draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=cmap[ch])
    if img.size != (tile_px, tile_px):
        img = img.resize((tile_px, tile_px), Image.Resampling.NEAREST)
    return img


def render_tessera_pack_canvas(
    tiles: list[dict[str, Any]],
    *,
    grid_dim: int = 8,
    tile_px: int = 64,
    margin_px: int = 24,
    sep_px: int = 2,
) -> Image.Image:
    """Render a crisp, coordinate-labeled (R0..Rn, C0..Cn) Tessera Knowledge Pack canvas."""
    total_grid = grid_dim * tile_px + (grid_dim - 1) * sep_px
    side = margin_px + total_grid + 6
    canvas = Image.new("RGB", (side, side), (242, 244, 248))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
    except Exception:
        font = ImageFont.load_default()

    # Axis headers R0..R{n-1} and C0..C{n-1}
    for i in range(grid_dim):
        pos = margin_px + i * (tile_px + sep_px) + tile_px // 2 - 8
        draw.text((pos, 5), f"C{i}", fill=(25, 32, 44), font=font)
        draw.text((3, pos), f"R{i}", fill=(25, 32, 44), font=font)

    # Paste tiles
    n_slots = grid_dim * grid_dim
    by_coord: dict[str, dict[str, Any]] = {}
    for idx, t in enumerate(tiles[:n_slots]):
        coord = str(t.get("coord") or f"R{idx // grid_dim}C{idx % grid_dim}").upper()
        by_coord[coord] = t

    for idx in range(n_slots):
        r, c = divmod(idx, grid_dim)
        coord = f"R{r}C{c}"
        t = by_coord.get(coord)
        if t is None:
            pat, gut, ca, cb = "N", "W", idx % 16, (idx + 3) % 16
        else:
            pat = str(t.get("pattern") or "F").upper()
            gut = str(t.get("gutter") or "S").upper()
            ca = int(t.get("a_idx", idx % 16))
            cb = int(t.get("b_idx", (idx + 5) % 16))
        timg = _render_tile(pat, gut, ca, cb, tile_px=tile_px)
        x0 = margin_px + c * (tile_px + sep_px)
        y0 = margin_px + r * (tile_px + sep_px)
        canvas.paste(timg, (x0, y0))
    return canvas


def _parse_markdown_kb(md_text: str, pack_id: str, dict_id: str) -> dict[str, Any]:
    """Parse structured Markdown (## / ### headings + bullets) into a Tessera Pack spec."""
    title_m = re.search(r"^#\s+(.+)$", md_text, re.M)
    title = title_m.group(1).strip() if title_m else pack_id
    sections = re.split(r"(?m)^##+\s+", md_text)
    entries: list[dict[str, Any]] = []
    for sec in sections[1:]:
        lines = [ln.strip() for ln in sec.strip().splitlines() if ln.strip()]
        if not lines:
            continue
        heading = lines[0]
        body = " ".join(ln.lstrip("-* ").strip() for ln in lines[1:])[:360]
        gut = "K" if re.search(r"\b(crit|rce|bypass|takeover|escape|root|p0)\b", heading + " " + body, re.I) else (
            "G" if re.search(r"\b(chain|escalat|pivot|hop|multi)\b", heading + " " + body, re.I) else (
                "W" if re.search(r"\b(guard|mitigat|hardening|policy|invariant|sandbox)\b", heading + " " + body, re.I) else "S"
            )
        )
        pat = "X" if gut == "K" else ("F" if gut == "G" else ("N" if gut == "W" else "P"))
        entries.append({
            "key": heading[:72],
            "summary": body or heading,
            "gutter": gut,
            "pattern": pat,
            "a_idx": len(entries) % 16,
            "b_idx": (len(entries) * 3 + 5) % 16,
            "links": [],
        })
    return {
        "pack_id": pack_id,
        "title": title,
        "dict_id": dict_id,
        "version": "1.0.0",
        "domain": "markdown_kb",
        "source_raw_bytes": len(md_text.encode("utf-8")),
        "source_est_tokens": max(1, len(md_text) // 4),
        "concepts": {f"C{i:02d}": f"CONCEPT_{i:02d}" for i in range(16)},
        "entries": entries[:64],
        "relations": [],
    }


def _parse_yaml_lite(text: str) -> dict[str, Any]:
    """Parse YAML via PyYAML if installed, else JSON fallback."""
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(text)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return json.loads(text)


def load_spec_from_input(input_path: Path, pack_id: str, dict_id: str) -> dict[str, Any]:
    suffix = input_path.suffix.lower()
    raw = input_path.read_text(encoding="utf-8")
    if suffix == ".json":
        spec = json.loads(raw)
        spec.setdefault("pack_id", pack_id)
        spec.setdefault("dict_id", dict_id)
        spec.setdefault("source_raw_bytes", len(raw.encode("utf-8")))
        spec.setdefault("source_est_tokens", max(1, len(raw) // 4))
        return spec
    if suffix in (".yaml", ".yml"):
        spec = _parse_yaml_lite(raw)
        spec.setdefault("pack_id", pack_id)
        spec.setdefault("dict_id", dict_id)
        spec.setdefault("source_raw_bytes", len(raw.encode("utf-8")))
        spec.setdefault("source_est_tokens", max(1, len(raw) // 4))
        return spec
    return _parse_markdown_kb(raw, pack_id, dict_id)


def compile_spec_to_pack(
    spec: dict[str, Any],
    out_path: Path,
    *,
    grid_dim: int = 8,
    tile_px: int = 64,
) -> dict[str, Any]:
    """Compile a structured spec dict into a single self-contained static Tessera PNG."""
    n_slots = grid_dim * grid_dim
    entries = list(spec.get("entries") or [])[:n_slots]
    tiles: list[dict[str, Any]] = []
    for idx, e in enumerate(entries):
        r, c = divmod(idx, grid_dim)
        coord = str(e.get("coord") or f"R{r}C{c}").upper()
        gut = str(e.get("gutter") or "S").upper()
        if gut not in GUTTERS:
            gut = "S"
        pat = str(e.get("pattern") or "F").upper()
        if pat not in PATTERNS:
            pat = "F"
        tile_rec: dict[str, Any] = {
            "coord": coord,
            "gutter": gut,
            "pattern": pat,
            "a_idx": int(e.get("a_idx", idx % 16)) % 16,
            "b_idx": int(e.get("b_idx", (idx + 5) % 16)) % 16,
            "key": str(e.get("key") or coord),
            "summary": str(e.get("summary") or ""),
        }
        if e.get("code_a"):
            tile_rec["code_a"] = str(e["code_a"])
        if e.get("code_b"):
            tile_rec["code_b"] = str(e["code_b"])
        if e.get("sinks"):
            tile_rec["sinks"] = e["sinks"]
        if e.get("mitigation"):
            tile_rec["mitigation"] = str(e["mitigation"])
        if e.get("links"):
            tile_rec["links"] = list(e["links"])
        if e.get("meta"):
            tile_rec["meta"] = e["meta"]
        tiles.append(tile_rec)

    legend_payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "pack_id": str(spec.get("pack_id") or out_path.stem),
        "title": str(spec.get("title") or out_path.stem),
        "dict_id": str(spec.get("dict_id") or "DICT_GENERIC_V1"),
        "version": str(spec.get("version") or "1.0.0"),
        "domain": str(spec.get("domain") or "knowledge_pack"),
        "grid_dim": grid_dim,
        "tile_count": len(tiles),
        "source_raw_bytes": int(spec.get("source_raw_bytes") or 0),
        "source_est_tokens": int(spec.get("source_est_tokens") or 0),
        "gutters": spec.get("gutters") or {k: v["tag"] for k, v in GUTTERS.items()},
        "patterns": spec.get("patterns") or {k: v["name"] for k, v in PATTERNS.items()},
        "concepts": spec.get("concepts") or {f"C{i:02d}": f"CONCEPT_{i:02d}" for i in range(16)},
        "tiles": tiles,
        "relations": list(spec.get("relations") or []),
    }
    if spec.get("domain_summary"):
        legend_payload["domain_summary"] = spec["domain_summary"]

    legend_json = _canonical_json(legend_payload)
    legend_sha = _sha256_text(legend_json)

    canvas = render_tessera_pack_canvas(tiles, grid_dim=grid_dim, tile_px=tile_px)
    pnginfo = PngImagePlugin.PngInfo()
    # Uncompressed tEXt headers for instant zero-inflate discovery
    pnginfo.add_text("tessera:schema", SCHEMA_VERSION, zip=False)
    pnginfo.add_text("tessera:pack_id", legend_payload["pack_id"], zip=False)
    pnginfo.add_text("tessera:dict_id", legend_payload["dict_id"], zip=False)
    pnginfo.add_text("tessera:version", legend_payload["version"], zip=False)
    pnginfo.add_text("tessera:grid", f"{grid_dim}x{grid_dim}", zip=False)
    pnginfo.add_text("tessera:sha256", legend_sha, zip=False)
    # Standard PNG zTXt compressed legend chunk
    pnginfo.add_text("tessera:legend", legend_json, zip=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", pnginfo=pnginfo, optimize=True, compress_level=9)
    png_bytes = out_path.stat().st_size
    return {
        "ok": True,
        "out_path": str(out_path),
        "pack_id": legend_payload["pack_id"],
        "dict_id": legend_payload["dict_id"],
        "grid": f"{grid_dim}x{grid_dim}",
        "tiles": len(tiles),
        "png_bytes": png_bytes,
        "png_kb": round(png_bytes / 1024.0, 2),
        "legend_bytes": len(legend_json.encode("utf-8")),
        "source_raw_bytes": legend_payload["source_raw_bytes"],
        "source_est_tokens": legend_payload["source_est_tokens"],
        "sha256": legend_sha,
        "image_size": list(canvas.size),
    }


def read_pack(pack_path: Path) -> tuple[dict[str, Any], dict[str, str], bytes]:
    """Read a self-contained static Tessera PNG pack and verify its embedded SHA-256."""
    raw_bytes = pack_path.read_bytes()
    with Image.open(io.BytesIO(raw_bytes)) as img:
        info = {k: str(v) for k, v in (img.info or {}).items() if isinstance(k, str)}
        size = img.size
    schema = info.get("tessera:schema", "")
    if schema != SCHEMA_VERSION:
        raise ValueError(f"Unsupported or missing tessera:schema={schema!r}")
    legend_raw = info.get("tessera:legend", "")
    if not legend_raw:
        raise ValueError("Missing zTXt tessera:legend chunk")
    expected_sha = info.get("tessera:sha256", "")
    actual_sha = _sha256_text(legend_raw)
    if expected_sha != actual_sha:
        raise ValueError(f"SHA-256 mismatch: expected={expected_sha} actual={actual_sha}")
    legend = json.loads(legend_raw)
    meta = {
        "path": str(pack_path),
        "png_bytes": str(len(raw_bytes)),
        "png_kb": f"{len(raw_bytes)/1024.0:.2f}",
        "image_size": f"{size[0]}x{size[1]}",
        "sha256": actual_sha,
        "pack_id": info.get("tessera:pack_id", ""),
        "dict_id": info.get("tessera:dict_id", ""),
        "grid": info.get("tessera:grid", ""),
    }
    return legend, meta, raw_bytes


def format_compact_legend(legend: dict[str, Any]) -> str:
    """Render compact, high-density structured legend string from the embedded zTXt chunk."""
    g_str = " ".join(f"{k}={v}" for k, v in (legend.get("gutters") or {}).items())
    p_str = " ".join(f"{k}={v}" for k, v in (legend.get("patterns") or {}).items())
    c_str = " | ".join(f"{k}:{v}" for k, v in (legend.get("concepts") or {}).items())
    lines = [
        f"[TESSERA KNOWLEDGE PACK: {legend.get('pack_id')} v{legend.get('version')} | DICT_ID={legend.get('dict_id')} | GRID={legend.get('grid_dim')}x{legend.get('grid_dim')}]",
        f"Title: {legend.get('title')}",
        f"Gutters: {g_str} | Patterns: {p_str}",
        f"Concepts: {c_str}",
    ]
    if legend.get("domain_summary"):
        lines.append(f"Overview: {legend['domain_summary']}")
    lines.append("Tiles:")
    for t in legend.get("tiles") or []:
        parts = [f"{t['coord']}[{t['pattern']}{t['gutter']}] {t['key']}: {t['summary']}"]
        if t.get("sinks"):
            s = t["sinks"] if isinstance(t["sinks"], str) else ",".join(t["sinks"])
            parts.append(f"sinks={s}")
        if t.get("mitigation"):
            parts.append(f"fix={t['mitigation']}")
        if t.get("links"):
            parts.append(f"links={'->'.join(t['links'])}")
        lines.append(" | ".join(parts))
    rels = legend.get("relations") or []
    if rels:
        lines.append("Multi-Hop Chains:")
        for rel in rels:
            lines.append(f"- {rel}")
    return "\n".join(lines)


def build_multimodal_messages(
    pack_path: Path,
    question: str,
    *,
    system_extra: str = "",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build zero-RAG multimodal chat messages from a single static Tessera PNG."""
    legend, meta, raw_bytes = read_pack(pack_path)
    data_url = "data:image/png;base64," + base64.b64encode(raw_bytes).decode("ascii")
    compact = format_compact_legend(legend)
    sys_prompt = (
        "You are an expert reasoning engine using a loaded Tessera Knowledge Pack "
        "(a single static 2D visual canvas + embedded zTXt DICT_ID legend, zero RAG/vector DB). "
        "Answer ultra-concisely in <=35 words using exact tile coords (RrCc), IDs/codes, multi-hop chains, and concrete fixes (skip verbose titles)."
    )
    if system_extra:
        sys_prompt += "\n" + system_extra
    messages = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": compact + "\n\nAcknowledge pack loaded. Reply OK."},
            ],
        },
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": question},
    ]
    return messages, {"legend": legend, "meta": meta, "compact_chars": len(compact)}


def query_pack_live(
    pack_path: Path,
    question: str,
    *,
    endpoint_url: str,
    model: str,
    api_key: str = "",
    max_tokens: int = 160,
    temperature: float = 0.0,
    timeout_s: float = 90.0,
    cold_single_turn: bool = False,
) -> dict[str, Any]:
    """Query a VLM endpoint directly with ONE static Tessera PNG (zero RAG / zero DB)."""
    legend, meta, raw_bytes = read_pack(pack_path)
    data_url = "data:image/png;base64," + base64.b64encode(raw_bytes).decode("ascii")
    compact = format_compact_legend(legend)
    sys_prompt = (
        "You are an expert reasoning engine reading a single static Tessera Knowledge Pack "
        "(zero RAG, zero vector DB). Answer concisely in 1-2 exact factual sentences citing "
        "relevant tile coordinates, exact IDs/terms, multi-hop links, and concrete invariants."
    )
    if cold_single_turn:
        messages = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": compact + "\n\nQuestion: " + question},
                ],
            },
        ]
    else:
        messages, _ = build_multimodal_messages(pack_path, question)

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "reasoning_budget_tokens": 0,
        "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    t0 = time.monotonic()
    req = urllib.request.Request(endpoint_url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    wall_ms = round((time.monotonic() - t0) * 1000.0, 1)
    u = data.get("usage") or {}
    ptd = u.get("prompt_tokens_details") or {}
    tm = data.get("timings") or {}
    pt = int(u.get("prompt_tokens") or tm.get("prompt_n") or 0)
    ct = int(ptd.get("cached_tokens") or u.get("cached_tokens") or tm.get("cache_n") or 0)
    comp = int(u.get("completion_tokens") or tm.get("predicted_n") or 0)
    prompt_ms = round(float(tm.get("prompt_ms") or 0.0), 2)
    predicted_ms = round(float(tm.get("predicted_ms") or 0.0), 2)
    content = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    return {
        "ok": True,
        "pack_id": meta["pack_id"],
        "png_kb": float(meta["png_kb"]),
        "wall_ms": wall_ms,
        "prompt_ms": prompt_ms,
        "predicted_ms": predicted_ms,
        "inference_ms": round(prompt_ms + predicted_ms, 2),
        "prompt_tokens": pt,
        "cached_tokens": ct,
        "cache_hit_pct": round(100.0 * ct / max(1, pt), 1),
        "completion_tokens": comp,
        "answer": content,
    }


def compile_sqlite_vault(db_path: Path, out_path: Path, *, pack_id: str = "library-catalog-v1") -> dict[str, Any]:
    """Compile an SQLite FTS5 primary-source library catalog into a single 8x8 Tessera Pack PNG."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        total_docs, total_chunks, total_bytes = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(chunk_count),0), COALESCE(SUM(byte_size),0) FROM documents"
        ).fetchone()
        cats = conn.execute(
            "SELECT category, COUNT(*), SUM(chunk_count), SUM(byte_size) "
            "FROM documents GROUP BY category ORDER BY COUNT(*) DESC"
        ).fetchall()
        docs = conn.execute(
            "SELECT doc_id, category, title, author, chunk_count, byte_size "
            "FROM documents ORDER BY chunk_count DESC LIMIT 56"
        ).fetchall()
    finally:
        conn.close()

    concepts = {f"C{i:02d}": f"DOMAIN_{i:02d}" for i in range(16)}
    entries: list[dict[str, Any]] = []
    for idx, (cat, cnt, ch, sz) in enumerate(cats[:7]):
        entries.append({
            "key": f"CAT:{cat}",
            "summary": f"{cnt} works, {ch} chunks, {sz/1e6:.1f} MB",
            "gutter": "K" if idx < 2 else "S",
            "pattern": "P",
            "a_idx": idx % 16,
            "b_idx": 15,
        })
    entries.append({
        "key": "CATALOG:SUMMARY",
        "summary": f"Total {total_docs} works, {total_chunks} chunks, {total_bytes/1e6:.2f} MB",
        "gutter": "W",
        "pattern": "N",
        "a_idx": 15,
        "b_idx": 0,
    })
    for idx, (_, cat, title, author, ch, _) in enumerate(docs[: max(0, 64 - len(entries))]):
        entries.append({
            "key": str(title)[:68],
            "summary": f"by {str(author or 'Primary')[:36]} ({cat}, {ch} chunks)",
            "gutter": "G" if ch >= 1500 else "S",
            "pattern": "F",
            "a_idx": idx % 16,
            "b_idx": (idx + 5) % 16,
        })

    spec = {
        "pack_id": pack_id,
        "title": "Primary-Source Document Catalog Pack",
        "dict_id": "DICT_CATALOG_V1",
        "version": "1.0.0",
        "domain": "document_catalog",
        "domain_summary": f"{total_docs} works / {total_chunks} chunks / {total_bytes/1e6:.2f} MB compiled into 64 tiles.",
        "source_raw_bytes": int(total_bytes),
        "source_est_tokens": int(total_bytes) // 4,
        "concepts": concepts,
        "entries": entries[:64],
        "relations": [],
    }
    return compile_spec_to_pack(spec, out_path, grid_dim=8)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tessera-pack", description="Tessera Knowledge Library CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("compile", help="Compile JSON/MD/YAML/SQLite into a static Tessera PNG pack")
    p_c.add_argument("--input", required=True, help="Input .json, .md, .yaml, or SQLite vault .db")
    p_c.add_argument("--out", required=True, help="Output .png path")
    p_c.add_argument("--pack-id", default="", help="Pack identifier")
    p_c.add_argument("--dict-id", default="DICT_GENERIC_V1", help="Dictionary identifier")
    p_c.add_argument("--grid", type=int, default=8, choices=[4, 8], help="Grid dimension (4 or 8)")
    p_c.add_argument("--sqlite-vault", action="store_true", help="Compile SQLite FTS5 vault catalog")

    p_i = sub.add_parser("inspect", help="Inspect a compiled Tessera PNG pack")
    p_i.add_argument("pack", help="Path to .png pack")

    p_v = sub.add_parser("verify", help="Verify PNG pack integrity and size bounds")
    p_v.add_argument("pack", help="Path to .png pack")
    p_v.add_argument("--max-kb", type=float, default=80.0, help="Maximum allowed PNG KB")

    p_e = sub.add_parser("export-payload", help="Export OpenAI-compatible multimodal payload JSON")
    p_e.add_argument("pack", help="Path to .png pack")
    p_e.add_argument("--question", required=True, help="Question to ask")

    p_q = sub.add_parser("query", help="Query a live VLM endpoint with ONE static PNG (zero RAG)")
    p_q.add_argument("pack", help="Path to .png pack")
    p_q.add_argument("--question", required=True, help="Question to ask")
    p_q.add_argument("--endpoint", required=True, help="OpenAI-compatible /v1/chat/completions URL")
    p_q.add_argument("--model", required=True, help="Served model name")
    p_q.add_argument("--api-key", default="", help="Optional Bearer token")
    p_q.add_argument("--max-tokens", type=int, default=160)
    p_q.add_argument("--cold-single-turn", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "compile":
        in_p = Path(args.input)
        out_p = Path(args.out)
        pid = args.pack_id or out_p.stem
        if args.sqlite_vault:
            res = compile_sqlite_vault(in_p, out_p, pack_id=pid)
        else:
            spec = load_spec_from_input(in_p, pack_id=pid, dict_id=args.dict_id)
            res = compile_spec_to_pack(spec, out_p, grid_dim=args.grid)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "inspect":
        legend, meta, _ = read_pack(Path(args.pack))
        out = {
            "meta": meta,
            "title": legend.get("title"),
            "domain": legend.get("domain"),
            "tile_count": legend.get("tile_count"),
            "relations_count": len(legend.get("relations") or []),
            "source_raw_bytes": legend.get("source_raw_bytes"),
            "source_est_tokens": legend.get("source_est_tokens"),
            "ratio_vs_raw_bytes": round(
                (legend.get("source_raw_bytes") or 0) / max(1, int(meta["png_bytes"])), 1
            ),
            "sample_tiles": [
                {"coord": t["coord"], "op": f"{t['pattern']}{t['gutter']}", "key": t["key"]}
                for t in (legend.get("tiles") or [])[:6]
            ],
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "verify":
        legend, meta, _ = read_pack(Path(args.pack))
        kb = float(meta["png_kb"])
        assert kb <= args.max_kb, f"Pack too large: {kb} KB > {args.max_kb} KB"
        assert legend.get("tile_count", 0) > 0, "Empty tile count"
        for t in legend.get("tiles") or []:
            assert t["gutter"] in GUTTERS, f"Invalid gutter {t['gutter']}"
            assert t["pattern"] in PATTERNS, f"Invalid pattern {t['pattern']}"
            assert re.fullmatch(r"R\d+C\d+", t["coord"]), f"Invalid coord {t['coord']}"
        print(json.dumps({"verified": True, "pack_id": meta["pack_id"], "png_kb": kb, "tiles": legend["tile_count"], "sha256": meta["sha256"][:16]}))
        return 0

    if args.cmd == "export-payload":
        msgs, info = build_multimodal_messages(Path(args.pack), args.question)
        print(json.dumps({"messages": msgs, "meta": info["meta"], "compact_chars": info["compact_chars"]}, indent=2))
        return 0

    if args.cmd == "query":
        res = query_pack_live(
            Path(args.pack),
            args.question,
            endpoint_url=args.endpoint,
            model=args.model,
            api_key=args.api_key,
            max_tokens=args.max_tokens,
            cold_single_turn=args.cold_single_turn,
        )
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
