#!/usr/bin/env python3
"""Air-Gapped Screen-to-Camera Optical Diode Resilience Benchmark for Tessera Canvases.

Simulates real physical optical channel distortions between a monitor displaying a
4x4 Tessera canvas (with 4 high-contrast corner fiducial markers + black/white gamut
reference patches) and an air-gapped camera receiver:
  - Perspective skew up to +/-8 degrees (true projective 3D homography warp)
  - Brightness / contrast shift (+/-25%) + localized Gaussian specular screen glare
  - Camera sensor Gaussian noise + optical defocus blur + subtle RGB subpixel moire
  - Aggressive lossy compression (JPEG Q50, Q40, Q25)
  - Combined realistic SCIF air-gap profile (+/-6 deg skew + glare + sensor noise + JPEG Q50)

Evaluates both Raw Unrectified decoding vs Fiducial-Guided Projective Homography
Rectification + Adaptive White-Balance Gamut Calibration across 20 unseen 4x4 canvases
(320 strictly unseen tiles, 0% train/test pair overlap) per stress condition.

Run from repository root:
  PYTHONPATH=src python3 examples/bench_optical_diode.py
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from chroma_cipher.codec import (  # noqa: E402
    GUTTER_KEYS,
    GUTTERS,
    PALETTE_16,
    PATTERN_KEYS,
    TILE_TEMPLATES_8X8,
    ChromaTileV3,
    build_strict_compositional_split,
    render_macro_canvas_v3,
    rgb_to_lab,
)

# Optical diode frame geometry around the 512x512 4x4 Tessera canvas
BEZEL_PX = 40
CANVAS_PX = 512
FRAME_PX = CANVAS_PX + 2 * BEZEL_PX  # 592x592
FIDUCIAL_HALF = 10
# Exact known centers of the 4 bright white corner fiducials on the dark bezel
FID_SRC_CENTERS = np.array([
    [BEZEL_PX * 0.5, BEZEL_PX * 0.5],                          # top-left
    [FRAME_PX - BEZEL_PX * 0.5, BEZEL_PX * 0.5],               # top-right
    [FRAME_PX - BEZEL_PX * 0.5, FRAME_PX - BEZEL_PX * 0.5],    # bottom-right
    [BEZEL_PX * 0.5, FRAME_PX - BEZEL_PX * 0.5],               # bottom-left
], dtype=np.float64)


def wrap_with_optical_frame(canvas_512: Image.Image) -> Image.Image:
    """Place a 512x512 Tessera canvas inside a dark matte bezel with 4 white corner fiducials
    and white/black calibration strips along top/bottom bezel midpoints."""
    frame = Image.new("RGB", (FRAME_PX, FRAME_PX), (14, 14, 18))
    frame.paste(canvas_512, (BEZEL_PX, BEZEL_PX))
    arr = np.asarray(frame, dtype=np.uint8).copy()

    # Crisp 20x20 pure-white corner registration fiducials on pure-black 32x32 pads
    for cx, cy in FID_SRC_CENTERS:
        icx, icy = int(round(cx)), int(round(cy))
        arr[icy - 16 : icy + 16, icx - 16 : icx + 16] = (0, 0, 0)
        arr[icy - FIDUCIAL_HALF : icy + FIDUCIAL_HALF, icx - FIDUCIAL_HALF : icx + FIDUCIAL_HALF] = (255, 255, 255)

    # Top-center pure-white and bottom-center pure-black gamut calibration patches (for adaptive exposure/glare recovery)
    mid = FRAME_PX // 2
    arr[10:28, mid - 24 : mid + 24] = (255, 255, 255)
    arr[FRAME_PX - 28 : FRAME_PX - 10, mid - 24 : mid + 24] = (0, 0, 0)
    return Image.fromarray(arr, mode="RGB")


def _solve_perspective_coeffs(src_pts: np.ndarray, dst_pts: np.ndarray) -> tuple[float, ...]:
    """Solve 8-parameter PIL Image.Transform.PERSPECTIVE coefficients mapping dst -> src."""
    A = []
    b = []
    for (xs, ys), (xd, yd) in zip(src_pts, dst_pts):
        A.append([xd, yd, 1.0, 0.0, 0.0, 0.0, -xs * xd, -xs * yd])
        b.append(xs)
        A.append([0.0, 0.0, 0.0, xd, yd, 1.0, -ys * xd, -ys * yd])
        b.append(ys)
    coeffs = np.linalg.solve(np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64))
    return tuple(float(v) for v in coeffs)


def simulate_optical_channel(
    framed_img: Image.Image,
    *,
    skew_deg: float = 0.0,
    brightness_delta: float = 0.0,
    contrast_delta: float = 0.0,
    glare_strength: float = 0.0,
    sensor_noise_sigma: float = 0.0,
    blur_radius: float = 0.0,
    moire_amp: float = 0.0,
    jpeg_quality: int | None = None,
    seed: int = 0,
) -> Image.Image:
    """Apply physical screen-to-camera optical distortions."""
    rng = np.random.default_rng(seed)
    img = framed_img.copy()

    # 1. True 3D perspective skew via projective corner shift
    if abs(skew_deg) > 1e-6:
        # Projective foreshortening for camera off-axis yaw/pitch angle theta
        rad = math.radians(abs(skew_deg))
        sign = 1.0 if (seed % 2 == 0) else -1.0
        # Physical perspective pinch proportional to sin(theta)
        shift = FRAME_PX * 0.14 * math.sin(rad) / math.sin(math.radians(8.0))
        inset = FRAME_PX * 0.05 * math.sin(rad) / math.sin(math.radians(8.0))
        src_corners = np.array([
            [0.0, 0.0],
            [FRAME_PX - 1.0, 0.0],
            [FRAME_PX - 1.0, FRAME_PX - 1.0],
            [0.0, FRAME_PX - 1.0],
        ], dtype=np.float64)
        if sign > 0:
            dst_corners = np.array([
                [inset + shift * 0.65, inset + shift * 0.25],
                [FRAME_PX - 1.0 - inset - shift * 0.20, inset + shift * 0.55],
                [FRAME_PX - 1.0 - inset - shift * 0.60, FRAME_PX - 1.0 - inset - shift * 0.25],
                [inset + shift * 0.20, FRAME_PX - 1.0 - inset - shift * 0.50],
            ], dtype=np.float64)
        else:
            dst_corners = np.array([
                [inset + shift * 0.25, inset + shift * 0.60],
                [FRAME_PX - 1.0 - inset - shift * 0.65, inset + shift * 0.20],
                [FRAME_PX - 1.0 - inset - shift * 0.20, FRAME_PX - 1.0 - inset - shift * 0.55],
                [inset + shift * 0.55, FRAME_PX - 1.0 - inset - shift * 0.25],
            ], dtype=np.float64)
        coeffs = _solve_perspective_coeffs(src_corners, dst_corners)
        img = img.transform((FRAME_PX, FRAME_PX), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BILINEAR)

    # 2. Optical defocus blur
    if blur_radius > 0.0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    # 3. Exposure brightness & contrast drift
    if abs(brightness_delta) > 1e-6:
        img = ImageEnhance.Brightness(img).enhance(max(0.25, 1.0 + brightness_delta))
    if abs(contrast_delta) > 1e-6:
        img = ImageEnhance.Contrast(img).enhance(max(0.25, 1.0 + contrast_delta))

    # 4. Localized specular screen glare + RGB subpixel moire + Gaussian camera sensor noise
    arr = np.asarray(img, dtype=np.float32)
    if glare_strength > 0.0:
        yy, xx = np.mgrid[0:FRAME_PX, 0:FRAME_PX].astype(np.float32)
        gx = float(rng.uniform(FRAME_PX * 0.25, FRAME_PX * 0.75))
        gy = float(rng.uniform(FRAME_PX * 0.25, FRAME_PX * 0.75))
        sigma_g = FRAME_PX * 0.24
        glare = glare_strength * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * sigma_g * sigma_g))
        arr += glare[:, :, None]

    if moire_amp > 0.0:
        yy, xx = np.mgrid[0:FRAME_PX, 0:FRAME_PX].astype(np.float32)
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        wave = moire_amp * np.sin(0.35 * xx + 0.19 * yy + phase)
        arr[:, :, 0] += wave
        arr[:, :, 1] += 0.6 * wave
        arr[:, :, 2] -= 0.7 * wave

    if sensor_noise_sigma > 0.0:
        arr += rng.normal(0.0, sensor_noise_sigma, size=arr.shape).astype(np.float32)

    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    # 5. Lossy JPEG camera/link compression
    if jpeg_quality is not None:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_quality)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")

    return img


def detect_fiducials_and_rectify(captured: Image.Image) -> tuple[Image.Image, bool]:
    """Pure computer-vision 4-corner fiducial detection -> projective homography rectification
    + adaptive black/white gamut normalization."""
    arr = np.asarray(captured.convert("RGB"), dtype=np.float32)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # Search outer 130x130 corner quadrants; the registration fiducial is ALWAYS the bright
    # target closest to the outer corner (strictly outside the interior data canvas at 0..8 deg).
    q = 130
    quads = [
        (0, 0, q, q, 0.0, 0.0),                                         # TL
        (FRAME_PX - q, 0, FRAME_PX, q, float(q - 1), 0.0),              # TR
        (FRAME_PX - q, FRAME_PX - q, FRAME_PX, FRAME_PX, float(q - 1), float(q - 1)),  # BR
        (0, FRAME_PX - q, q, FRAME_PX, 0.0, float(q - 1)),              # BL
    ]
    detected = []
    for x0, y0, x1, y1, corner_lx, corner_ly in quads:
        patch = lum[y0:y1, x0:x1]
        hi = float(np.percentile(patch, 99.0))
        lo = float(np.percentile(patch, 20.0))
        if hi - lo < 35.0:
            return captured.crop((BEZEL_PX, BEZEL_PX, BEZEL_PX + CANVAS_PX, BEZEL_PX + CANVAS_PX)), False
        thresh = lo + 0.65 * (hi - lo)
        ys, xs = np.where(patch >= thresh)
        if len(xs) < 25:
            return captured.crop((BEZEL_PX, BEZEL_PX, BEZEL_PX + CANVAS_PX, BEZEL_PX + CANVAS_PX)), False
        # Pick the bright pixel closest to the outer corner, then take its local fiducial cluster centroid
        d_corner = (xs - corner_lx) ** 2 + (ys - corner_ly) ** 2
        best_i = int(np.argmin(d_corner))
        seed_x, seed_y = float(xs[best_i]), float(ys[best_i])
        # Two-step mean-shift refinement over a 24px window around the fiducial target
        for _ in range(2):
            near = (np.abs(xs - seed_x) <= 16) & (np.abs(ys - seed_y) <= 16)
            if int(near.sum()) >= 16:
                seed_x = float(xs[near].mean())
                seed_y = float(ys[near].mean())
        detected.append([seed_x + x0, seed_y + y0])

    dst_pts = np.asarray(detected, dtype=np.float64)
    # PIL PERSPECTIVE transform maps output coordinates (FID_SRC_CENTERS) -> input coordinates (dst_pts)
    coeffs = _solve_perspective_coeffs(dst_pts, FID_SRC_CENTERS)
    rect_frame = captured.transform(
        (FRAME_PX, FRAME_PX), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BILINEAR
    )

    # Adaptive white/black gamut calibration from known bezel reference strips
    rf_arr = np.asarray(rect_frame, dtype=np.float32)
    mid = FRAME_PX // 2
    w_ref = np.median(rf_arr[13:25, mid - 18 : mid + 18], axis=(0, 1))
    k_ref = np.median(rf_arr[FRAME_PX - 25 : FRAME_PX - 13, mid - 18 : mid + 18], axis=(0, 1))
    span = np.maximum(w_ref - k_ref, 40.0)
    canvas_arr = rf_arr[BEZEL_PX : BEZEL_PX + CANVAS_PX, BEZEL_PX : BEZEL_PX + CANVAS_PX]
    cal = np.clip((canvas_arr - k_ref[None, None, :]) * (255.0 / span[None, None, :]), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(cal, mode="RGB"), True


def decode_optical_canvas(canvas_512: Image.Image, grid_dim: int = 4) -> list[ChromaTileV3]:
    """Noise-resistant CIE-Lab Tessera decoder using interior patch medians (erosion of edges)."""
    c_labs = np.asarray([rgb_to_lab(rgb) for rgb in PALETTE_16], dtype=np.float64)
    g_labs = np.asarray([rgb_to_lab(GUTTERS[k]["rgb"]) for k in GUTTER_KEYS], dtype=np.float64)
    arr = np.asarray(canvas_512.convert("RGB"), dtype=np.uint8)
    tile_px = arr.shape[0] // grid_dim
    patch_px = tile_px // 8
    margin = max(2, patch_px // 4)  # sample interior core of each 16x16 patch (immune to edge blur/ringing!)

    out: list[ChromaTileV3] = []
    for r in range(grid_dim):
        for c in range(grid_dim):
            t_arr = arr[r * tile_px : (r + 1) * tile_px, c * tile_px : (c + 1) * tile_px]
            pl = np.zeros((8, 8, 3), dtype=np.float64)
            for py in range(8):
                for px in range(8):
                    sub = t_arr[
                        py * patch_px + margin : (py + 1) * patch_px - margin,
                        px * patch_px + margin : (px + 1) * patch_px - margin,
                    ]
                    med = tuple(int(round(v)) for v in np.median(sub.reshape(-1, 3), axis=0))
                    pl[py, px] = rgb_to_lab(med)

            border = np.concatenate([pl[0, :], pl[7, :], pl[1:7, 0], pl[1:7, 7]], axis=0)
            gi = int(np.argmin(np.linalg.norm(g_labs - np.median(border, axis=0), axis=1)))
            g_ref = g_labs[gi]

            best = (1e18, 0, 0, 0)
            for p_idx, pk in enumerate(PATTERN_KEYS):
                tmpl = TILE_TEMPLATES_8X8[pk]
                a_pts, b_pts, m_pts = [], [], []
                for py in range(8):
                    for px in range(8):
                        ch = tmpl[py][px]
                        (m_pts if ch == "M" else (a_pts if ch == "A" else b_pts)).append(pl[py, px])
                a_arr, b_arr, m_arr = np.asarray(a_pts), np.asarray(b_pts), np.asarray(m_pts)
                ai = int(np.argmin(np.linalg.norm(c_labs - np.median(a_arr, axis=0), axis=1)))
                bi = int(np.argmin(np.linalg.norm(c_labs - np.median(b_arr, axis=0), axis=1)))
                err = (
                    float(np.linalg.norm(m_arr - g_ref, axis=1).sum())
                    + float(np.linalg.norm(a_arr - c_labs[ai], axis=1).sum())
                    + float(np.linalg.norm(b_arr - c_labs[bi], axis=1).sum())
                )
                if err < best[0]:
                    best = (err, p_idx, ai, bi)

            out.append(ChromaTileV3(pattern=PATTERN_KEYS[best[1]], gutter=GUTTER_KEYS[gi], a=best[2], b=best[3]))
    return out


def eval_preds(preds: list[ChromaTileV3], gts: list[ChromaTileV3]) -> dict[str, float]:
    n = len(gts)
    exact = sum(1 for p, g in zip(preds, gts) if p == g)
    op16 = sum(1 for p, g in zip(preds, gts) if p.pattern == g.pattern and p.gutter == g.gutter)
    gut = sum(1 for p, g in zip(preds, gts) if p.gutter == g.gutter)
    col_ab = sum(1 for p, g in zip(preds, gts) if p.a == g.a and p.b == g.b)
    return {
        "tile_exact_pct": round(100.0 * exact / n, 2),
        "op16_pct": round(100.0 * op16 / n, 2),
        "gutter_pct": round(100.0 * gut / n, 2),
        "color_ab_pct": round(100.0 * col_ab / n, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Air-Gapped Optical Diode Resilience Benchmark for Tessera")
    ap.add_argument("--n-canvases", type=int, default=20, help="Unseen 4x4 canvases per stress condition (20 = 320 tiles)")
    ap.add_argument("--out-json", default=str(REPO_ROOT / "results" / "defense_optical_diode.json"))
    args = ap.parse_args()

    split = build_strict_compositional_split()
    test_pairs = split["test_pairs"]
    rng = random.Random(20261216)

    canvases = []
    for _ in range(args.n_canvases):
        tiles = [
            ChromaTileV3(
                pattern=rng.choice(PATTERN_KEYS),
                gutter=rng.choice(GUTTER_KEYS),
                a=pair[0],
                b=pair[1],
            )
            for pair in (rng.choice(test_pairs) for _ in range(16))
        ]
        raw_512 = render_macro_canvas_v3(tiles, grid_dim=4, canvas_px=512)
        framed = wrap_with_optical_frame(raw_512)
        canvases.append((framed, tiles))

    regimes: list[tuple[str, str, dict[str, Any]]] = [
        ("clean", "Clean Baseline (0 deg, lossless)", {}),
        ("skew_4deg", "Perspective Skew (+/-4 deg)", {"skew_deg": 4.0}),
        ("skew_8deg", "Extreme Skew (+/-8 deg)", {"skew_deg": 8.0}),
        ("glare_plus25", "Bright Glare (+25% exp + hotspot)", {"brightness_delta": 0.25, "contrast_delta": -0.15, "glare_strength": 40.0}),
        ("dark_minus25", "Low-Light (-25% exp, -20% ctr)", {"brightness_delta": -0.25, "contrast_delta": -0.20}),
        ("noise_blur_moire", "Sensor Noise (s=12) + Blur + Moire", {"sensor_noise_sigma": 12.0, "blur_radius": 1.2, "moire_amp": 8.0}),
        ("jpeg_q50", "JPEG Q50 Compression", {"jpeg_quality": 50}),
        ("jpeg_q40", "JPEG Q40 Aggressive Compression", {"jpeg_quality": 40}),
        ("combined_scif", "Combined SCIF Diode (+/-6d+Glare+Noise+Q50)", {
            "skew_deg": 6.0, "brightness_delta": 0.15, "contrast_delta": -0.10,
            "glare_strength": 30.0, "sensor_noise_sigma": 8.0, "blur_radius": 0.8,
            "moire_amp": 5.0, "jpeg_quality": 50,
        }),
    ]

    results_by_regime: dict[str, Any] = {}
    for key, label, params in regimes:
        raw_preds: list[ChromaTileV3] = []
        rect_preds: list[ChromaTileV3] = []
        gts: list[ChromaTileV3] = []
        rect_locks = 0
        for idx, (framed, tiles) in enumerate(canvases):
            captured = simulate_optical_channel(framed, seed=1000 + idx * 31, **params)
            raw_crop = captured.crop((BEZEL_PX, BEZEL_PX, BEZEL_PX + CANVAS_PX, BEZEL_PX + CANVAS_PX))
            raw_preds.extend(decode_optical_canvas(raw_crop, grid_dim=4))
            rect_512, locked = detect_fiducials_and_rectify(captured)
            if locked:
                rect_locks += 1
            rect_preds.extend(decode_optical_canvas(rect_512, grid_dim=4))
            gts.extend(tiles)

        results_by_regime[key] = {
            "label": label,
            "tiles_evaluated": len(gts),
            "fiducial_lock_pct": round(100.0 * rect_locks / len(canvases), 2),
            "raw_unrectified": eval_preds(raw_preds, gts),
            "rectified_calibrated": eval_preds(rect_preds, gts),
        }

    out = {
        "benchmark": "tessera_airgap_optical_diode",
        "canvases_per_regime": args.n_canvases,
        "tiles_per_regime": args.n_canvases * 16,
        "frame_px": FRAME_PX,
        "canvas_px": CANVAS_PX,
        "regimes": results_by_regime,
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
