"""
02_render_paper_ecgs.py
-----------------------
CPU-only, clinically faithful 12-lead paper ECG renderer (standard 3x4 + Lead II
rhythm strip, 25 mm/s, 10 mm/mV, 11x8.5 inch thermal ECG grid) from PTB-XL
100 Hz float32 signals.

Supports two realistic acquisition conditions:
  1. `clean`    : Standard clinical flatbed/digital paper ECG scan (25 mm/s, 10 mm/mV,
                  5 mm major / 1 mm minor pink-red ECG grid, crisp anti-aliased traces,
                  lead labels I..V6, calibration pulse, footer text).
  2. `degraded` : Realistic mobile-phone photo degradation using real paper wrinkle
                  textures from `ecg-image-generator/CreasesWrinkles/wrinkles-dataset`,
                  fold creases, uneven hospital lighting/shadow gradient, warm/cool color
                  cast, 3D perspective tilt + +-4 deg rotation on desk border, mild
                  optical Gaussian blur, sensor noise, and mobile JPEG compression.

Strict compliance with MTIC/access.md:
  - Uses ONLY public PTB-XL signals and public assets from `ecg-image-generator`
    (Fonts & wrinkles-dataset).
  - CPU-only (zero GPU usage).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Paths & Clinical Constants
# ---------------------------------------------------------------------------
PTBXL_SIGNAL_PATH = Path(r"D:\farhanhamzah\ptb-xl\X_100hz_float32.npy")
PTBXL_META_PATH = Path(r"D:\farhanhamzah\ptb-xl\metadata_clean.parquet")
ECG_GEN_DIR = Path(
    r"D:\farhanhamzah\static-annava\MTIC\workspace\farhan_handover\code\ECG-Digitiser\ecg-image-generator"
)
FONTS_DIR = ECG_GEN_DIR / "Fonts"
WRINKLES_DIR = ECG_GEN_DIR / "CreasesWrinkles" / "wrinkles-dataset"
DEFAULT_OUT_DIR = Path(r"D:\farhanhamzah\static-annava\MTIC\experiments\data_images")

# Canonical PTB-XL 12-lead order (verified by Einthoven/Goldberger laws)
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_TO_IDX = {name: idx for idx, name in enumerate(LEAD_NAMES)}

# Standard 3x4 + 1R (Lead II) layout (matches Open-ECG-Digitizer `3x4+1R`)
LAYOUT_3X4 = [
    ["I", "aVR", "V1", "V4"],
    ["II", "aVL", "V2", "V5"],
    ["III", "aVF", "V3", "V6"],
]
RHYTHM_LEAD = "II"

# Clinical paper geometry (matches ecg_plot.py: US Letter landscape 11 x 8.5 in)
PAPER_WIDTH_IN = 11.0
PAPER_HEIGHT_IN = 8.5
MM_PER_IN = 25.4
MM_PER_SEC = 25.0
MM_PER_MV = 10.0
MAJOR_GRID_MM = 5.0
MINOR_GRID_MM = 1.0
SAMPLE_RATE_HZ = 100.0
SIGNAL_DURATION_SEC = 10.0  # 1000 samples @ 100 Hz

# Worker-local cache so each process builds the blank grid template only once
_WORKER_CACHE: dict[str, Any] = {}


def _get_worker_assets(dpi: int, show_dc_pulse: bool) -> dict[str, Any]:
    key = f"{dpi}_{show_dc_pulse}"
    if key in _WORKER_CACHE:
        return _WORKER_CACHE[key]

    width_px = int(round(PAPER_WIDTH_IN * dpi))
    height_px = int(round(PAPER_HEIGHT_IN * dpi))
    px_per_mm = dpi / MM_PER_IN
    px_per_sec = MM_PER_SEC * px_per_mm
    px_per_mv = MM_PER_MV * px_per_mm

    # Pre-render clinical pink/red ECG paper grid (BGR for OpenCV)
    # Colors calibrated to standard thermal ECG paper & ecg_plot.py colour5
    canvas = np.full((height_px, width_px, 3), 255, dtype=np.uint8)

    # Subtle off-white paper tone
    canvas[:, :] = (253, 253, 255)  # BGR

    # Minor 1 mm grid lines (soft pink)
    minor_bgr = (224, 224, 252)
    major_bgr = (140, 140, 238)

    total_mm_x = PAPER_WIDTH_IN * MM_PER_IN  # 279.4 mm
    total_mm_y = PAPER_HEIGHT_IN * MM_PER_IN  # 215.9 mm

    # Draw minor grid lines first
    n_minor_x = int(math.floor(total_mm_x / MINOR_GRID_MM)) + 1
    for m in range(n_minor_x):
        if m % 5 == 0:
            continue
        x = int(round(m * MINOR_GRID_MM * px_per_mm))
        if 0 <= x < width_px:
            canvas[:, x] = minor_bgr

    n_minor_y = int(math.floor(total_mm_y / MINOR_GRID_MM)) + 1
    for m in range(n_minor_y):
        if m % 5 == 0:
            continue
        y = int(round(m * MINOR_GRID_MM * px_per_mm))
        if 0 <= y < height_px:
            canvas[y, :] = minor_bgr

    # Draw major 5 mm grid lines (slightly thicker / stronger)
    major_thick = max(1, int(round(dpi / 150.0)))
    n_major_x = int(math.floor(total_mm_x / MAJOR_GRID_MM)) + 1
    for m in range(n_major_x):
        x = int(round(m * MAJOR_GRID_MM * px_per_mm))
        if 0 <= x < width_px:
            cv2.line(canvas, (x, 0), (x, height_px - 1), major_bgr, thickness=major_thick)

    n_major_y = int(math.floor(total_mm_y / MAJOR_GRID_MM)) + 1
    for m in range(n_major_y):
        y = int(round(m * MAJOR_GRID_MM * px_per_mm))
        if 0 <= y < height_px:
            cv2.line(canvas, (0, y), (width_px - 1, y), major_bgr, thickness=major_thick)

    # Compute exact signal layout coordinates
    # Signal spans 10.0 s = 250 mm. Paper width = 279.4 mm -> 29.4 mm total horizontal margin.
    dc_pulse_mm = 5.0 if show_dc_pulse else 0.0  # 0.2 s = 5 mm
    dc_gap_mm = 1.5 if show_dc_pulse else 0.0
    left_margin_mm = (total_mm_x - (SIGNAL_DURATION_SEC * MM_PER_SEC + dc_pulse_mm + dc_gap_mm)) / 2.0
    # Snap left margin to nearest major grid line (5 mm) for clean clinical aesthetics
    left_margin_mm = max(5.0, round(left_margin_mm / 5.0) * 5.0)

    x_dc_start_px = left_margin_mm * px_per_mm
    x_sig_start_px = (left_margin_mm + dc_pulse_mm + dc_gap_mm) * px_per_mm
    x_sig_end_px = x_sig_start_px + SIGNAL_DURATION_SEC * px_per_sec

    # 4 rows vertically spaced evenly across the printable area (header top ~28 mm, footer ~18 mm)
    # Matches standard clinical 3x4+1R spacing (~42 mm per row = ~4.2 mV separation -> minimal overlap)
    row_centers_mm = [52.0, 96.0, 140.0, 182.0]
    row_centers_px = [rc * px_per_mm for rc in row_centers_mm]

    # Load font from ecg-image-generator/Fonts
    font_candidates = [
        FONTS_DIR / "Arial_Bold.ttf",
        FONTS_DIR / "Arial.ttf",
        FONTS_DIR / "Verdana_Bold.ttf",
    ]
    font_path = next((p for p in font_candidates if p.exists()), None)
    lead_font_px = max(14, int(round(12.5 * dpi / 72.0)))
    footer_font_px = max(12, int(round(10.5 * dpi / 72.0)))
    if font_path is not None:
        lead_font = ImageFont.truetype(str(font_path), lead_font_px)
        footer_font = ImageFont.truetype(str(font_path), footer_font_px)
    else:
        lead_font = ImageFont.load_default()
        footer_font = ImageFont.load_default()

    # Load wrinkle texture paths once
    wrinkle_paths = sorted(WRINKLES_DIR.glob("*.jpg")) if WRINKLES_DIR.exists() else []

    # Load signal memmap once per worker
    X_mmap = np.load(PTBXL_SIGNAL_PATH, mmap_mode="r")

    assets = {
        "canvas": canvas,
        "width_px": width_px,
        "height_px": height_px,
        "px_per_mm": px_per_mm,
        "px_per_sec": px_per_sec,
        "px_per_mv": px_per_mv,
        "x_dc_start_px": x_dc_start_px,
        "x_sig_start_px": x_sig_start_px,
        "x_sig_end_px": x_sig_end_px,
        "row_centers_px": row_centers_px,
        "lead_font": lead_font,
        "footer_font": footer_font,
        "wrinkle_paths": wrinkle_paths,
        "X_mmap": X_mmap,
        "dpi": dpi,
        "show_dc_pulse": show_dc_pulse,
    }
    _WORKER_CACHE[key] = assets
    return assets


def render_clean_ecg(
    signal_100hz: np.ndarray,
    assets: dict[str, Any],
    show_dc_pulse: bool = True,
    show_col_separators: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Render a single (1000, 12) float32 mV signal into a standard 3x4+1R BGR paper ECG image.
    Returns (bgr_image, geometry_metadata).
    """
    img = assets["canvas"].copy()
    px_per_mm = assets["px_per_mm"]
    px_per_sec = assets["px_per_sec"]
    px_per_mv = assets["px_per_mv"]
    x_dc_start = assets["x_dc_start_px"]
    x_start = assets["x_sig_start_px"]
    row_centers = assets["row_centers_px"]
    dpi = assets["dpi"]

    # Subpixel precision shift for crisp OpenCV anti-aliased polylines
    shift = 4
    scale = 1 << shift
    trace_thick = max(2, int(round(dpi / 95.0)))  # ~2 px @ 180-200 DPI
    trace_color = (18, 18, 18)  # near-black thermal ink (BGR)

    # Upsample 100 Hz -> 400 Hz with linear/cubic interpolation for smooth sharp R-peaks?
    # Linear polyline at 100 Hz is 1.97 px/sample @ 200 DPI which is already smooth & faithful!
    n_samples = signal_100hz.shape[0]  # 1000
    col_samples = n_samples // 4  # 250 (2.5 s)
    dt = 1.0 / SAMPLE_RATE_HZ

    # Helper to draw a clipped mV trace onto a row
    # Clip extreme outlier deflections to +-2.6 mV so adjacent rows never collide catastrophically
    # (note: >99.9% of PTB-XL ECG samples lie within [-2.5, +2.5] mV)
    max_deflect_mv = 2.6

    lead_boxes: dict[str, list[float]] = {}

    # Draw 3x4 lead rows
    for row_idx in range(3):
        y0 = row_centers[row_idx]

        # Optional 1 mV x 0.2 s calibration pulse at left of row
        if show_dc_pulse:
            p_w = 5.0 * px_per_mm  # 5 mm = 0.2 s
            p_h = 10.0 * px_per_mm  # 10 mm = 1.0 mV
            p_lead = 1.0 * px_per_mm
            pulse_pts = np.array(
                [
                    [x_dc_start, y0],
                    [x_dc_start + p_lead, y0],
                    [x_dc_start + p_lead, y0 - p_h],
                    [x_dc_start + p_w - p_lead, y0 - p_h],
                    [x_dc_start + p_w - p_lead, y0],
                    [x_dc_start + p_w, y0],
                ],
                dtype=np.float64,
            )
            cv2.polylines(
                img,
                [np.round(pulse_pts * scale).astype(np.int32)],
                isClosed=False,
                color=trace_color,
                thickness=trace_thick,
                lineType=cv2.LINE_AA,
                shift=shift,
            )

        for col_idx in range(4):
            lead_name = LAYOUT_3X4[row_idx][col_idx]
            lead_i = LEAD_TO_IDX[lead_name]
            s0 = col_idx * col_samples
            s1 = (col_idx + 1) * col_samples
            seg = np.clip(signal_100hz[s0:s1, lead_i].astype(np.float64), -max_deflect_mv, max_deflect_mv)

            t_sec = (np.arange(s0, s1, dtype=np.float64)) * dt
            xs = x_start + t_sec * px_per_sec
            ys = y0 - seg * px_per_mv

            pts = np.stack([xs, ys], axis=1)
            cv2.polylines(
                img,
                [np.round(pts * scale).astype(np.int32)],
                isClosed=False,
                color=trace_color,
                thickness=trace_thick,
                lineType=cv2.LINE_AA,
                shift=shift,
            )

            lead_boxes[lead_name] = [
                float(xs[0]),
                float(y0 - 2.0 * px_per_mv),
                float(xs[-1]),
                float(y0 + 2.0 * px_per_mv),
            ]

            # Short vertical column separator tick (standard clinical marker)
            if show_col_separators and col_idx < 3:
                sep_x = int(round(x_start + (col_idx + 1) * 2.5 * px_per_sec))
                tick_half = int(round(2.5 * px_per_mm))
                cv2.line(
                    img,
                    (sep_x, int(round(y0 - tick_half))),
                    (sep_x, int(round(y0 + tick_half))),
                    trace_color,
                    thickness=max(2, trace_thick),
                    lineType=cv2.LINE_AA,
                )

    # Draw Row 3: Full 10-second Lead II rhythm strip
    y_rhythm = row_centers[3]
    if show_dc_pulse:
        p_w = 5.0 * px_per_mm
        p_h = 10.0 * px_per_mm
        p_lead = 1.0 * px_per_mm
        pulse_pts = np.array(
            [
                [x_dc_start, y_rhythm],
                [x_dc_start + p_lead, y_rhythm],
                [x_dc_start + p_lead, y_rhythm - p_h],
                [x_dc_start + p_w - p_lead, y_rhythm - p_h],
                [x_dc_start + p_w - p_lead, y_rhythm],
                [x_dc_start + p_w, y_rhythm],
            ],
            dtype=np.float64,
        )
        cv2.polylines(
            img,
            [np.round(pulse_pts * scale).astype(np.int32)],
            isClosed=False,
            color=trace_color,
            thickness=trace_thick,
            lineType=cv2.LINE_AA,
            shift=shift,
        )

    rhythm_seg = np.clip(signal_100hz[:, LEAD_TO_IDX[RHYTHM_LEAD]].astype(np.float64), -max_deflect_mv, max_deflect_mv)
    t_full = np.arange(n_samples, dtype=np.float64) * dt
    xs_full = x_start + t_full * px_per_sec
    ys_full = y_rhythm - rhythm_seg * px_per_mv
    pts_full = np.stack([xs_full, ys_full], axis=1)
    cv2.polylines(
        img,
        [np.round(pts_full * scale).astype(np.int32)],
        isClosed=False,
        color=trace_color,
        thickness=trace_thick,
        lineType=cv2.LINE_AA,
        shift=shift,
    )
    lead_boxes["II_rhythm"] = [
        float(xs_full[0]),
        float(y_rhythm - 2.0 * px_per_mv),
        float(xs_full[-1]),
        float(y_rhythm + 2.0 * px_per_mv),
    ]

    # Draw crisp lead labels and standard clinical footer using Pillow
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    lead_font = assets["lead_font"]
    footer_font = assets["footer_font"]
    text_color = (15, 15, 15)

    label_x_pad = 1.8 * px_per_mm
    label_y_offset = 4.5 * px_per_mm  # cleanly below baseline (matching ecg_plot.py)

    for row_idx in range(3):
        y_label = row_centers[row_idx] + label_y_offset
        for col_idx in range(4):
            lead_name = LAYOUT_3X4[row_idx][col_idx]
            x_label = x_start + col_idx * 2.5 * px_per_sec + label_x_pad
            draw.text((x_label, y_label), lead_name, fill=text_color, font=lead_font)

    # Rhythm lead label
    draw.text((x_start + label_x_pad, y_rhythm + label_y_offset), RHYTHM_LEAD, fill=text_color, font=lead_font)

    # Standard clinical calibration footer (bottom left, clear of traces)
    y_footer = assets["height_px"] - int(round(10.0 * px_per_mm))
    draw.text(
        (x_start, y_footer),
        "25 mm/s    10 mm/mV    12-Lead Standard ECG (3x4 + II)",
        fill=(40, 40, 40),
        font=footer_font,
    )

    out_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    geom = {
        "x_sig_start_px": float(x_start),
        "x_sig_end_px": float(assets["x_sig_end_px"]),
        "row_y_centers_px": [float(y) for y in row_centers],
        "lead_boxes": lead_boxes,
    }
    return out_bgr, geom


def apply_mobile_photo_degradation(
    clean_bgr: np.ndarray,
    rng: np.random.Generator,
    wrinkle_paths: list[Path],
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Apply realistic Condition 2 (Mobile Phone Photo) degradation:
      1. Real paper wrinkle texture overlay (from ecg-image-generator/wrinkles-dataset)
      2. Subtle paper fold crease shading (1-2 folds)
      3. Uneven hospital illumination / directional shadow gradient + color temperature shift
      4. Realistic 3D perspective tilt + +-4 deg in-plane rotation on neutral desk backdrop
      5. Mild camera defocus Gaussian blur + sensor noise
      6. JPEG compression (quality 68-85)
    """
    h, w = clean_bgr.shape[:2]
    img = clean_bgr.astype(np.float32) / 255.0

    # 1. Real wrinkle texture overlay (soft multiply shading)
    wrinkle_name = "none"
    wrinkle_strength = float(rng.uniform(0.14, 0.30))
    if wrinkle_paths:
        wpath = wrinkle_paths[int(rng.integers(0, len(wrinkle_paths)))]
        wrinkle_name = wpath.name
        w_tex = cv2.imread(str(wpath), cv2.IMREAD_GRAYSCALE)
        if w_tex is not None:
            # Random flip/crop for variety
            if rng.random() < 0.5:
                w_tex = cv2.flip(w_tex, 1)
            if rng.random() < 0.5:
                w_tex = cv2.flip(w_tex, 0)
            w_tex = cv2.resize(w_tex, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            # Center around 1.0 so it modulates shading realistically without washing out traces
            w_centered = 1.0 + wrinkle_strength * (w_tex - float(w_tex.mean())) / (float(w_tex.std()) + 1e-5) * 0.24
            w_centered = np.clip(w_centered, 0.76, 1.10)
            img = img * w_centered[:, :, None]

    # 2. Subtle paper fold crease lines (1-2 soft shadows)
    n_creases = int(rng.integers(1, 3))
    crease_mask = np.ones((h, w), dtype=np.float32)
    for _ in range(n_creases):
        if rng.random() < 0.5:
            # Vertical-ish fold
            x1 = int(rng.uniform(0.2 * w, 0.8 * w))
            x2 = int(np.clip(x1 + rng.uniform(-0.08 * w, 0.08 * w), 0, w - 1))
            cv2.line(crease_mask, (x1, 0), (x2, h - 1), 0.86, thickness=int(rng.integers(4, 10)))
            cv2.line(crease_mask, (x1 + 5, 0), (x2 + 5, h - 1), 1.06, thickness=int(rng.integers(3, 7)))
        else:
            # Horizontal-ish fold
            y1 = int(rng.uniform(0.2 * h, 0.8 * h))
            y2 = int(np.clip(y1 + rng.uniform(-0.08 * h, 0.08 * h), 0, h - 1))
            cv2.line(crease_mask, (0, y1), (w - 1, y2), 0.86, thickness=int(rng.integers(4, 10)))
            cv2.line(crease_mask, (0, y1 + 5), (w - 1, y2 + 5), 1.06, thickness=int(rng.integers(3, 7)))
    crease_mask = cv2.GaussianBlur(crease_mask, (0, 0), sigmaX=7.0)
    img = img * crease_mask[:, :, None]

    # 3. Uneven lighting / shadow gradient + warm/cool white balance tint
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx_n = (xx / w) - 0.5
    yy_n = (yy / h) - 0.5
    angle = float(rng.uniform(0, 2 * math.pi))
    grad_strength = float(rng.uniform(0.10, 0.24))
    linear_grad = 1.0 + grad_strength * (math.cos(angle) * xx_n + math.sin(angle) * yy_n)

    # Radial vignette / overhead lamp hotspot
    cx = float(rng.uniform(-0.35, 0.35))
    cy = float(rng.uniform(-0.35, 0.35))
    rad_strength = float(rng.uniform(0.08, 0.20))
    radial = 1.0 - rad_strength * ((xx_n - cx) ** 2 + (yy_n - cy) ** 2)
    illum = np.clip(linear_grad * radial * float(rng.uniform(0.88, 1.02)), 0.65, 1.08)
    img = img * illum[:, :, None]

    # Mild white-balance color cast (BGR multipliers)
    temp_shift = float(rng.uniform(-0.06, 0.06))
    wb = np.array([1.0 - temp_shift, 1.0 - 0.15 * abs(temp_shift), 1.0 + temp_shift], dtype=np.float32)
    img = np.clip(img * wb[None, None, :], 0.0, 1.0)

    img_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)

    # 4. Perspective tilt + in-plane rotation (+-4 degrees) on subtle desk border
    pad_x = int(round(0.045 * w))
    pad_y = int(round(0.045 * h))
    desk_val = int(rng.integers(75, 135))
    desk_color = (desk_val, desk_val + int(rng.integers(-5, 8)), desk_val + int(rng.integers(-5, 12)))
    padded = cv2.copyMakeBorder(img_u8, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=desk_color)
    ph, pw = padded.shape[:2]

    # Rotation +-4 deg around center + mild perspective corner jitter (<= 2.2% of dimension)
    rot_deg = float(rng.uniform(-4.0, 4.0))
    src_pts = np.array(
        [[pad_x, pad_y], [pad_x + w, pad_y], [pad_x + w, pad_y + h], [pad_x, pad_y + h]],
        dtype=np.float32,
    )
    center = np.array([pw / 2.0, ph / 2.0], dtype=np.float32)
    rad = math.radians(rot_deg)
    rot_m = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]], dtype=np.float32)
    dst_pts = ((src_pts - center) @ rot_m.T) + center

    persp_frac = float(rng.uniform(0.008, 0.022))
    jitter = np.stack(
        [
            rng.uniform(-persp_frac * w, persp_frac * w, size=4),
            rng.uniform(-persp_frac * h, persp_frac * h, size=4),
        ],
        axis=1,
    ).astype(np.float32)
    dst_pts = dst_pts + jitter

    H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(
        padded,
        H_mat,
        (pw, ph),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=desk_color,
    )
    # Resize back to original (w, h) so storage stays uniform & compact
    warped = cv2.resize(warped, (w, h), interpolation=cv2.INTER_AREA)

    # 5. Mild camera blur + Gaussian sensor noise
    blur_sigma = float(rng.uniform(0.35, 0.85))
    if blur_sigma > 0.40:
        warped = cv2.GaussianBlur(warped, (0, 0), sigmaX=blur_sigma)

    noise_sigma = float(rng.uniform(2.5, 6.5))
    noise = rng.normal(0.0, noise_sigma, size=warped.shape).astype(np.float32)
    warped = np.clip(warped.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 6. Realistic mobile JPEG compression quality
    jpeg_quality = int(rng.integers(68, 86))

    params = {
        "wrinkle": wrinkle_name,
        "wrinkle_strength": round(wrinkle_strength, 3),
        "n_creases": n_creases,
        "grad_strength": round(grad_strength, 3),
        "rot_deg": round(rot_deg, 2),
        "persp_frac": round(persp_frac, 4),
        "blur_sigma": round(blur_sigma, 2),
        "noise_sigma": round(noise_sigma, 2),
        "jpeg_quality": jpeg_quality,
    }
    return warped, params


def _render_task(task: dict[str, Any]) -> dict[str, Any]:
    dpi = task["dpi"]
    show_dc_pulse = task["show_dc_pulse"]
    assets = _get_worker_assets(dpi, show_dc_pulse)
    row_idx = task["row_idx"]
    ecg_id = task["ecg_id"]
    condition = task["condition"]
    out_path = Path(task["out_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    signal = np.array(assets["X_mmap"][row_idx], dtype=np.float32)
    clean_bgr, geom = render_clean_ecg(signal, assets, show_dc_pulse=show_dc_pulse)

    if condition == "clean":
        img_to_save = clean_bgr
        deg_params: dict[str, Any] = {}
        ext = out_path.suffix.lower()
        if ext in (".jpg", ".jpeg"):
            cv2.imwrite(str(out_path), img_to_save, [cv2.IMWRITE_JPEG_QUALITY, 92])
        else:
            cv2.imwrite(str(out_path), img_to_save, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    else:
        rng = np.random.default_rng(seed=20260000 + int(ecg_id))
        img_to_save, deg_params = apply_mobile_photo_degradation(
            clean_bgr, rng=rng, wrinkle_paths=assets["wrinkle_paths"]
        )
        cv2.imwrite(str(out_path), img_to_save, [cv2.IMWRITE_JPEG_QUALITY, deg_params["jpeg_quality"]])

    h, w = img_to_save.shape[:2]
    return {
        "image_id": task["image_id"],
        "row_idx": int(row_idx),
        "ecg_id": int(ecg_id),
        "patient_id": float(task["patient_id"]),
        "strat_fold": int(task["strat_fold"]),
        "condition": condition,
        "image_path": str(out_path),
        "rel_path": task["rel_path"],
        "file_bytes": int(out_path.stat().st_size),
        "width": int(w),
        "height": int(h),
        "dpi": int(dpi),
        "px_per_mm": float(assets["px_per_mm"]),
        "mm_per_sec": float(MM_PER_SEC),
        "mm_per_mv": float(MM_PER_MV),
        "show_dc_pulse": bool(show_dc_pulse),
        "x_sig_start_px": float(geom["x_sig_start_px"]),
        "x_sig_end_px": float(geom["x_sig_end_px"]),
        "row_y_centers_px_json": json.dumps(geom["row_y_centers_px"]),
        "lead_boxes_json": json.dumps(geom["lead_boxes"]),
        "degradation_params_json": json.dumps(deg_params),
        "NORM": int(task["NORM"]),
        "MI": int(task["MI"]),
        "STTC": int(task["STTC"]),
        "CD": int(task["CD"]),
        "HYP": int(task["HYP"]),
        "age": float(task["age"]) if pd.notna(task["age"]) else np.nan,
        "sex": int(task["sex"]) if pd.notna(task["sex"]) else -1,
        "age_band": str(task["age_band"]),
        "sex_label": str(task["sex_label"]),
    }


def stratified_sample_indices(sub_df: pd.DataFrame, n_samples: int, seed: int = 42) -> np.ndarray:
    """Stratified sample on the 5-label binary signature so all 5 diagnostic superclasses stay balanced."""
    if n_samples <= 0 or n_samples >= len(sub_df):
        return sub_df.index.to_numpy()

    rng = np.random.default_rng(seed)
    sig = (
        sub_df["NORM"].astype(str)
        + sub_df["MI"].astype(str)
        + sub_df["STTC"].astype(str)
        + sub_df["CD"].astype(str)
        + sub_df["HYP"].astype(str)
    )
    # Group rare signatures into "RARE" so every stratum has enough samples
    vc = sig.value_counts()
    sig = sig.where(sig.map(vc) >= 5, "RARE")

    chosen: list[int] = []
    frac = n_samples / len(sub_df)
    remainders: list[tuple[float, str, np.ndarray]] = []
    for stratum, grp in sub_df.groupby(sig):
        ids = grp.index.to_numpy()
        exact = len(ids) * frac
        k = int(math.floor(exact))
        k = min(k, len(ids))
        perm = rng.permutation(ids)
        chosen.extend(perm[:k].tolist())
        if k < len(ids):
            remainders.append((exact - k, str(stratum), perm[k:]))

    # Top up remaining slots by largest fractional remainder
    need = n_samples - len(chosen)
    remainders.sort(key=lambda x: x[0], reverse=True)
    for _, _, leftover in remainders:
        if need <= 0:
            break
        chosen.append(int(leftover[0]))
        need -= 1

    # Preserve original order
    chosen_set = set(chosen)
    return np.array([idx for idx in sub_df.index if idx in chosen_set], dtype=np.int64)


def build_tasks(
    df: pd.DataFrame,
    mode: str,
    out_dir: Path,
    dpi: int,
    show_dc_pulse: bool,
    clean_ext: str,
    fold9_n: int,
    fold10_degraded_n: int,
) -> list[dict[str, Any]]:
    # Map ecg_id -> 0-based positional row_idx in X_100hz_float32.npy
    df_pos = df.copy()
    df_pos["row_idx"] = np.arange(len(df_pos), dtype=np.int64)

    tasks: list[dict[str, Any]] = []

    def add_record(row: pd.Series, ecg_id: int, condition: str, subdir: str) -> None:
        ext = clean_ext if condition == "clean" else ".jpg"
        rel_path = f"{subdir}/{ecg_id}_{condition}{ext}"
        tasks.append(
            {
                "image_id": f"{ecg_id}_{condition}",
                "row_idx": int(row["row_idx"]),
                "ecg_id": int(ecg_id),
                "patient_id": float(row["patient_id"]),
                "strat_fold": int(row["strat_fold"]),
                "condition": condition,
                "out_path": str(out_dir / rel_path),
                "rel_path": rel_path,
                "dpi": dpi,
                "show_dc_pulse": show_dc_pulse,
                "NORM": int(row["NORM"]),
                "MI": int(row["MI"]),
                "STTC": int(row["STTC"]),
                "CD": int(row["CD"]),
                "HYP": int(row["HYP"]),
                "age": row["age"],
                "sex": row["sex"],
                "age_band": row["age_band"],
                "sex_label": row["sex_label"],
            }
        )

    if mode == "smoke":
        sub10 = df_pos[df_pos["strat_fold"] == 10]
        ecg_ids = stratified_sample_indices(sub10, 20, seed=42)
        for eid in ecg_ids:
            row = df_pos.loc[eid]
            add_record(row, int(eid), "clean", "smoke/clean")
            add_record(row, int(eid), "degraded", "smoke/degraded")
    elif mode == "full":
        # Fold 9 Clean (calibration/validation): ALL 2,146 records if fold9_n <= 0
        sub9 = df_pos[df_pos["strat_fold"] == 9]
        f9_ids = stratified_sample_indices(sub9, fold9_n, seed=42) if fold9_n > 0 else sub9.index.to_numpy()
        for eid in f9_ids:
            add_record(df_pos.loc[eid], int(eid), "clean", "clean/fold9")

        # Fold 10 Clean (full official PTB-XL test set: ALL 2,158 records!)
        sub10 = df_pos[df_pos["strat_fold"] == 10]
        for eid in sub10.index.to_numpy():
            add_record(df_pos.loc[eid], int(eid), "clean", "clean/fold10")

        # Fold 10 Degraded Stress-Test (500 stratified records, mobile photo artifacts)
        f10_deg_ids = stratified_sample_indices(sub10, fold10_degraded_n, seed=1042)
        for eid in f10_deg_ids:
            add_record(df_pos.loc[eid], int(eid), "degraded", "degraded/fold10")
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Render clinical 3x4+1R paper ECG images from PTB-XL.")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--dpi", type=int, default=180, help="Rendering DPI (180 -> 1980x1530 px).")
    parser.add_argument(
        "--dc-pulse",
        dest="dc_pulse",
        action="store_true",
        default=True,
        help="Include standard 1 mV x 0.2 s calibration pulse.",
    )
    parser.add_argument("--no-dc-pulse", dest="dc_pulse", action="store_false")
    parser.add_argument("--clean-ext", choices=[".jpg", ".png"], default=".png")
    parser.add_argument(
        "--fold9-n",
        type=int,
        default=-1,
        help="Fold 9 clean record count (-1 = ALL 2,146 records).",
    )
    parser.add_argument(
        "--fold10-degraded-n",
        type=int,
        default=500,
        help="Fold 10 degraded stress-test record count.",
    )
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    t0 = time.perf_counter()
    df = pd.read_parquet(PTBXL_META_PATH)
    tasks = build_tasks(
        df=df,
        mode=args.mode,
        out_dir=args.out_dir,
        dpi=args.dpi,
        show_dc_pulse=args.dc_pulse,
        clean_ext=args.clean_ext,
        fold9_n=args.fold9_n,
        fold10_degraded_n=args.fold10_degraded_n,
    )
    print(
        f"[02_render] mode={args.mode} | tasks={len(tasks)} | dpi={args.dpi} | "
        f"dc_pulse={args.dc_pulse} | workers={args.workers}"
    )

    records: list[dict[str, Any]] = []
    if args.workers <= 1:
        for t in tasks:
            records.append(_render_task(t))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_render_task, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                records.append(fut.result())
                if i % 500 == 0 or i == len(tasks):
                    elapsed = time.perf_counter() - t0
                    rate = i / max(elapsed, 1e-6)
                    print(f"  Rendered {i}/{len(tasks)} ({rate:.1f} img/s, elapsed {elapsed:.1f}s)")

    manifest_df = pd.DataFrame(records).sort_values(["condition", "strat_fold", "row_idx"]).reset_index(drop=True)
    manifest_name = "manifest_smoke.parquet" if args.mode == "smoke" else "manifest_images.parquet"
    manifest_path = args.out_dir / manifest_name
    manifest_df.to_parquet(manifest_path, index=False)

    total_mb = manifest_df["file_bytes"].sum() / (1024.0 * 1024.0)
    elapsed = time.perf_counter() - t0
    print(f"[02_render] Done in {elapsed:.1f}s | saved {len(manifest_df)} images ({total_mb:.1f} MB)")
    print(f"[02_render] Manifest: {manifest_path}")
    print(manifest_df.groupby(["condition", "strat_fold"]).size().to_string())


if __name__ == "__main__":
    main()
