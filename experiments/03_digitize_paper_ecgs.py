"""
03_digitize_paper_ecgs.py
-------------------------
GPU-ready (and CPU-compatible) batch paper-ECG digitization pipeline using
Open-ECG-Digitizer (Allowed weights ONLY: `unet_weights_07072025.pt` and
`lead_name_unet_weights_07072025.pt`, trained solely on synthetic CODE-15% —
ZERO overlap with PTB-XL Fold 9 & Fold 10).

For every image listed in `manifest_images.parquet` (or `manifest_smoke.parquet`),
this script:
  1. Runs Open-ECG-Digitizer (`InferenceWrapper` with `3x4+1R` layout config,
     `target_num_samples=1000` -> 100 Hz x 10 s).
  2. Converts output canonical traces from microvolts (uV) to millivolts (mV)
     matching PTB-XL (`(1000, 12)` float32 + `(1000, 12)` bool `valid_mask`).
     NOTE: In `*_signals_100hz.npy`, unplotted/NaN positions are zero-filled
     (`0.0`) so downstream neural networks can ingest them directly alongside
     `*_valid_mask.npy`.
  3. Extracts and saves full XAI visual back-projection metadata per image
     (`source_points` perspective corners, `pixel_spacing_mm`, aligned image
     dimensions, detected lead text centroids).
  4. Evaluates per-lead & overall digitization accuracy against PTB-XL ground
     truth (`X_100hz_float32.npy`): Pearson r, SNR (dB), RMSE (mV), lead
     recovery rate, and optimal time-shift diagnostic (matching PhysioNet 2024 /
     Open-ECG-Digitizer evaluation protocol, plus zero-shift metrics).
  5. Supports incremental checkpointing/resuming for large GPU batch runs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
OPEN_ECG_DIR = Path(
    r"D:\farhanhamzah\static-annava\MTIC\workspace\farhan_handover\code\Open-ECG-Digitizer"
)
PTBXL_SIGNAL_PATH = Path(r"D:\farhanhamzah\ptb-xl\X_100hz_float32.npy")
DEFAULT_MANIFEST = Path(
    r"D:\farhanhamzah\static-annava\MTIC\experiments\data_images\manifest_images.parquet"
)
DEFAULT_OUT_DIR = Path(
    r"D:\farhanhamzah\static-annava\MTIC\experiments\results\digitization"
)

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def load_image_tensor(image_path: str) -> torch.Tensor:
    """Load RGB image as uint8 tensor of shape (1, 3, H, W)."""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        arr = np.array(rgb, dtype=np.uint8, copy=True)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor


def build_digitizer(
    device: str = "cpu",
    target_num_samples: int = 1000,
    resample_size: int = 2400,
    seed: int = 42,
) -> Any:
    """Instantiate Open-ECG-Digitizer InferenceWrapper with strictly Allowed weights."""
    if str(OPEN_ECG_DIR) not in sys.path:
        sys.path.insert(0, str(OPEN_ECG_DIR))

    # Open-ECG-Digitizer resolves relative weight/config paths from its repo root
    prev_cwd = os.getcwd()
    os.chdir(str(OPEN_ECG_DIR))
    try:
        from src.config.default import get_cfg, import_class_from_path

        cfg = get_cfg("src/config/inference_wrapper_george-moody-2024.yml")
        cfg.defrost()
        cfg.MODEL.KWARGS.device = device
        cfg.MODEL.KWARGS.resample_size = resample_size
        cfg.MODEL.KWARGS.apply_dewarping = False
        cfg.MODEL.KWARGS.rotate_on_resample = True
        cfg.MODEL.KWARGS.enable_timing = False
        cfg.MODEL.KWARGS.config.LAYOUT_IDENTIFIER.KWARGS.device = device
        cfg.MODEL.KWARGS.config.LAYOUT_IDENTIFIER.KWARGS.target_num_samples = target_num_samples
        cfg.MODEL.KWARGS.config.LAYOUT_IDENTIFIER.KWARGS.required_valid_samples = 2
        cfg.MODEL.KWARGS.config.LAYOUT_IDENTIFIER.KWARGS.possibly_flipped = False
        cfg.freeze()

        cls = import_class_from_path(cfg.MODEL.class_path)
        kwargs = dict(cfg.MODEL.KWARGS)
        kwargs["seed"] = seed
        wrapper = cls(**kwargs)
        # Note: segmentation_model and identifier.unet are already set to eval() inside InferenceWrapper.__init__
        return wrapper
    finally:
        os.chdir(prev_cwd)


def compute_lead_metrics(
    gt_mv: np.ndarray,
    pred_mv: np.ndarray,
    valid_mask: np.ndarray,
    max_shift: int = 20,
) -> dict[str, Any]:
    """
    Compare digitized (1000, 12) mV signal against ground truth (1000, 12) mV signal.
    Only evaluates over valid_mask == True (e.g. 2.5s per standard lead, 10s for Lead II).
    Computes both best-shift (PhysioNet 2024 / Open-ECG-Digitizer protocol, shift in [-max_shift, +max_shift])
    and zero-shift metrics.
    """
    shifts = list(range(-max_shift, max_shift + 1))
    per_lead: dict[str, dict[str, float]] = {}

    rs_best, snrs_best, rmses_best = [], [], []
    rs_zero, snrs_zero = [], []
    recovered_count = 0

    for li, lname in enumerate(LEAD_NAMES):
        g = gt_mv[:, li].astype(np.float64)
        p = np.where(valid_mask[:, li], pred_mv[:, li].astype(np.float64), np.nan)
        valid_frac = float(valid_mask[:, li].mean())

        if valid_mask[:, li].sum() < 20:
            per_lead[lname] = {
                "r": np.nan,
                "snr_db": np.nan,
                "rmse_mv": np.nan,
                "shift": 0,
                "r_zero": np.nan,
                "snr_zero": np.nan,
                "valid_frac": valid_frac,
            }
            continue

        best_snr = -np.inf
        best_r = np.nan
        best_rmse = np.nan
        best_shift = 0
        r_zero = np.nan
        snr_zero = np.nan

        for sh in shifts:
            if sh == 0:
                g_s, p_s = g, p
            elif sh > 0:
                g_s, p_s = g[sh:], p[:-sh]
            else:
                g_s, p_s = g[:sh], p[-sh:]

            m = ~(np.isnan(g_s) | np.isnan(p_s))
            if m.sum() < 20:
                continue
            gv = g_s[m]
            pv = p_s[m]
            gv = gv - gv.mean()
            pv = pv - pv.mean()

            g_std = float(np.sqrt(np.mean(gv**2)))
            p_std = float(np.sqrt(np.mean(pv**2)))
            if g_std < 1e-8 or p_std < 1e-8:
                r = 0.0
            else:
                r = float(np.mean(gv * pv) / (g_std * p_std))

            noise_pow = float(np.mean((gv - pv) ** 2))
            sig_pow = float(np.mean(gv**2))
            rmse = float(np.sqrt(noise_pow))
            snr = float(10.0 * np.log10(sig_pow / max(noise_pow, 1e-12))) if sig_pow > 1e-12 else np.nan

            if sh == 0:
                r_zero = r
                snr_zero = snr

            if snr > best_snr:
                best_snr = snr
                best_r = r
                best_rmse = rmse
                best_shift = sh

        per_lead[lname] = {
            "r": best_r,
            "snr_db": best_snr if np.isfinite(best_snr) else np.nan,
            "rmse_mv": best_rmse,
            "shift": best_shift,
            "r_zero": r_zero,
            "snr_zero": snr_zero,
            "valid_frac": valid_frac,
        }
        if np.isfinite(best_r):
            rs_best.append(best_r)
        if np.isfinite(best_snr):
            snrs_best.append(best_snr)
        if np.isfinite(best_rmse):
            rmses_best.append(best_rmse)
        if np.isfinite(r_zero):
            rs_zero.append(r_zero)
        if np.isfinite(snr_zero):
            snrs_zero.append(snr_zero)
        if np.isfinite(best_r) and best_r > 0.5:
            recovered_count += 1

    return {
        "mean_pearson_r": float(np.mean(rs_best)) if rs_best else np.nan,
        "median_pearson_r": float(np.median(rs_best)) if rs_best else np.nan,
        "mean_snr_db": float(np.mean(snrs_best)) if snrs_best else np.nan,
        "median_snr_db": float(np.median(snrs_best)) if snrs_best else np.nan,
        "mean_rmse_mv": float(np.mean(rmses_best)) if rmses_best else np.nan,
        "mean_r_zero_shift": float(np.mean(rs_zero)) if rs_zero else np.nan,
        "mean_snr_zero_shift": float(np.mean(snrs_zero)) if snrs_zero else np.nan,
        "lead_recovery_rate": float(recovered_count / len(LEAD_NAMES)),
        "n_valid_leads": int(len(rs_best)),
        "valid_sample_fraction": float(valid_mask.mean()),
        "per_lead": per_lead,
    }


def digitize_single_image(
    wrapper: Any,
    image_path: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Run Open-ECG-Digitizer on a single paper ECG image.
    Returns:
      - signal_mv: (1000, 12) float32 in mV (0.0 where invalid/unplotted)
      - valid_mask: (1000, 12) bool (True where digitized signal is present)
      - meta: dict with layout info and XAI visual back-projection coordinates
    """
    img_tensor = load_image_tensor(image_path)
    with torch.no_grad():
        out = wrapper(img_tensor, layout_should_include_substring=None)

    canonical = out["signal"]["canonical_lines"]
    if canonical is None:
        return (
            np.zeros((1000, 12), dtype=np.float32),
            np.zeros((1000, 12), dtype=bool),
            {
                "success": False,
                "layout_name": str(out.get("layout_name", "None")),
                "layout_cost": float("nan"),
                "pixel_spacing_x_mm": float("nan"),
                "pixel_spacing_y_mm": float("nan"),
                "avg_px_per_mm": float("nan"),
                "aligned_h": 0,
                "aligned_w": 0,
                "source_points_json": "[]",
            },
        )

    # canonical is shape (12, 1000) in microvolts (uV) -> transpose to (1000, 12) and convert to mV
    arr_uv = canonical.squeeze().detach().cpu().numpy().astype(np.float32)
    if arr_uv.ndim == 1:
        arr_uv = arr_uv[None, :]
    arr_mv = (arr_uv.T) / 1000.0  # (1000, 12) in mV

    valid_mask = np.isfinite(arr_mv)
    signal_mv = np.where(valid_mask, arr_mv, 0.0).astype(np.float32)

    # Extract XAI visual back-projection geometry
    ps = out["pixel_spacing_mm"]
    px_x = float(np.asarray(ps["x"]).flat[0])
    px_y = float(np.asarray(ps["y"]).flat[0])
    avg_ppm = float(np.asarray(ps["average_pixel_per_mm"]).flat[0])
    aligned_img = out["aligned"]["image"]
    aligned_h, aligned_w = int(aligned_img.shape[2]), int(aligned_img.shape[3])
    src_pts = out["source_points"].detach().cpu().numpy().tolist()

    meta = {
        "success": True,
        "layout_name": str(out.get("layout_name", "")),
        "layout_cost": float(out["signal"].get("layout_matching_cost", float("nan"))),
        "pixel_spacing_x_mm": px_x,
        "pixel_spacing_y_mm": px_y,
        "avg_px_per_mm": avg_ppm,
        "aligned_h": aligned_h,
        "aligned_w": aligned_w,
        "source_points_json": json.dumps([[round(float(x), 2), round(float(y), 2)] for x, y in src_pts]),
    }
    return signal_mv, valid_mask, meta


def _worker_extract_signal(
    extractor: Any,
    finder: Any,
    signal_np: np.ndarray,
    projections: tuple[np.ndarray, np.ndarray],
    rng_state: np.ndarray,
) -> tuple[np.ndarray, float, float, float]:
    """CPU worker function for overlapped GPU segmentation + CPU grid/signal tracing."""
    if str(OPEN_ECG_DIR) not in sys.path:
        sys.path.insert(0, str(OPEN_ECG_DIR))
    from src.seed import image_random_stream

    with image_random_stream(torch.from_numpy(rng_state)), torch.no_grad():
        mm_x, mm_y = finder.from_projections(*projections)
        px_x = float(np.asarray(mm_x).flat[0])
        px_y = float(np.asarray(mm_y).flat[0])
        avg_ppm = float((1.0 / px_x + 1.0 / px_y) / 2.0)
        lines = extractor(torch.from_numpy(signal_np))
        return lines.numpy(), px_x, px_y, avg_ppm


def _prepare_gpu_stage(wrapper: Any, image_tensor: torch.Tensor) -> tuple[Any, ...]:
    """Run UNet segmentation, perspective alignment, and lead-name UNet on GPU/main device."""
    from src.seed import image_generator, image_random_stream

    with image_random_stream(wrapper.seed), torch.no_grad():
        _, source_points, aligned_image, signal_prob, grid_prob, text_prob = wrapper._aligned_maps(image_tensor)
        projections = wrapper.pixel_size_finder.projections(grid_prob)
        gen = image_generator()
        assert gen is not None
        rng_state = gen.get_state().numpy()
        detected = wrapper.identifier.detect_leads(text_prob)
        aligned_h, aligned_w = int(aligned_image.shape[2]), int(aligned_image.shape[3])
        src_pts = source_points.detach().cpu().numpy().tolist()
        return (
            signal_prob.squeeze().cpu().numpy(),
            projections,
            rng_state,
            detected,
            aligned_h,
            aligned_w,
            src_pts,
        )


def _finish_stage(
    wrapper: Any,
    lines_np: np.ndarray,
    px_x: float,
    px_y: float,
    avg_ppm: float,
    detected: Any,
    aligned_h: int,
    aligned_w: int,
    src_pts: list[list[float]],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Finalize layout matching and canonicalization after CPU tracing."""
    layout = wrapper.identifier.identify_lines(
        torch.from_numpy(lines_np),
        avg_ppm,
        detected,
        layout_should_include_substring=None,
    )
    layout_name, _, layout_cost = wrapper.layout_summary(layout)
    canonical = layout.get("canonical_lines")
    if canonical is None:
        return (
            np.zeros((1000, 12), dtype=np.float32),
            np.zeros((1000, 12), dtype=bool),
            {
                "success": False,
                "layout_name": str(layout_name),
                "layout_cost": float("nan"),
                "pixel_spacing_x_mm": px_x,
                "pixel_spacing_y_mm": px_y,
                "avg_px_per_mm": avg_ppm,
                "aligned_h": aligned_h,
                "aligned_w": aligned_w,
                "source_points_json": json.dumps([[round(float(x), 2), round(float(y), 2)] for x, y in src_pts]),
            },
        )
    arr_uv = canonical.squeeze().detach().cpu().numpy().astype(np.float32)
    if arr_uv.ndim == 1:
        arr_uv = arr_uv[None, :]
    arr_mv = (arr_uv.T) / 1000.0
    valid_mask = np.isfinite(arr_mv)
    signal_mv = np.where(valid_mask, arr_mv, 0.0).astype(np.float32)
    meta = {
        "success": True,
        "layout_name": str(layout_name),
        "layout_cost": float(layout_cost),
        "pixel_spacing_x_mm": px_x,
        "pixel_spacing_y_mm": px_y,
        "avg_px_per_mm": avg_ppm,
        "aligned_h": aligned_h,
        "aligned_w": aligned_w,
        "source_points_json": json.dumps([[round(float(x), 2), round(float(y), 2)] for x, y in src_pts]),
    }
    return signal_mv, valid_mask, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch digitize paper ECG images with Open-ECG-Digitizer.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--gt-signals", type=Path, default=PTBXL_SIGNAL_PATH, help="Ground-truth (N, 1000, 12) float32 mV array")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--prefix", type=str, default="digitized_all")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda:0")
    parser.add_argument("--resample-size", type=int, default=2400)
    parser.add_argument("--max-images", type=int, default=-1, help="Optional cap (e.g. 5 or 10 for smoke test).")
    parser.add_argument(
        "--conditions",
        type=str,
        default="all",
        help="Comma-separated filter: 'all', 'clean', 'degraded', or 'clean,degraded'.",
    )
    parser.add_argument(
        "--per-condition-limit",
        type=int,
        default=-1,
        help="Optional cap per condition (e.g. 5 clean + 5 degraded for balanced smoke test).",
    )
    parser.add_argument("--max-shift", type=int, default=20, help="Max +/- samples for alignment metric (20 = 0.2s).")
    parser.add_argument(
        "--signal-workers",
        type=int,
        default=0,
        help="CPU worker processes for overlapped tracing when running on GPU (0 = serial, recommended 4 on CUDA).",
    )
    parser.add_argument("--save-every", type=int, default=200, help="Checkpoint interval during large runs.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing checkpoint if present.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_parquet(args.manifest)
    if args.conditions != "all":
        allowed = [c.strip() for c in args.conditions.split(",") if c.strip()]
        manifest = manifest[manifest["condition"].isin(allowed)].copy()

    if args.per_condition_limit > 0:
        parts = []
        for cond, grp in manifest.groupby("condition", sort=True):
            parts.append(grp.head(args.per_condition_limit))
        manifest = pd.concat(parts, ignore_index=True)
    elif args.max_images > 0:
        manifest = manifest.head(args.max_images).copy()

    manifest = manifest.reset_index(drop=True)
    n_total = len(manifest)
    print(
        f"[03_digitize] Starting digitization | n={n_total} | device={args.device} | "
        f"resample_size={args.resample_size} | prefix={args.prefix}"
    )

    sig_path = args.out_dir / f"{args.prefix}_signals_100hz.npy"
    mask_path = args.out_dir / f"{args.prefix}_valid_mask.npy"
    metrics_path = args.out_dir / f"{args.prefix}_metrics.parquet"
    summary_path = args.out_dir / f"{args.prefix}_summary.json"

    signals_out = np.zeros((n_total, 1000, 12), dtype=np.float32)
    masks_out = np.zeros((n_total, 1000, 12), dtype=bool)
    done_mask = np.zeros(n_total, dtype=bool)
    rows: list[dict[str, Any] | None] = [None] * n_total

    if args.resume and sig_path.exists() and mask_path.exists() and metrics_path.exists():
        prev_df = pd.read_parquet(metrics_path)
        prev_sig = np.load(sig_path)
        prev_msk = np.load(mask_path)
        if len(prev_df) == n_total and prev_sig.shape[0] == n_total:
            signals_out[:] = prev_sig
            masks_out[:] = prev_msk
            for idx, r in prev_df.iterrows():
                if bool(r.get("processed", False)):
                    done_mask[idx] = True
                    rows[idx] = r.to_dict()
            print(f"[03_digitize] Resumed {int(done_mask.sum())}/{n_total} completed records.")

    t_load0 = time.perf_counter()
    wrapper = build_digitizer(device=args.device, target_num_samples=1000, resample_size=args.resample_size)
    print(f"[03_digitize] Model loaded in {time.perf_counter() - t_load0:.2f}s on {args.device}")

    X_gt = np.load(args.gt_signals, mmap_mode="r")

    t_run0 = time.perf_counter()
    processed_now = 0

    def record_result(
        idx: int,
        rec: pd.Series,
        sig_mv: np.ndarray,
        vmask: np.ndarray,
        meta: dict[str, Any],
        elapsed_img: float,
        err_msg: str,
    ) -> None:
        nonlocal processed_now
        signals_out[idx] = sig_mv
        masks_out[idx] = vmask
        done_mask[idx] = True

        gt_mv = np.array(X_gt[int(rec["row_idx"])], dtype=np.float32)
        m = compute_lead_metrics(gt_mv, sig_mv, vmask, max_shift=args.max_shift)

        row_dict: dict[str, Any] = {
            "manifest_idx": int(idx),
            "processed": True,
            "image_id": str(rec["image_id"]),
            "row_idx": int(rec["row_idx"]),
            "ecg_id": int(rec["ecg_id"]),
            "strat_fold": int(rec["strat_fold"]),
            "condition": str(rec["condition"]),
            "image_path": str(rec["image_path"]),
            "elapsed_s": float(elapsed_img),
            "error": err_msg,
            **meta,
            "mean_pearson_r": m["mean_pearson_r"],
            "median_pearson_r": m["median_pearson_r"],
            "mean_snr_db": m["mean_snr_db"],
            "median_snr_db": m["median_snr_db"],
            "mean_rmse_mv": m["mean_rmse_mv"],
            "mean_r_zero_shift": m["mean_r_zero_shift"],
            "mean_snr_zero_shift": m["mean_snr_zero_shift"],
            "lead_recovery_rate": m["lead_recovery_rate"],
            "n_valid_leads": m["n_valid_leads"],
            "valid_sample_fraction": m["valid_sample_fraction"],
        }
        for lname in LEAD_NAMES:
            ld = m["per_lead"][lname]
            row_dict[f"r_{lname}"] = ld["r"]
            row_dict[f"snr_{lname}"] = ld["snr_db"]
            row_dict[f"rmse_{lname}"] = ld["rmse_mv"]
            row_dict[f"shift_{lname}"] = ld["shift"]
            row_dict[f"vfrac_{lname}"] = ld["valid_frac"]

        rows[idx] = row_dict
        processed_now += 1

        if processed_now <= 10 or processed_now % 25 == 0 or idx == n_total - 1:
            avg_rate = processed_now / max(time.perf_counter() - t_run0, 1e-6)
            print(
                f"  [{idx + 1}/{n_total}] {rec['image_id']:18s} ({rec['condition']:8s}) | "
                f"layout={meta['layout_name']:7s} | r={m['mean_pearson_r']:.4f} "
                f"(r0={m['mean_r_zero_shift']:.4f}) | SNR={m['mean_snr_db']:.2f} dB "
                f"(SNR0={m['mean_snr_zero_shift']:.2f}) | rec={m['lead_recovery_rate']*100:.0f}% | "
                f"{elapsed_img:.2f}s (avg {avg_rate:.2f} img/s)"
            )

        if args.save_every > 0 and processed_now % args.save_every == 0:
            np.save(sig_path, signals_out)
            np.save(mask_path, masks_out)
            pd.DataFrame([r for r in rows if r is not None]).to_parquet(metrics_path, index=False)

    todo_indices = [i for i in range(n_total) if not done_mask[i]]

    if args.signal_workers > 0 and len(todo_indices) > 1:
        pending: deque[tuple[int, pd.Series, Future[Any], Any, int, int, list[list[float]], float]] = deque()
        with (
            ThreadPoolExecutor(max_workers=2) as reader_pool,
            ProcessPoolExecutor(max_workers=args.signal_workers) as trace_pool,
        ):
            def drain_one() -> None:
                p_idx, p_rec, p_fut, p_det, p_ah, p_aw, p_pts, p_t0 = pending.popleft()
                try:
                    lines_np, px_x, px_y, avg_ppm = p_fut.result()
                    sig_mv, vmask, meta = _finish_stage(
                        wrapper, lines_np, px_x, px_y, avg_ppm, p_det, p_ah, p_aw, p_pts
                    )
                    err_msg = ""
                except Exception as exc:
                    sig_mv = np.zeros((1000, 12), dtype=np.float32)
                    vmask = np.zeros((1000, 12), dtype=bool)
                    meta = {
                        "success": False,
                        "layout_name": "ERROR",
                        "layout_cost": float("nan"),
                        "pixel_spacing_x_mm": float("nan"),
                        "pixel_spacing_y_mm": float("nan"),
                        "avg_px_per_mm": float("nan"),
                        "aligned_h": 0,
                        "aligned_w": 0,
                        "source_points_json": "[]",
                    }
                    err_msg = str(exc)
                record_result(p_idx, p_rec, sig_mv, vmask, meta, time.perf_counter() - p_t0, err_msg)

            next_img_fut = reader_pool.submit(load_image_tensor, str(manifest.iloc[todo_indices[0]]["image_path"]))
            for k, idx in enumerate(todo_indices):
                rec = manifest.iloc[idx]
                img_fut = next_img_fut
                if k + 1 < len(todo_indices):
                    next_img_fut = reader_pool.submit(
                        load_image_tensor, str(manifest.iloc[todo_indices[k + 1]]["image_path"])
                    )
                t_img0 = time.perf_counter()
                try:
                    img_tensor = img_fut.result()
                    sig_np, proj, rng_st, det, ah, aw, spts = _prepare_gpu_stage(wrapper, img_tensor)
                    tfut = trace_pool.submit(
                        _worker_extract_signal,
                        wrapper.signal_extractor,
                        wrapper.pixel_size_finder,
                        sig_np,
                        proj,
                        rng_st,
                    )
                    pending.append((idx, rec, tfut, det, ah, aw, spts, t_img0))
                except Exception as exc:
                    record_result(
                        idx,
                        rec,
                        np.zeros((1000, 12), dtype=np.float32),
                        np.zeros((1000, 12), dtype=bool),
                        {
                            "success": False,
                            "layout_name": "ERROR",
                            "layout_cost": float("nan"),
                            "pixel_spacing_x_mm": float("nan"),
                            "pixel_spacing_y_mm": float("nan"),
                            "avg_px_per_mm": float("nan"),
                            "aligned_h": 0,
                            "aligned_w": 0,
                            "source_points_json": "[]",
                        },
                        time.perf_counter() - t_img0,
                        str(exc),
                    )
                if len(pending) >= 2 * args.signal_workers:
                    drain_one()
            while pending:
                drain_one()
    else:
        for idx in todo_indices:
            rec = manifest.iloc[idx]
            t_img0 = time.perf_counter()
            try:
                sig_mv, vmask, meta = digitize_single_image(wrapper, str(rec["image_path"]))
                err_msg = ""
            except Exception as exc:
                sig_mv = np.zeros((1000, 12), dtype=np.float32)
                vmask = np.zeros((1000, 12), dtype=bool)
                meta = {
                    "success": False,
                    "layout_name": "ERROR",
                    "layout_cost": float("nan"),
                    "pixel_spacing_x_mm": float("nan"),
                    "pixel_spacing_y_mm": float("nan"),
                    "avg_px_per_mm": float("nan"),
                    "aligned_h": 0,
                    "aligned_w": 0,
                    "source_points_json": "[]",
                }
                err_msg = str(exc)
            record_result(idx, rec, sig_mv, vmask, meta, time.perf_counter() - t_img0, err_msg)

    # Final save
    np.save(sig_path, signals_out)
    np.save(mask_path, masks_out)
    metrics_df = pd.DataFrame([r for r in rows if r is not None])
    metrics_df.to_parquet(metrics_path, index=False)

    total_elapsed = time.perf_counter() - t_run0
    sec_per_img = total_elapsed / max(processed_now, 1)

    summary: dict[str, Any] = {
        "prefix": args.prefix,
        "manifest": str(args.manifest),
        "device": args.device,
        "n_total": int(n_total),
        "total_elapsed_s": round(total_elapsed, 2),
        "sec_per_image": round(sec_per_img, 3),
        "by_condition": {},
    }

    for cond, grp in metrics_df.groupby("condition"):
        lead_r = {ln: float(grp[f"r_{ln}"].mean()) for ln in LEAD_NAMES}
        lead_snr = {ln: float(grp[f"snr_{ln}"].mean()) for ln in LEAD_NAMES}
        lead_shift = {ln: float(grp[f"shift_{ln}"].mean()) for ln in LEAD_NAMES}
        summary["by_condition"][str(cond)] = {
            "n": int(len(grp)),
            "success_rate": float(grp["success"].mean()),
            "mean_pearson_r": float(grp["mean_pearson_r"].mean()),
            "median_pearson_r": float(grp["mean_pearson_r"].median()),
            "mean_snr_db": float(grp["mean_snr_db"].mean()),
            "median_snr_db": float(grp["mean_snr_db"].median()),
            "mean_rmse_mv": float(grp["mean_rmse_mv"].mean()),
            "mean_r_zero_shift": float(grp["mean_r_zero_shift"].mean()),
            "mean_snr_zero_shift": float(grp["mean_snr_zero_shift"].mean()),
            "mean_lead_recovery_rate": float(grp["lead_recovery_rate"].mean()),
            "mean_valid_sample_fraction": float(grp["valid_sample_fraction"].mean()),
            "per_lead_mean_r": lead_r,
            "per_lead_mean_snr_db": lead_snr,
            "per_lead_mean_shift": lead_shift,
        }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n[03_digitize] === SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"[03_digitize] Saved:\n  {sig_path}\n  {mask_path}\n  {metrics_path}\n  {summary_path}")


if __name__ == "__main__":
    main()
