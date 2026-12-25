"""
09_digitization_aware_finetune.py
---------------------------------
MTIC 2027 Optimization Option 1:
  - Stage 1A: Build shared PTB-XL Folds 1-8 paper-ECG corpus (6,000 unique records:
              3,000 Clean PNG + 3,000 Degraded Mobile Photo JPG, strictly outside Git)
              and digitize a stratified 1,600-image subset (800 Clean + 800 Degraded)
              using Open-ECG-Digitizer (CODE-15% synthetic weights, 0% overlap).
  - Stage 1B: Digitization-Aware Fine-Tuning of all 6 layout3x4 (24-ch) SOTA models
              using hybrid minibatches (35% real Open-ECG-Digitizer Folds 1-8 waveforms
              + 65% calibrated digitization-artifact-augmented Folds 1-8 digital ECGs),
              selecting checkpoints strictly on PTB-XL Fold 9 Digitized Clean (N=2,146).
  - Stage 1C: Frozen Fold-9 calibration, Hybrid Layout Ensemble selection, full
              multi-benchmark evaluation (PTB-XL Fold 10 Clean/Photo/Digital + Chapman
              Zero-Shot Clean/Photo), ClassCover UQ / Calibration / AURC audit, and
              300 DPI publication figure.

Strict Compliance (MTIC/access.md):
  - 100% public data & public-data weights only.
  - Zero patient overlap between Folds 1-8, Fold 9, Fold 10, and Chapman.
  - Existing zero-shot result directories are NEVER modified.
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import importlib.util
import json
import math
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
PTBXL_DIR = Path(r"D:\farhanhamzah\ptb-xl")
PTBXL_SIG_PATH = PTBXL_DIR / "X_100hz_float32.npy"
PTBXL_META_PATH = PTBXL_DIR / "metadata_clean.parquet"

# Shared Folds 1-8 paper-ECG corpus (STRICTLY OUTSIDE GIT!)
CORPUS_DIR = PTBXL_DIR / "f1_8_paper_corpus"
CORPUS_IMG_DIR = CORPUS_DIR / "images"
CORPUS_DIG_DIR = CORPUS_DIR / "digitized"
MANIFEST_ALL6K = CORPUS_DIR / "manifest_f1_8_all6000.parquet"
MANIFEST_DIG1600 = CORPUS_DIR / "manifest_f1_8_dig1600.parquet"

# Existing read-only MTIC artifacts
EXP_DIR = Path(r"D:\farhanhamzah\static-annava\MTIC\experiments")
TRAIN_SCRIPT = EXP_DIR / "01_train_sota_ptbxl.py"
RENDER_SCRIPT = EXP_DIR / "02_render_paper_ecgs.py"
DIG_SCRIPT = EXP_DIR / "03_digitize_paper_ecgs.py"
UQ_SCRIPT = EXP_DIR / "05_mtic_uq_experiments.py"

MODEL_DIR = EXP_DIR / "models"
SOTA_DIR = EXP_DIR / "results" / "sota_digital"
DIG_PTBXL_DIR = EXP_DIR / "results" / "digitization"
E2E_DIR = EXP_DIR / "results" / "end2end"
UQ_DIR = EXP_DIR / "results" / "uq"
PTBXL_MANIFEST_PATH = EXP_DIR / "data_images" / "manifest_images.parquet"

# Existing read-only Chapman artifacts (for 100% zero-shot evaluation only!)
CHAP_DIR = Path(r"D:\farhanhamzah\chapman-shaoxing")
CHAP_META_PATH = CHAP_DIR / "chapman_metadata.parquet"
CHAP_MANIFEST_PATH = CHAP_DIR / "data_images" / "manifest_chapman_images.parquet"
CHAP_DIG_SIG_PATH = CHAP_DIR / "digitized" / "chapman_dig_signals_100hz.npy"
CHAP_DIG_MSK_PATH = CHAP_DIR / "digitized" / "chapman_dig_valid_mask.npy"
CHAP_EXT_DIR = EXP_DIR / "results" / "external_chapman"

# New output directory (keeps all existing results untouched)
OUT_DIR = EXP_DIR / "results" / "optimization_ft"
PY_EXE = Path(r"D:\farhanhamzah\static-annava\.venv\Scripts\python.exe")

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
ARCHS = [
    "se_xresnet1d",
    "se_inception1d",
    "convnext1d_bigru_attn",
    "hr_inception1d",
    "hr_xresnet1d101",
    "hr_seresnet_bigru",
]
CLIP_Z = 25.0

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


# ---------------------------------------------------------------------------
# Stage 1A: Shared Folds 1-8 Paper-ECG Corpus (Render + Digitize)
# ---------------------------------------------------------------------------

def _render_f18_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    render_mod = load_module("mtic_render_f18", RENDER_SCRIPT)
    assets = render_mod._get_worker_assets(int(task["dpi"]), True)
    row_idx = int(task["row_idx"])
    sig_mv = np.array(assets["X_mmap"][row_idx], dtype=np.float32)

    clean_bgr, geom = render_mod.render_clean_ecg(sig_mv, assets, show_dc_pulse=True)
    out_path = Path(task["image_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if task["condition"] == "clean":
        deg_params: Dict[str, Any] = {}
        cv2.imwrite(str(out_path), clean_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    else:
        rng = np.random.default_rng(seed=int(task["seed"]))
        img_deg, deg_params = render_mod.apply_mobile_photo_degradation(
            clean_bgr, rng=rng, wrinkle_paths=assets["wrinkle_paths"]
        )
        q = int(deg_params.get("jpeg_quality", 78))
        cv2.imwrite(str(out_path), img_deg, [cv2.IMWRITE_JPEG_QUALITY, q])

    h, w = clean_bgr.shape[:2]
    return {
        "image_id": task["image_id"],
        "row_idx": row_idx,
        "ecg_id": int(task["ecg_id"]),
        "patient_id": float(task["patient_id"]),
        "strat_fold": int(task["strat_fold"]),
        "condition": str(task["condition"]),
        "split_name": str(task["split_name"]),
        "is_degraded": bool(task["is_degraded"]),
        "image_path": str(out_path),
        "file_bytes": int(out_path.stat().st_size),
        "width": int(w),
        "height": int(h),
        "dpi": int(task["dpi"]),
        "NORM": int(task["NORM"]),
        "MI": int(task["MI"]),
        "STTC": int(task["STTC"]),
        "CD": int(task["CD"]),
        "HYP": int(task["HYP"]),
        "age": float(task["age"]) if pd.notna(task["age"]) else np.nan,
        "sex_label": str(task["sex_label"]),
        "degradation_params_json": json.dumps(deg_params),
        "x_sig_start_px": float(geom["x_sig_start_px"]),
        "x_sig_end_px": float(geom["x_sig_end_px"]),
    }


def stage_1a_build_corpus(n_total: int = 6000, n_dig: int = 1600, dpi: int = 180, workers: int = 4) -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    render_mod = load_module("mtic_render_f18", RENDER_SCRIPT)

    meta = pd.read_parquet(PTBXL_META_PATH)
    meta_pos = meta.copy()
    meta_pos["ecg_id"] = meta.index.astype(np.int64)
    meta_pos["row_idx"] = np.arange(len(meta_pos), dtype=np.int64)

    f18 = meta_pos[meta_pos["strat_fold"] <= 8].copy()
    f9 = meta_pos[meta_pos["strat_fold"] == 9]
    f10 = meta_pos[meta_pos["strat_fold"] == 10]
    assert len(f18) == 17084, f"Expected 17084 Folds 1-8 rows, got {len(f18)}"
    assert len(set(f18["patient_id"]) & set(f9["patient_id"])) == 0, "LEAK: F1-8 overlaps Fold 9!"
    assert len(set(f18["patient_id"]) & set(f10["patient_id"])) == 0, "LEAK: F1-8 overlaps Fold 10!"
    print(f"[1A] Verified Folds 1-8 N={len(f18)}, 0 patient overlap with Fold 9/10.", flush=True)

    # Check if manifest already exists and images exist
    need_render = True
    if MANIFEST_ALL6K.exists() and MANIFEST_DIG1600.exists():
        mf_all = pd.read_parquet(MANIFEST_ALL6K)
        mf_dig = pd.read_parquet(MANIFEST_DIG1600)
        if (
            len(mf_all) == n_total
            and len(mf_dig) == n_dig
            and (mf_all["strat_fold"] <= 8).all()
            and Path(mf_all.iloc[0]["image_path"]).exists()
            and Path(mf_all.iloc[-1]["image_path"]).exists()
        ):
            print(f"[1A] Reusing existing Folds 1-8 image corpus: {n_total} rendered, {n_dig} dig subset.", flush=True)
            need_render = False

    if need_render:
        t0 = time.perf_counter()
        n_clean = n_total // 2
        n_deg = n_total - n_clean

        sel_all_idx = render_mod.stratified_sample_indices(f18, n_samples=n_total, seed=2027)
        sel_df = f18.loc[sel_all_idx].copy()
        # Stratified 50/50 split into Clean vs Degraded unique records
        clean_idx = render_mod.stratified_sample_indices(sel_df, n_samples=n_clean, seed=2028)
        clean_set = set(clean_idx.tolist())
        clean_df = sel_df.loc[clean_idx].copy()
        deg_df = sel_df.loc[~sel_df.index.isin(clean_set)].copy()
        assert len(clean_df) == n_clean and len(deg_df) == n_deg
        assert len(set(clean_df["row_idx"]) & set(deg_df["row_idx"])) == 0

        clean_dir = CORPUS_IMG_DIR / "clean"
        deg_dir = CORPUS_IMG_DIR / "degraded"
        clean_dir.mkdir(parents=True, exist_ok=True)
        deg_dir.mkdir(parents=True, exist_ok=True)

        tasks: List[Dict[str, Any]] = []
        for r in clean_df.itertuples(index=False):
            eid = int(r.ecg_id)
            tasks.append({
                "image_id": f"f18_{eid}_clean",
                "row_idx": int(r.row_idx),
                "ecg_id": eid,
                "patient_id": float(r.patient_id),
                "strat_fold": int(r.strat_fold),
                "condition": "clean",
                "split_name": "f1_8_clean",
                "is_degraded": False,
                "image_path": str(clean_dir / f"{eid}_clean.png"),
                "dpi": dpi,
                "seed": 30000000 + eid,
                "NORM": int(r.NORM), "MI": int(r.MI), "STTC": int(r.STTC), "CD": int(r.CD), "HYP": int(r.HYP),
                "age": r.age, "sex_label": str(r.sex_label),
            })
        for r in deg_df.itertuples(index=False):
            eid = int(r.ecg_id)
            tasks.append({
                "image_id": f"f18_{eid}_degraded",
                "row_idx": int(r.row_idx),
                "ecg_id": eid,
                "patient_id": float(r.patient_id),
                "strat_fold": int(r.strat_fold),
                "condition": "degraded",
                "split_name": "f1_8_degraded",
                "is_degraded": True,
                "image_path": str(deg_dir / f"{eid}_degraded.jpg"),
                "dpi": dpi,
                "seed": 40000000 + eid,
                "NORM": int(r.NORM), "MI": int(r.MI), "STTC": int(r.STTC), "CD": int(r.CD), "HYP": int(r.HYP),
                "age": r.age, "sex_label": str(r.sex_label),
            })

        # Filter already-rendered files for resumability
        todo_tasks = [t for t in tasks if not Path(t["image_path"]).exists()]
        print(
            f"[1A] Rendering Folds 1-8 corpus: {len(tasks)} total ({n_clean} clean + {n_deg} degraded), "
            f"{len(todo_tasks)} to render with {workers} CPU workers...",
            flush=True,
        )
        # Render missing files; rebuild full metadata by checking existing ones if needed
        results_map: Dict[str, Dict[str, Any]] = {}
        if len(todo_tasks) < len(tasks) and MANIFEST_ALL6K.exists():
            prev = pd.read_parquet(MANIFEST_ALL6K)
            for row in prev.to_dict("records"):
                if Path(row["image_path"]).exists():
                    results_map[row["image_id"]] = row
            todo_tasks = [t for t in tasks if t["image_id"] not in results_map]

        if todo_tasks:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_render_f18_worker, t) for t in todo_tasks]
                done = 0
                for fut in as_completed(futs):
                    res = fut.result()
                    results_map[res["image_id"]] = res
                    done += 1
                    if done % 500 == 0 or done == len(futs):
                        print(f"  [render] {done}/{len(futs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        mf_all = pd.DataFrame([results_map[t["image_id"]] for t in tasks])
        mf_all = mf_all.sort_values(["is_degraded", "row_idx"]).reset_index(drop=True)
        mf_all.to_parquet(MANIFEST_ALL6K, index=False)

        # Build stratified 1,600 subset (800 clean + 800 degraded)
        n_dc = n_dig // 2
        n_dd = n_dig - n_dc
        mc = mf_all[mf_all["condition"] == "clean"].copy()
        md = mf_all[mf_all["condition"] == "degraded"].copy()
        dc_idx = render_mod.stratified_sample_indices(mc, n_samples=n_dc, seed=2029)
        dd_idx = render_mod.stratified_sample_indices(md, n_samples=n_dd, seed=2030)
        mf_dig = pd.concat([mc.loc[dc_idx], md.loc[dd_idx]], axis=0).reset_index(drop=True)
        mf_dig.to_parquet(MANIFEST_DIG1600, index=False)

        print(
            f"[1A] Saved manifests:\n  {MANIFEST_ALL6K} ({len(mf_all)} rows, {time.perf_counter()-t0:.1f}s)\n"
            f"  {MANIFEST_DIG1600} ({len(mf_dig)} rows: {n_dc} clean + {n_dd} degraded)",
            flush=True,
        )

    # Digitize the 1,600 Folds 1-8 subset with Open-ECG-Digitizer (--signal-workers 0)
    CORPUS_DIG_DIR.mkdir(parents=True, exist_ok=True)
    sig_out = CORPUS_DIG_DIR / "f1_8_dig1600_signals_100hz.npy"
    msk_out = CORPUS_DIG_DIR / "f1_8_dig1600_valid_mask.npy"
    met_out = CORPUS_DIG_DIR / "f1_8_dig1600_metrics.parquet"

    mf_dig = pd.read_parquet(MANIFEST_DIG1600)
    need_dig = True
    if sig_out.exists() and msk_out.exists() and met_out.exists():
        mets = pd.read_parquet(met_out)
        if len(mets) == len(mf_dig) and mets["processed"].all():
            need_dig = False
            print(f"[1A] Reusing existing digitized Folds 1-8 subset ({len(mets)} rows).", flush=True)

    if need_dig:
        print(
            f"[1A] Digitizing {len(mf_dig)} Folds 1-8 images on RTX 4060 (signal-workers=0, resample=2000)...",
            flush=True,
        )
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        cmd = [
            str(PY_EXE), "-u", str(DIG_SCRIPT),
            "--manifest", str(MANIFEST_DIG1600),
            "--gt-signals", str(PTBXL_SIG_PATH),
            "--out-dir", str(CORPUS_DIG_DIR),
            "--prefix", "f1_8_dig1600",
            "--device", "cuda:0",
            "--signal-workers", "0",
            "--resample-size", "2000",
            "--save-every", "200",
            "--resume",
        ]
        subprocess.run(cmd, check=True, env=env)

    mets = pd.read_parquet(met_out).sort_values("manifest_idx").reset_index(drop=True)
    for cond, min_snr, min_r in [("clean", 10.0, 0.96), ("degraded", 8.0, 0.92)]:
        sub = mets[mets["condition"] == cond]
        sr = float(sub["success"].mean())
        snr = float(sub["mean_snr_db"].mean())
        pr = float(sub["mean_pearson_r"].mean())
        lr = float(sub["lead_recovery_rate"].mean())
        print(
            f"[1A-QA] {cond:8s} N={len(sub)} | success={sr*100:.2f}% | r={pr:.4f} | "
            f"SNR={snr:.2f} dB | lead_rec={lr*100:.2f}%",
            flush=True,
        )
        assert sr >= 0.95, f"Quality guard failed: {cond} success_rate={sr}"
        assert snr >= min_snr, f"Quality guard failed: {cond} mean_snr_db={snr} < {min_snr}"
        assert pr >= min_r, f"Quality guard failed: {cond} mean_pearson_r={pr} < {min_r}"


# ---------------------------------------------------------------------------
# Stage 1B: Digitization-Aware Fine-Tuning (Hybrid Real + Simulated Batches)
# ---------------------------------------------------------------------------

def _make_gaussian_kernel1d(sigma: float, device: torch.device) -> torch.Tensor:
    radius = max(1, int(math.ceil(2.5 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (coords / sigma) ** 2)
    k = k / k.sum()
    return k.view(1, 1, -1)


@torch.no_grad()
def augment_simulated_dig_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    build_3x4_masks_fn,
    shift_fn,
    mixup_prob: float = 0.45,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Calibrated Open-ECG-Digitizer artifact simulator on digital Folds 1-8 ECGs:
      - Mixup-1D before masking (preserves binary validity masks)
      - Bandwidth attenuation (1D Gaussian low-pass sigma in [0.4, 1.2])
      - Per-lead micro-shift (+/- 3 samples) simulating trace alignment jitter
      - Realistic 11-15 dB white + low-frequency pink/baseline noise
      - 65% jittered 3x4+rhythm-II / 35% full10s masks with boundary erosion & partial dropout
    """
    B, C, L = x.shape
    device = x.device

    # 1. Global temporal shift before masking
    if random.random() < 0.7:
        shifts = torch.randint(-25, 26, (B,), device=device)
        x = shift_fn(x, shifts)

    # 2. Mixup-1D before masking
    if random.random() < mixup_prob:
        lam = float(np.random.beta(0.4, 0.4))
        lam = max(lam, 1.0 - lam)
        perm = torch.randperm(B, device=device)
        x = lam * x + (1.0 - lam) * x[perm]
        y = lam * y + (1.0 - lam) * y[perm]

    # 3. Digitization low-pass smoothing (Open-ECG-Digitizer rasterization bandwidth)
    if random.random() < 0.85:
        sigma = random.uniform(0.4, 1.2)
        k = _make_gaussian_kernel1d(sigma, device)
        pad = k.shape[-1] // 2
        x_flat = x.reshape(B * C, 1, L)
        x_blur = F.conv1d(F.pad(x_flat, (pad, pad), mode="replicate"), k).reshape(B, C, L)
        alpha = torch.rand(B, 1, 1, device=device) * 0.7 + 0.3
        x = alpha * x_blur + (1.0 - alpha) * x

    # 4. Per-lead micro-shift (+/- 3 samples)
    if random.random() < 0.6:
        for ch in range(C):
            sh = random.randint(-3, 3)
            if sh != 0:
                if sh > 0:
                    x[:, ch, sh:] = x[:, ch, :-sh]
                    x[:, ch, :sh] = 0.0
                else:
                    x[:, ch, :sh] = x[:, ch, -sh:]
                    x[:, ch, sh:] = 0.0

    # 5. Global & per-lead amplitude scale jitter (matching pixel-spacing error)
    g_scale = 1.0 + (torch.rand(B, 1, 1, device=device) * 0.22 - 0.11)
    l_scale = 1.0 + (torch.rand(B, C, 1, device=device) * 0.14 - 0.07)
    x = x * (g_scale * l_scale)

    # 6. Realistic digitization baseline drift + pink-ish smoothed noise + white noise
    t = torch.linspace(0.0, L / 100.0, L, device=device).view(1, 1, L)
    freq = 0.05 + torch.rand(B, C, 1, device=device) * 0.60
    phase = torch.rand(B, C, 1, device=device) * (2.0 * math.pi)
    amp = torch.rand(B, C, 1, device=device) * 0.20
    dc_j = torch.rand(B, C, 1, device=device) * 0.10 - 0.05
    x = x + amp * torch.sin(2.0 * math.pi * freq * t + phase) + dc_j

    # White + mild low-freq noise (SNR ~11-16 dB)
    w_sigma = torch.rand(B, 1, 1, device=device) * 0.10 + 0.02
    n_w = torch.randn_like(x)
    if random.random() < 0.5:
        n_smooth = F.avg_pool1d(F.pad(n_w.reshape(B * C, 1, L), (4, 4), mode="replicate"), 9, stride=1).reshape(B, C, L)
        noise = 0.6 * n_w + 0.4 * n_smooth * 2.2
    else:
        noise = n_w
    x = x + noise * w_sigma

    # 7. 3x4+rhythm-II mask (65%) vs full10s (35%) with edge jitter & partial occlusion
    mask = build_3x4_masks_fn(B, L, device)
    if random.random() < 0.55:
        m_len = random.randint(10, 50)
        m_start = torch.randint(0, L - m_len + 1, (B, 1, 1), device=device)
        pos = torch.arange(L, device=device).view(1, 1, L)
        drop = (pos >= m_start) & (pos < m_start + m_len)
        mask = mask.masked_fill(drop, 0.0)
    if random.random() < 0.18:
        drop_ch = torch.randint(0, C, (B,), device=device)
        mask[torch.arange(B, device=device), drop_ch, :] = 0.0

    x = (x * mask).clamp(-CLIP_Z, CLIP_Z)
    return torch.cat([x, mask], dim=1), y


@torch.no_grad()
def augment_real_dig_batch(
    x: torch.Tensor,
    m: torch.Tensor,
    y: torch.Tensor,
    shift_fn,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gentle mask-preserving augmentation for real Open-ECG-Digitizer Folds 1-8 waveforms."""
    B, C, L = x.shape
    device = x.device

    # Synchronized shift of signal & real validity mask (+/- 15 samples)
    shifts = torch.randint(-15, 16, (B,), device=device)
    x = shift_fn(x, shifts)
    m = shift_fn(m, shifts)

    # Mild gain & sensor jitter preserving real morphology
    g_scale = 1.0 + (torch.rand(B, 1, 1, device=device) * 0.16 - 0.08)
    l_scale = 1.0 + (torch.rand(B, C, 1, device=device) * 0.08 - 0.04)
    x = x * (g_scale * l_scale)
    if random.random() < 0.6:
        x = x + torch.randn_like(x) * (torch.rand(B, 1, 1, device=device) * 0.04)

    # Mild random partial time cutout on real mask (p=0.35)
    if random.random() < 0.35:
        m_len = random.randint(10, 35)
        m_start = torch.randint(0, L - m_len + 1, (B, 1, 1), device=device)
        pos = torch.arange(L, device=device).view(1, 1, L)
        drop = (pos >= m_start) & (pos < m_start + m_len)
        m = m.masked_fill(drop, 0.0)

    x = (x * m).clamp(-CLIP_Z, CLIP_Z)
    return torch.cat([x, m], dim=1), y


@torch.no_grad()
def predict_logits_tta_24ch(
    model: nn.Module,
    X_np: np.ndarray,
    M_np: np.ndarray,
    shift_fn,
    device: torch.device,
    batch_size: int = 256,
    use_tta: bool = True,
) -> np.ndarray:
    model.eval()
    N = X_np.shape[0]
    out = []
    use_cuda = device.type == "cuda"
    for st in range(0, N, batch_size):
        ed = min(st + batch_size, N)
        xb = torch.from_numpy(X_np[st:ed]).to(device, non_blocking=True)
        mb = torch.from_numpy(M_np[st:ed]).to(device, non_blocking=True)
        B = xb.shape[0]
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_cuda else torch.no_grad()
        with ctx:
            if use_tta:
                sm = torch.full((B,), -15, device=device, dtype=torch.long)
                sp = torch.full((B,), 15, device=device, dtype=torch.long)
                views = [
                    (torch.cat([xb, mb], dim=1), 2.0),
                    (torch.cat([shift_fn(xb, sm), shift_fn(mb, sm)], dim=1), 1.0),
                    (torch.cat([shift_fn(xb, sp), shift_fn(mb, sp)], dim=1), 1.0),
                    (torch.cat([xb * 0.95, mb], dim=1), 1.0),
                    (torch.cat([xb * 1.05, mb], dim=1), 1.0),
                ]
                lsum, wsum = 0.0, 0.0
                for x24, w in views:
                    lsum = lsum + w * model(x24).float()
                    wsum += w
                logits = lsum / wsum
            else:
                logits = model(torch.cat([xb, mb], dim=1)).float()
        out.append(logits.cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def stage_1b_finetune(epochs: int = 18, batch_size: int = 128, lr: float = 1.5e-4, force: bool = False) -> None:
    sota_mod = load_module("mtic_sota_ft", TRAIN_SCRIPT)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\n[1B] Digitization-Aware Fine-Tuning on {device} (epochs={epochs}, bs={batch_size}, lr={lr})", flush=True)

    # Load frozen Folds 1-8 normalization stats
    norm = np.load(MODEL_DIR / "norm_stats_folds1_8.npz")
    lead_mean = norm["lead_mean"].astype(np.float32)
    lead_std = norm["lead_std"].astype(np.float32)

    # Load Folds 1-8 digital signals (N=17,084)
    meta = pd.read_parquet(PTBXL_META_PATH)
    X_all_raw = np.load(PTBXL_SIG_PATH)
    f18_rows = np.where((meta["strat_fold"] <= 8).values)[0]
    X_f18_ncl = np.ascontiguousarray(np.transpose(X_all_raw[f18_rows], (0, 2, 1)), dtype=np.float32)
    X_f18_norm = sota_mod.preprocess_ecg_numpy(X_f18_ncl, lead_mean, lead_std, mask=None)
    y_f18 = meta.iloc[f18_rows][CLASSES].values.astype(np.float32)
    del X_f18_ncl

    # Load 1,600 REAL digitized Folds 1-8 waveforms
    mf_dig = pd.read_parquet(MANIFEST_DIG1600)
    assert (mf_dig["strat_fold"] <= 8).all(), "LEAK: non-Folds-1-8 row in dig1600!"
    dig_sig = np.load(CORPUS_DIG_DIR / "f1_8_dig1600_signals_100hz.npy")
    dig_msk = np.load(CORPUS_DIG_DIR / "f1_8_dig1600_valid_mask.npy")
    X_rd_ncl = np.ascontiguousarray(np.transpose(dig_sig, (0, 2, 1)), dtype=np.float32)
    M_rd_ncl = np.ascontiguousarray(np.transpose(dig_msk, (0, 2, 1)), dtype=np.float32)
    X_rd_ncl = np.where(np.isfinite(X_rd_ncl) & (M_rd_ncl > 0.5), X_rd_ncl, 0.0).astype(np.float32)
    X_rd_norm = sota_mod.preprocess_ecg_numpy(X_rd_ncl, lead_mean, lead_std, mask=M_rd_ncl)
    y_rd = mf_dig[CLASSES].values.astype(np.float32)
    rd_clean_idx = np.where(mf_dig["condition"].values == "clean")[0]
    rd_deg_idx = np.where(mf_dig["condition"].values == "degraded")[0]
    assert len(rd_clean_idx) == 800 and len(rd_deg_idx) == 800

    # Load PTB-XL Fold 9 Digitized Clean (N=2,146) STRICTLY for checkpoint selection
    mf_ptb = pd.read_parquet(PTBXL_MANIFEST_PATH)
    f9_mask = ((mf_ptb["strat_fold"] == 9) & (mf_ptb["condition"] == "clean")).values
    f9_idxs = np.where(f9_mask)[0]
    ptb_dig_sig = np.load(DIG_PTBXL_DIR / "digitized_all_signals_100hz.npy")
    ptb_dig_msk = np.load(DIG_PTBXL_DIR / "digitized_all_valid_mask.npy")
    X_f9_ncl = np.ascontiguousarray(np.transpose(ptb_dig_sig[f9_idxs], (0, 2, 1)), dtype=np.float32)
    M_f9_ncl = np.ascontiguousarray(np.transpose(ptb_dig_msk[f9_idxs], (0, 2, 1)), dtype=np.float32)
    X_f9_ncl = np.where(np.isfinite(X_f9_ncl) & (M_f9_ncl > 0.5), X_f9_ncl, 0.0).astype(np.float32)
    X_f9_norm = sota_mod.preprocess_ecg_numpy(X_f9_ncl, lead_mean, lead_std, mask=M_f9_ncl)
    y_f9 = mf_ptb.iloc[f9_idxs][CLASSES].values.astype(np.int8)
    del ptb_dig_sig, ptb_dig_msk, X_f9_ncl, X_all_raw

    # Preload tensors to GPU for blazing-fast training on RTX 4060 (~200 MB total!)
    X_f18_t = torch.from_numpy(X_f18_norm).to(device)
    y_f18_t = torch.from_numpy(y_f18).to(device)
    X_rd_t = torch.from_numpy(X_rd_norm).to(device)
    M_rd_t = torch.from_numpy(M_rd_ncl).to(device)
    y_rd_t = torch.from_numpy(y_rd).to(device)
    print(
        f"[1B] GPU preloaded: F1-8 digital={tuple(X_f18_t.shape)}, "
        f"F1-8 real_dig={tuple(X_rd_t.shape)}, Val F9_dig_clean={X_f9_norm.shape}",
        flush=True,
    )

    n_real = int(round(batch_size * 0.35))  # 45
    n_sim = batch_size - n_real             # 83
    steps_per_epoch = len(X_f18_norm) // n_sim

    for a_idx, arch in enumerate(ARCHS):
        out_ckpt = MODEL_DIR / f"ft_dig_layout3x4_{arch}.pt"
        if out_ckpt.exists() and not force:
            ck = torch.load(out_ckpt, map_location="cpu", weights_only=False)
            if "state_dict" in ck and "best_val9_dig_clean_auc" in ck:
                print(
                    f"  [SKIP] {arch:22s} already fine-tuned (F9_dig_clean={ck['best_val9_dig_clean_auc']:.4f})",
                    flush=True,
                )
                continue

        set_seed(1042 + a_idx * 17)
        base_ckpt_path = MODEL_DIR / f"layout3x4_{arch}.pt"
        base_ck = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
        model = sota_mod.build_model(arch, in_channels=24, num_classes=5).to(device)
        model.load_state_dict(base_ck["state_dict"])

        # Measure Pre-FT baseline on Fold 9 Digitized Clean (5-view TTA)
        base_logits_f9 = predict_logits_tta_24ch(
            model, X_f9_norm, M_f9_ncl, sota_mod.shift_time_batch, device, batch_size=256, use_tta=True
        )
        base_auc_f9 = float(roc_auc_score(y_f9, base_logits_f9, average="macro"))
        best_auc = base_auc_f9
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = 0
        best_is_ema = False

        ema = sota_mod.ModelEMA(model, decay=0.992)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch, eta_min=1e-6)
        criterion = nn.BCEWithLogitsLoss()

        print(f"\n  [FT {a_idx+1}/6] {arch:22s} | Pre-FT F9_dig_clean={base_auc_f9:.4f}", flush=True)
        t_arch = time.perf_counter()

        for ep in range(1, epochs + 1):
            model.train()
            perm_sim = np.random.permutation(len(X_f18_norm))
            ep_loss = 0.0

            for step in range(steps_per_epoch):
                s_idx = perm_sim[step * n_sim : (step + 1) * n_sim]
                # Balanced real digitized draw (half clean, half degraded)
                n_rc = n_real // 2
                n_rd_step = n_real - n_rc
                rc_idx = np.random.choice(rd_clean_idx, size=n_rc, replace=False)
                rd_idx = np.random.choice(rd_deg_idx, size=n_rd_step, replace=False)
                r_idx = np.concatenate([rc_idx, rd_idx])

                x_sim, y_sim = augment_simulated_dig_batch(
                    X_f18_t[s_idx], y_f18_t[s_idx],
                    sota_mod.build_random_3x4_masks_gpu, sota_mod.shift_time_batch,
                )
                x_real, y_real = augment_real_dig_batch(
                    X_rd_t[r_idx], M_rd_t[r_idx], y_rd_t[r_idx], sota_mod.shift_time_batch,
                )
                xb = torch.cat([x_sim, x_real], dim=0)
                yb = torch.cat([y_sim, y_real], dim=0)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                ema.update(model)
                ep_loss += float(loss.item())

            ep_loss /= steps_per_epoch

            # Evaluate both raw and EMA on Fold 9 Digitized Clean (fast 1-view every ep, 5-view TTA on top)
            logits_ema = predict_logits_tta_24ch(
                ema.ema, X_f9_norm, M_f9_ncl, sota_mod.shift_time_batch, device, batch_size=256, use_tta=True
            )
            auc_ema = float(roc_auc_score(y_f9, logits_ema, average="macro"))

            logits_raw = predict_logits_tta_24ch(
                model, X_f9_norm, M_f9_ncl, sota_mod.shift_time_batch, device, batch_size=256, use_tta=True
            )
            auc_raw = float(roc_auc_score(y_f9, logits_raw, average="macro"))

            tag = ""
            if auc_ema > best_auc + 1e-6:
                best_auc = auc_ema
                best_state = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
                best_epoch = ep
                best_is_ema = True
                tag = " *BEST(EMA)*"
            if auc_raw > best_auc + 1e-6:
                best_auc = auc_raw
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = ep
                best_is_ema = False
                tag = " *BEST(RAW)*"

            if ep == 1 or ep % 3 == 0 or ep == epochs or tag:
                print(
                    f"    ep {ep:02d}/{epochs} | loss={ep_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                    f"EMA={auc_ema:.4f} | RAW={auc_raw:.4f}{tag}",
                    flush=True,
                )

        payload = {
            "suite": "ft_dig_layout3x4",
            "arch": arch,
            "in_channels": 24,
            "num_classes": 5,
            "classes": CLASSES,
            "lead_mean": lead_mean,
            "lead_std": lead_std,
            "pre_ft_val9_dig_clean_auc": base_auc_f9,
            "best_val9_dig_clean_auc": best_auc,
            "best_epoch": best_epoch,
            "best_is_ema": best_is_ema,
            "train_seconds": round(time.perf_counter() - t_arch, 2),
            "state_dict": best_state,
        }
        torch.save(payload, out_ckpt)
        print(
            f"  [SAVED] {out_ckpt.name} | F9_dig_clean: {base_auc_f9:.4f} -> {best_auc:.4f} "
            f"({best_auc - base_auc_f9:+.4f}, ep={best_epoch}, ema={best_is_ema}, {time.perf_counter()-t_arch:.1f}s)",
            flush=True,
        )
        del model, ema, optimizer, scheduler
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Stage 1C: Frozen Fold-9 Calibration & Full Multi-Benchmark Evaluation
# ---------------------------------------------------------------------------

def paired_bootstrap_ci(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    cluster_ids: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if cluster_ids is not None:
        pid_to_rows: Dict[float, List[int]] = {}
        for i, pid in enumerate(cluster_ids):
            pid_to_rows.setdefault(float(pid), []).append(i)
        groups = [np.array(v, dtype=np.int64) for v in pid_to_rows.values()]
        ng = len(groups)
    else:
        groups = None
        ng = n

    aa = np.array(roc_auc_score(y_true, probs_a, average=None))
    ab = np.array(roc_auc_score(y_true, probs_b, average=None))
    diff_pt = float(np.mean(aa - ab))
    diff_cls_pt = aa - ab

    bm = np.empty(n_boot, dtype=np.float64)
    bc = np.empty((n_boot, 5), dtype=np.float64)
    for b in range(n_boot):
        if groups is not None:
            ch = rng.integers(0, ng, size=ng)
            idx = np.concatenate([groups[i] for i in ch])
        else:
            idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if np.any(yt.sum(axis=0) == 0) or np.any(yt.sum(axis=0) == len(yt)):
            bm[b] = np.nan
            bc[b] = np.nan
            continue
        ba = np.array(roc_auc_score(yt, probs_a[idx], average=None))
        bb = np.array(roc_auc_score(yt, probs_b[idx], average=None))
        bc[b] = ba - bb
        bm[b] = float(np.mean(ba - bb))

    valid = np.isfinite(bm)
    bmv = bm[valid]
    lo, hi = np.percentile(bmv, [2.5, 97.5])
    p_le = float((np.sum(bmv <= 0.0) + 1) / (len(bmv) + 1))
    p_ge = float((np.sum(bmv >= 0.0) + 1) / (len(bmv) + 1))
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    per_cls = {}
    for c, cn in enumerate(CLASSES):
        cv = bc[valid, c]
        clo, chi = np.percentile(cv, [2.5, 97.5])
        cp = float(min(1.0, 2.0 * min((np.sum(cv <= 0.0) + 1) / (len(cv) + 1), (np.sum(cv >= 0.0) + 1) / (len(cv) + 1))))
        per_cls[cn] = {"diff": float(diff_cls_pt[c]), "ci_lo": float(clo), "ci_hi": float(chi), "p_two_sided": cp}
    return {"diff_macro_auroc": diff_pt, "ci_lo": float(lo), "ci_hi": float(hi), "p_two_sided": p_two, "per_class": per_cls}


def bootstrap_point_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray,
    cluster_ids: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 2026,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if cluster_ids is not None:
        pid_to_rows: Dict[float, List[int]] = {}
        for i, pid in enumerate(cluster_ids):
            pid_to_rows.setdefault(float(pid), []).append(i)
        groups = [np.array(v, dtype=np.int64) for v in pid_to_rows.values()]
        ng = len(groups)
    else:
        groups = None
        ng = n

    aucs = np.array(roc_auc_score(y_true, probs, average=None))
    aps = np.array([average_precision_score(y_true[:, c], probs[:, c]) for c in range(5)])
    pb = (probs >= thresholds.reshape(1, -1)).astype(int)
    f1s = np.array([f1_score(y_true[:, c], pb[:, c], zero_division=0) for c in range(5)])

    bm = np.empty(n_boot, dtype=np.float64)
    bp = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        if groups is not None:
            ch = rng.integers(0, ng, size=ng)
            idx = np.concatenate([groups[i] for i in ch])
        else:
            idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if np.any(yt.sum(axis=0) == 0) or np.any(yt.sum(axis=0) == len(yt)):
            bm[b] = np.nan
            bp[b] = np.nan
            continue
        pr = probs[idx]
        bm[b] = float(np.mean(roc_auc_score(yt, pr, average=None)))
        bp[b] = float(np.mean([average_precision_score(yt[:, c], pr[:, c]) for c in range(5)]))

    bmv = bm[np.isfinite(bm)]
    bpv = bp[np.isfinite(bp)]
    return {
        "n": int(n),
        "macro_auroc": float(np.mean(aucs)),
        "ci_lo": float(np.percentile(bmv, 2.5)),
        "ci_hi": float(np.percentile(bmv, 97.5)),
        "macro_auprc": float(np.mean(aps)),
        "auprc_ci_lo": float(np.percentile(bpv, 2.5)),
        "auprc_ci_hi": float(np.percentile(bpv, 97.5)),
        "macro_f1": float(np.mean(f1s)),
        "per_class_auroc": {CLASSES[c]: float(aucs[c]) for c in range(5)},
        "per_class_auprc": {CLASSES[c]: float(aps[c]) for c in range(5)},
        "per_class_f1": {CLASSES[c]: float(f1s[c]) for c in range(5)},
    }


def compute_ece_brier(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> Dict[str, float]:
    eps = 1e-7
    pc = np.clip(probs.astype(np.float64), eps, 1.0 - eps)
    yt = y_true.astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    eces, briers, nlls = [], [], []
    for c in range(5):
        briers.append(float(np.mean((pc[:, c] - yt[:, c]) ** 2)))
        nlls.append(float(-np.mean(yt[:, c] * np.log(pc[:, c]) + (1.0 - yt[:, c]) * np.log(1.0 - pc[:, c]))))
        ece = 0.0
        for b in range(n_bins):
            m = (pc[:, c] >= edges[b]) & (pc[:, c] < edges[b + 1] if b < n_bins - 1 else pc[:, c] <= edges[b + 1])
            cnt = int(m.sum())
            if cnt > 0:
                ece += (cnt / len(pc)) * abs(float(yt[m, c].mean()) - float(pc[m, c].mean()))
        eces.append(ece)
    return {"macro_ece": float(np.mean(eces)), "macro_brier": float(np.mean(briers)), "macro_nll": float(np.mean(nlls))}


def stage_1c_evaluate() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sota_mod = load_module("mtic_sota_ft", TRAIN_SCRIPT)
    uq_mod = load_module("mtic_uq_ft", UQ_SCRIPT)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    norm = np.load(MODEL_DIR / "norm_stats_folds1_8.npz")
    lead_mean = norm["lead_mean"].astype(np.float32)
    lead_std = norm["lead_std"].astype(np.float32)

    # Load PTB-XL digitized (4,804) & metadata
    mf_ptb = pd.read_parquet(PTBXL_MANIFEST_PATH)
    ptb_dig_sig = np.load(DIG_PTBXL_DIR / "digitized_all_signals_100hz.npy")
    ptb_dig_msk = np.load(DIG_PTBXL_DIR / "digitized_all_valid_mask.npy")
    X_ptb_ncl = np.ascontiguousarray(np.transpose(ptb_dig_sig, (0, 2, 1)), dtype=np.float32)
    M_ptb_ncl = np.ascontiguousarray(np.transpose(ptb_dig_msk, (0, 2, 1)), dtype=np.float32)
    X_ptb_ncl = np.where(np.isfinite(X_ptb_ncl) & (M_ptb_ncl > 0.5), X_ptb_ncl, 0.0).astype(np.float32)
    X_ptb_norm = sota_mod.preprocess_ecg_numpy(X_ptb_ncl, lead_mean, lead_std, mask=M_ptb_ncl)
    del ptb_dig_sig, ptb_dig_msk, X_ptb_ncl

    y_ptb = mf_ptb[CLASSES].values.astype(np.int8)
    pids_ptb = mf_ptb["patient_id"].values.astype(np.float64)
    f9_m = ((mf_ptb["strat_fold"] == 9) & (mf_ptb["condition"] == "clean")).values
    f10c_m = ((mf_ptb["strat_fold"] == 10) & (mf_ptb["condition"] == "clean")).values
    f10d_m = ((mf_ptb["strat_fold"] == 10) & (mf_ptb["condition"] == "degraded")).values

    # Load PTB-XL Digital Fold 10 (N=2,158) to verify zero digital forgetting
    meta_ptb = pd.read_parquet(PTBXL_META_PATH)
    f10_rows = np.where((meta_ptb["strat_fold"] == 10).values)[0]
    X_gt_all = np.load(PTBXL_SIG_PATH)
    X_d10_raw = np.ascontiguousarray(np.transpose(X_gt_all[f10_rows], (0, 2, 1)), dtype=np.float32)
    y_d10 = meta_ptb.iloc[f10_rows][CLASSES].values.astype(np.int8)
    pids_d10 = meta_ptb.iloc[f10_rows]["patient_id"].values.astype(np.float64)
    mask_canon_3x4 = sota_mod.make_canonical_3x4_mask(1000, include_rhythm_ii=True)
    X_d10_full = sota_mod.preprocess_ecg_numpy(X_d10_raw, lead_mean, lead_std, mask=None)
    X_d10_3x4 = sota_mod.preprocess_ecg_numpy(X_d10_raw, lead_mean, lead_std, mask=mask_canon_3x4)
    M_d10_full = np.ones((len(f10_rows), 12, 1000), dtype=np.float32)
    M_d10_3x4 = np.broadcast_to(mask_canon_3x4[None, :, :], (len(f10_rows), 12, 1000)).copy().astype(np.float32)
    del X_gt_all, X_d10_raw

    # Load Chapman digitized (1,300, 100% zero-shot)
    mf_chap = pd.read_parquet(CHAP_MANIFEST_PATH)
    chap_sig = np.load(CHAP_DIG_SIG_PATH)
    chap_msk = np.load(CHAP_DIG_MSK_PATH)
    X_ch_ncl = np.ascontiguousarray(np.transpose(chap_sig, (0, 2, 1)), dtype=np.float32)
    M_ch_ncl = np.ascontiguousarray(np.transpose(chap_msk, (0, 2, 1)), dtype=np.float32)
    X_ch_ncl = np.where(np.isfinite(X_ch_ncl) & (M_ch_ncl > 0.5), X_ch_ncl, 0.0).astype(np.float32)
    X_ch_norm = sota_mod.preprocess_ecg_numpy(X_ch_ncl, lead_mean, lead_std, mask=M_ch_ncl)
    del chap_sig, chap_msk, X_ch_ncl
    y_chap = mf_chap[CLASSES].values.astype(np.int8)
    ch_c_m = (mf_chap["condition"].values == "chapman_clean")
    ch_d_m = (mf_chap["condition"].values == "chapman_degraded")

    # Load Pre-FT PTB-XL logits from existing read-only end2end_predictions.npz
    e2e_npz = np.load(E2E_DIR / "end2end_predictions.npz", allow_pickle=True)
    pre_ptb_l34_logits = e2e_npz["layout3x4_member_logits"].astype(np.float32)  # (4804, 6, 5)
    pre_ptb_f10_eq_probs = e2e_npz["full10s_eq_probs"].astype(np.float32)
    pre_ptb_l34_opt_probs = e2e_npz["layout3x4_opt_probs"].astype(np.float32)
    pre_ptb_digital_dual12_probs = e2e_npz["digital_dual12_probs"].astype(np.float32)
    w_pre_l34_opt = e2e_npz["w_layout3x4_opt"].astype(np.float64)

    # Run all 6 Pre-FT layout3x4 on Chapman (for exact Hybrid ensemble!) + all 6 FT on EVERYTHING
    pre_chap_l34_logits = np.zeros((len(mf_chap), len(ARCHS), 5), dtype=np.float32)
    ft_ptb_logits = np.zeros((len(mf_ptb), len(ARCHS), 5), dtype=np.float32)
    ft_chap_logits = np.zeros((len(mf_chap), len(ARCHS), 5), dtype=np.float32)
    ft_d10_full_logits = np.zeros((len(f10_rows), len(ARCHS), 5), dtype=np.float32)
    ft_d10_3x4_logits = np.zeros((len(f10_rows), len(ARCHS), 5), dtype=np.float32)
    pre_d10_3x4_logits = np.zeros((len(f10_rows), len(ARCHS), 5), dtype=np.float32)

    print("\n[1C] Running inference for 6 Pre-FT + 6 Digitization-Aware FT models...", flush=True)
    for a_idx, arch in enumerate(ARCHS):
        # Pre-FT
        ck_pre = torch.load(MODEL_DIR / f"layout3x4_{arch}.pt", map_location="cpu", weights_only=False)
        m_pre = sota_mod.build_model(arch, in_channels=24, num_classes=5).to(device)
        m_pre.load_state_dict(ck_pre["state_dict"])
        pre_chap_l34_logits[:, a_idx, :] = predict_logits_tta_24ch(m_pre, X_ch_norm, M_ch_ncl, sota_mod.shift_time_batch, device)
        pre_d10_3x4_logits[:, a_idx, :] = predict_logits_tta_24ch(m_pre, X_d10_3x4, M_d10_3x4, sota_mod.shift_time_batch, device)
        del m_pre

        # Post-FT
        ck_ft = torch.load(MODEL_DIR / f"ft_dig_layout3x4_{arch}.pt", map_location="cpu", weights_only=False)
        m_ft = sota_mod.build_model(arch, in_channels=24, num_classes=5).to(device)
        m_ft.load_state_dict(ck_ft["state_dict"])
        ft_ptb_logits[:, a_idx, :] = predict_logits_tta_24ch(m_ft, X_ptb_norm, M_ptb_ncl, sota_mod.shift_time_batch, device)
        ft_chap_logits[:, a_idx, :] = predict_logits_tta_24ch(m_ft, X_ch_norm, M_ch_ncl, sota_mod.shift_time_batch, device)
        ft_d10_full_logits[:, a_idx, :] = predict_logits_tta_24ch(m_ft, X_d10_full, M_d10_full, sota_mod.shift_time_batch, device)
        ft_d10_3x4_logits[:, a_idx, :] = predict_logits_tta_24ch(m_ft, X_d10_3x4, M_d10_3x4, sota_mod.shift_time_batch, device)
        del m_ft
        torch.cuda.empty_cache()

        print(
            f"  [{arch:22s}] F10c: {roc_auc_score(y_ptb[f10c_m], pre_ptb_l34_logits[f10c_m, a_idx], average='macro'):.4f}->"
            f"{roc_auc_score(y_ptb[f10c_m], ft_ptb_logits[f10c_m, a_idx], average='macro'):.4f} | "
            f"F10d: {roc_auc_score(y_ptb[f10d_m], pre_ptb_l34_logits[f10d_m, a_idx], average='macro'):.4f}->"
            f"{roc_auc_score(y_ptb[f10d_m], ft_ptb_logits[f10d_m, a_idx], average='macro'):.4f} | "
            f"ChapC: {roc_auc_score(y_chap[ch_c_m], pre_chap_l34_logits[ch_c_m, a_idx], average='macro'):.4f}->"
            f"{roc_auc_score(y_chap[ch_c_m], ft_chap_logits[ch_c_m, a_idx], average='macro'):.4f}",
            flush=True,
        )

    # Fit ensemble weights, hybrid alpha, temperatures, F1 & ClassCover thresholds STRICTLY on Fold 9 Digitized Clean!
    w_ft_opt = sota_mod.optimize_ensemble_weights_fold9(
        [ft_ptb_logits[f9_m, i, :] for i in range(len(ARCHS))], y_ptb[f9_m], seed=42
    )
    ft_ptb_eq_l = ft_ptb_logits.mean(axis=1)
    ft_ptb_opt_l = np.tensordot(ft_ptb_logits, w_ft_opt, axes=([1], [0]))
    ft_chap_eq_l = ft_chap_logits.mean(axis=1)
    ft_chap_opt_l = np.tensordot(ft_chap_logits, w_ft_opt, axes=([1], [0]))
    ft_d10_full_opt_l = np.tensordot(ft_d10_full_logits, w_ft_opt, axes=([1], [0]))
    ft_d10_3x4_opt_l = np.tensordot(ft_d10_3x4_logits, w_ft_opt, axes=([1], [0]))

    pre_ptb_opt_l = np.tensordot(pre_ptb_l34_logits, w_pre_l34_opt, axes=([1], [0]))
    pre_chap_opt_l = np.tensordot(pre_chap_l34_logits, w_pre_l34_opt, axes=([1], [0]))
    pre_d10_3x4_opt_l = np.tensordot(pre_d10_3x4_logits, w_pre_l34_opt, axes=([1], [0]))

    # Choose hybrid blend alpha strictly on PTB-XL Fold 9 Digitized Clean Macro AUROC
    best_alpha = 1.0
    best_f9_hyb = -1.0
    alpha_scores = {}
    for alpha in [0.0, 0.35, 0.5, 0.65, 0.8, 1.0]:
        bl = alpha * ft_ptb_opt_l[f9_m] + (1.0 - alpha) * pre_ptb_opt_l[f9_m]
        auc = float(roc_auc_score(y_ptb[f9_m], bl, average="macro"))
        alpha_scores[str(alpha)] = auc
        if auc > best_f9_hyb:
            best_f9_hyb = auc
            best_alpha = alpha
    print(f"\n[1C] Fold-9 hybrid alpha selection: {alpha_scores} -> selected alpha={best_alpha}", flush=True)

    hyb_ptb_l = best_alpha * ft_ptb_opt_l + (1.0 - best_alpha) * pre_ptb_opt_l
    hyb_chap_l = best_alpha * ft_chap_opt_l + (1.0 - best_alpha) * pre_chap_opt_l
    hyb_d10_3x4_l = best_alpha * ft_d10_3x4_opt_l + (1.0 - best_alpha) * pre_d10_3x4_opt_l

    def cal_f9(ptb_l: np.ndarray, chap_l: np.ndarray):
        temps = sota_mod.fit_per_class_temperature(ptb_l[f9_m], y_ptb[f9_m])
        p_ptb = sigmoid_np(ptb_l / temps.reshape(1, -1)).astype(np.float32)
        p_chap = sigmoid_np(chap_l / temps.reshape(1, -1)).astype(np.float32)
        ths_f1 = sota_mod.fit_f1_thresholds(p_ptb[f9_m], y_ptb[f9_m])
        ths_cc90 = uq_mod.fit_classcover_thresholds(p_ptb[f9_m], y_ptb[f9_m], 0.90, mode="split")
        ths_pac90 = uq_mod.fit_classcover_thresholds(p_ptb[f9_m], y_ptb[f9_m], 0.90, mode="pac_beta", delta=0.05)
        return p_ptb, p_chap, temps, ths_f1, ths_cc90, ths_pac90

    pre_p_ptb, pre_p_chap, pre_temps, pre_f1, pre_cc90, pre_pac90 = cal_f9(pre_ptb_opt_l, pre_chap_opt_l)
    ft_eq_p_ptb, ft_eq_p_chap, ft_eq_temps, ft_eq_f1, ft_eq_cc90, ft_eq_pac90 = cal_f9(ft_ptb_eq_l, ft_chap_eq_l)
    ft_p_ptb, ft_p_chap, ft_temps, ft_f1, ft_cc90, ft_pac90 = cal_f9(ft_ptb_opt_l, ft_chap_opt_l)
    hyb_p_ptb, hyb_p_chap, hyb_temps, hyb_f1, hyb_cc90, hyb_pac90 = cal_f9(hyb_ptb_l, hyb_chap_l)

    # Individual FT member temps for epistemic std
    ft_member_temps = np.zeros((len(ARCHS), 5), dtype=np.float32)
    ft_member_p_ptb = np.zeros_like(ft_ptb_logits)
    for a_idx in range(len(ARCHS)):
        t_a = sota_mod.fit_per_class_temperature(ft_ptb_logits[f9_m, a_idx], y_ptb[f9_m])
        ft_member_temps[a_idx] = t_a
        ft_member_p_ptb[:, a_idx, :] = sigmoid_np(ft_ptb_logits[:, a_idx, :] / t_a.reshape(1, -1))

    # Full benchmark table
    bench_rows: List[Dict[str, Any]] = []
    def eval_and_log(bench: str, model_name: str, yt: np.ndarray, pr: np.ndarray, th_f1: np.ndarray, th_cc: np.ndarray, th_pac: np.ndarray, pids=None, n_boot=1000):
        m = bootstrap_point_ci(yt, pr, th_f1, cluster_ids=pids, n_boot=n_boot, seed=2026)
        cal = compute_ece_brier(yt, pr)
        cc = uq_mod.evaluate_prediction_sets(yt, pr, th_cc)
        pac = uq_mod.evaluate_prediction_sets(yt, pr, th_pac)
        row = {
            "benchmark": bench, "model": model_name, "n": m["n"],
            "macro_auroc": round(m["macro_auroc"], 4), "ci_lo": round(m["ci_lo"], 4), "ci_hi": round(m["ci_hi"], 4),
            "macro_auprc": round(m["macro_auprc"], 4), "macro_f1": round(m["macro_f1"], 4),
            "macro_ece": round(cal["macro_ece"], 4), "macro_brier": round(cal["macro_brier"], 4),
            "cc90_macro_cov": round(cc["macro_coverage"], 4), "cc90_min_cov": round(cc["min_class_coverage"], 4), "cc90_avg_set": round(cc["avg_set_size"], 3),
            "pac90_macro_cov": round(pac["macro_coverage"], 4), "pac90_min_cov": round(pac["min_class_coverage"], 4), "pac90_avg_set": round(pac["avg_set_size"], 3),
            **{f"auroc_{c}": round(m["per_class_auroc"][c], 4) for c in CLASSES},
        }
        bench_rows.append(row)
        print(
            f"  [{bench:18s} | {model_name:22s}] AUROC={m['macro_auroc']:.4f} [{m['ci_lo']:.4f}-{m['ci_hi']:.4f}] | "
            f"AUPRC={m['macro_auprc']:.4f} | F1={m['macro_f1']:.4f} | ECE={cal['macro_ece']:.4f} | "
            f"PAC90={pac['macro_coverage']*100:.1f}% (|G|={pac['avg_set_size']:.2f})",
            flush=True,
        )

    print("\n=== OPTION 1: DIGITIZATION-AWARE FINE-TUNING BENCHMARK ===")
    benchmarks = [
        ("ptbxl_f10_clean", y_ptb[f10c_m], pids_ptb[f10c_m], f10c_m, "ptb"),
        ("ptbxl_f10_degraded", y_ptb[f10d_m], pids_ptb[f10d_m], f10d_m, "ptb"),
        ("chapman_clean", y_chap[ch_c_m], None, ch_c_m, "chap"),
        ("chapman_degraded", y_chap[ch_d_m], None, ch_d_m, "chap"),
    ]
    for bname, yt, pids, mask, src in benchmarks:
        if src == "ptb":
            eval_and_log(bname, "pre_ft_layout3x4_opt", yt, pre_p_ptb[mask], pre_f1, pre_cc90, pre_pac90, pids)
            eval_and_log(bname, "ft_dig_layout3x4_eq", yt, ft_eq_p_ptb[mask], ft_eq_f1, ft_eq_cc90, ft_eq_pac90, pids)
            eval_and_log(bname, "ft_dig_layout3x4_opt", yt, ft_p_ptb[mask], ft_f1, ft_cc90, ft_pac90, pids)
            eval_and_log(bname, "hybrid_layout3x4", yt, hyb_p_ptb[mask], hyb_f1, hyb_cc90, hyb_pac90, pids)
        else:
            eval_and_log(bname, "pre_ft_layout3x4_opt", yt, pre_p_chap[mask], pre_f1, pre_cc90, pre_pac90, pids)
            eval_and_log(bname, "ft_dig_layout3x4_eq", yt, ft_eq_p_chap[mask], ft_eq_f1, ft_eq_cc90, ft_eq_pac90, pids)
            eval_and_log(bname, "ft_dig_layout3x4_opt", yt, ft_p_chap[mask], ft_f1, ft_cc90, ft_pac90, pids)
            eval_and_log(bname, "hybrid_layout3x4", yt, hyb_p_chap[mask], hyb_f1, hyb_cc90, hyb_pac90, pids)

    # Check Digital Fold 10 retention (zero forgetting check!)
    p_d10_pre_3x4 = sigmoid_np(pre_d10_3x4_opt_l)
    p_d10_ft_3x4 = sigmoid_np(ft_d10_3x4_opt_l)
    p_d10_hyb_3x4 = sigmoid_np(hyb_d10_3x4_l)
    p_d10_ft_full = sigmoid_np(ft_d10_full_opt_l)
    print("\n=== DIGITAL FOLD 10 RETENTION CHECK (ZERO FORGETTING) ===")
    d10_check = {
        "pre_ft_digital_masked3x4_auroc": float(roc_auc_score(y_d10, p_d10_pre_3x4, average="macro")),
        "ft_dig_digital_masked3x4_auroc": float(roc_auc_score(y_d10, p_d10_ft_3x4, average="macro")),
        "hybrid_digital_masked3x4_auroc": float(roc_auc_score(y_d10, p_d10_hyb_3x4, average="macro")),
        "ft_dig_digital_full10s_auroc": float(roc_auc_score(y_d10, p_d10_ft_full, average="macro")),
    }
    for k, v in d10_check.items():
        print(f"  {k:36s}: {v:.4f}")

    # Paired bootstrap tests (2,000x): FT & Hybrid vs Pre-FT across all 4 benchmarks
    paired_tests = {
        "ptbxl_f10_clean_ft_vs_pre": paired_bootstrap_ci(y_ptb[f10c_m], ft_p_ptb[f10c_m], pre_p_ptb[f10c_m], pids_ptb[f10c_m]),
        "ptbxl_f10_clean_hyb_vs_pre": paired_bootstrap_ci(y_ptb[f10c_m], hyb_p_ptb[f10c_m], pre_p_ptb[f10c_m], pids_ptb[f10c_m]),
        "ptbxl_f10_clean_hyb_vs_naive": paired_bootstrap_ci(y_ptb[f10c_m], hyb_p_ptb[f10c_m], pre_ptb_f10_eq_probs[f10c_m], pids_ptb[f10c_m]),
        "ptbxl_f10_clean_hyb_vs_oracle": paired_bootstrap_ci(y_ptb[f10c_m], hyb_p_ptb[f10c_m], pre_ptb_digital_dual12_probs[f10c_m], pids_ptb[f10c_m]),
        "ptbxl_f10_deg_ft_vs_pre": paired_bootstrap_ci(y_ptb[f10d_m], ft_p_ptb[f10d_m], pre_p_ptb[f10d_m], pids_ptb[f10d_m]),
        "ptbxl_f10_deg_hyb_vs_pre": paired_bootstrap_ci(y_ptb[f10d_m], hyb_p_ptb[f10d_m], pre_p_ptb[f10d_m], pids_ptb[f10d_m]),
        "ptbxl_f10_deg_hyb_vs_oracle": paired_bootstrap_ci(y_ptb[f10d_m], hyb_p_ptb[f10d_m], pre_ptb_digital_dual12_probs[f10d_m], pids_ptb[f10d_m]),
        "chapman_clean_ft_vs_pre": paired_bootstrap_ci(y_chap[ch_c_m], ft_p_chap[ch_c_m], pre_p_chap[ch_c_m], None),
        "chapman_clean_hyb_vs_pre": paired_bootstrap_ci(y_chap[ch_c_m], hyb_p_chap[ch_c_m], pre_p_chap[ch_c_m], None),
        "chapman_deg_ft_vs_pre": paired_bootstrap_ci(y_chap[ch_d_m], ft_p_chap[ch_d_m], pre_p_chap[ch_d_m], None),
        "chapman_deg_hyb_vs_pre": paired_bootstrap_ci(y_chap[ch_d_m], hyb_p_chap[ch_d_m], pre_p_chap[ch_d_m], None),
    }
    print("\n=== PAIRED BOOTSTRAP TESTS (2,000x) ===")
    for k, v in paired_tests.items():
        print(f"  {k:34s}: diff={v['diff_macro_auroc']:+.4f} [{v['ci_lo']:+.4f}, {v['ci_hi']:+.4f}] p={v['p_two_sided']:.4g}")

    # Selective abstention AURC comparison (Pre-FT vs Best FT/Hybrid)
    dig_mets_ptb = pd.read_parquet(DIG_PTBXL_DIR / "digitized_all_metrics.parquet").sort_values("manifest_idx").reset_index(drop=True)
    cov_grid = np.linspace(1.0, 0.60, 41)
    def aurc_hamming(yt, pr, thr, unc):
        r = uq_mod.selective_prediction_curve(yt, pr, thr, unc, cov_grid)
        return float(r["aurc_hamming"])

    u_ent_pre = (-(np.clip(pre_p_ptb, 1e-7, 1 - 1e-7) * np.log(np.clip(pre_p_ptb, 1e-7, 1 - 1e-7)) + (1 - np.clip(pre_p_ptb, 1e-7, 1 - 1e-7)) * np.log(1 - np.clip(pre_p_ptb, 1e-7, 1 - 1e-7)))).mean(axis=1)
    u_ent_ft = (-(np.clip(ft_p_ptb, 1e-7, 1 - 1e-7) * np.log(np.clip(ft_p_ptb, 1e-7, 1 - 1e-7)) + (1 - np.clip(ft_p_ptb, 1e-7, 1 - 1e-7)) * np.log(1 - np.clip(ft_p_ptb, 1e-7, 1 - 1e-7)))).mean(axis=1)
    u_ent_hyb = (-(np.clip(hyb_p_ptb, 1e-7, 1 - 1e-7) * np.log(np.clip(hyb_p_ptb, 1e-7, 1 - 1e-7)) + (1 - np.clip(hyb_p_ptb, 1e-7, 1 - 1e-7)) * np.log(1 - np.clip(hyb_p_ptb, 1e-7, 1 - 1e-7)))).mean(axis=1)
    aurc_summary = {
        "ptbxl_f10_clean_entropy_aurc_pre": aurc_hamming(y_ptb[f10c_m], pre_p_ptb[f10c_m], pre_f1, u_ent_pre[f10c_m]),
        "ptbxl_f10_clean_entropy_aurc_ft": aurc_hamming(y_ptb[f10c_m], ft_p_ptb[f10c_m], ft_f1, u_ent_ft[f10c_m]),
        "ptbxl_f10_clean_entropy_aurc_hyb": aurc_hamming(y_ptb[f10c_m], hyb_p_ptb[f10c_m], hyb_f1, u_ent_hyb[f10c_m]),
        "ptbxl_f10_deg_entropy_aurc_pre": aurc_hamming(y_ptb[f10d_m], pre_p_ptb[f10d_m], pre_f1, u_ent_pre[f10d_m]),
        "ptbxl_f10_deg_entropy_aurc_ft": aurc_hamming(y_ptb[f10d_m], ft_p_ptb[f10d_m], ft_f1, u_ent_ft[f10d_m]),
        "ptbxl_f10_deg_entropy_aurc_hyb": aurc_hamming(y_ptb[f10d_m], hyb_p_ptb[f10d_m], hyb_f1, u_ent_hyb[f10d_m]),
    }

    # Save compact predictions NPZ for Step 2 & Step 3 reuse
    np.savez_compressed(
        OUT_DIR / "opt1_ft_predictions.npz",
        classes=np.array(CLASSES),
        archs=np.array(ARCHS),
        w_ft_opt=w_ft_opt.astype(np.float32),
        w_pre_l34_opt=w_pre_l34_opt.astype(np.float32),
        best_hybrid_alpha=np.float32(best_alpha),
        ft_ptb_member_logits=ft_ptb_logits,
        ft_chap_member_logits=ft_chap_logits,
        pre_chap_member_logits=pre_chap_l34_logits,
        ft_ptb_opt_logits=ft_ptb_opt_l,
        ft_chap_opt_logits=ft_chap_opt_l,
        hyb_ptb_logits=hyb_ptb_l,
        hyb_chap_logits=hyb_chap_l,
        pre_chap_opt_logits=pre_chap_opt_l,
        ft_ptb_opt_probs=ft_p_ptb,
        ft_chap_opt_probs=ft_p_chap,
        hyb_ptb_probs=hyb_p_ptb,
        hyb_chap_probs=hyb_p_chap,
        pre_chap_opt_probs=pre_p_chap,
        ft_temps=ft_temps,
        hyb_temps=hyb_temps,
        pre_temps=pre_temps,
        ft_f1_ths=ft_f1,
        hyb_f1_ths=hyb_f1,
        ft_cc90_ths=ft_cc90,
        ft_pac90_ths=ft_pac90,
        hyb_cc90_ths=hyb_cc90,
        hyb_pac90_ths=hyb_pac90,
    )

    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(OUT_DIR / "opt1_dig_finetune_benchmark.csv", index=False)

    # Determine which layout ensemble won on Fold 9 Digitized Clean
    winner_name = "ft_dig_layout3x4_opt" if best_alpha == 1.0 else ("pre_ft_layout3x4_opt" if best_alpha == 0.0 else "hybrid_layout3x4")
    summary = {
        "best_hybrid_alpha": float(best_alpha),
        "fold9_alpha_selection": alpha_scores,
        "fold9_winner": winner_name,
        "weights_ft_opt": {a: float(w) for a, w in zip(ARCHS, w_ft_opt)},
        "digital_fold10_retention": d10_check,
        "aurc_comparison": aurc_summary,
        "paired_bootstrap_tests": paired_tests,
        "benchmark_rows": bench_rows,
    }
    (OUT_DIR / "opt1_dig_finetune_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 300 DPI Publication Figure
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    # Panel A: Macro AUROC across 4 benchmarks
    ax = axes[0]
    b_labels = ["PTB-XL F10\nClean Scan\n(N=2,158)", "PTB-XL F10\nMobile Photo\n(N=500)", "Chapman\nClean Scan*\n(N=1,000)", "Chapman\nMobile Photo*\n(N=300)"]
    b_keys = ["ptbxl_f10_clean", "ptbxl_f10_degraded", "chapman_clean", "chapman_degraded"]
    x = np.arange(len(b_keys))
    w = 0.25
    m_styles = [
        ("pre_ft_layout3x4_opt", "Pre-FT Layout3x4 (6-m)", "#64748B"),
        ("ft_dig_layout3x4_opt", "Dig-Aware FT (6-m)", "#0D9488"),
        ("hybrid_layout3x4", f"Hybrid (α={best_alpha:.2f})", "#1B365D"),
    ]
    for i, (mkey, mlab, col) in enumerate(m_styles):
        vals = [df_bench[(df_bench["benchmark"] == bk) & (df_bench["model"] == mkey)]["macro_auroc"].values[0] for bk in b_keys]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, label=mlab, edgecolor="white", linewidth=0.8)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.0025, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(b_labels, fontsize=8.5)
    ax.set_ylim(0.84, 0.968)
    ax.set_ylabel("Macro AUROC")
    ax.set_title("(a) End-to-End Macro AUROC (*Zero-Shot)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: Per-Class ΔAUROC (Hybrid vs Pre-FT)
    ax = axes[1]
    xc = np.arange(len(CLASSES))
    wb = 0.20
    d_colors = ["#2563EB", "#D97706", "#0D9488", "#7C3AED"]
    d_labels = ["PTB-XL Clean", "PTB-XL Photo", "Chapman Clean", "Chapman Photo"]
    for i, (bk, dl, col) in enumerate(zip(b_keys, d_labels, d_colors)):
        r_hyb = df_bench[(df_bench["benchmark"] == bk) & (df_bench["model"] == "hybrid_layout3x4")].iloc[0]
        r_pre = df_bench[(df_bench["benchmark"] == bk) & (df_bench["model"] == "pre_ft_layout3x4_opt")].iloc[0]
        deltas = [(r_hyb[f"auroc_{c}"] - r_pre[f"auroc_{c}"]) * 100.0 for c in CLASSES]
        ax.bar(xc + (i - 1.5) * wb, deltas, width=wb, color=col, label=dl, edgecolor="white", linewidth=0.5)
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(CLASSES, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Δ AUROC (Percentage Points)")
    ax.set_title("(b) Per-Class Gain: Hybrid vs Pre-FT")
    ax.legend(fontsize=7.8, loc="best")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: ECE & Digital Retention Check
    ax = axes[2]
    e_labels = ["PTB-XL\nClean", "PTB-XL\nPhoto", "Chapman\nClean*", "Chapman\nPhoto*"]
    xe = np.arange(len(e_labels))
    for i, (mkey, mlab, col) in enumerate(m_styles):
        eces = [df_bench[(df_bench["benchmark"] == bk) & (df_bench["model"] == mkey)]["macro_ece"].values[0] for bk in b_keys]
        bars = ax.bar(xe + (i - 1) * w, eces, width=w, color=col, label=mlab, edgecolor="white", linewidth=0.8)
        for bar, v in zip(bars, eces):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.001, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax.set_xticks(xe)
    ax.set_xticklabels(e_labels, fontsize=8.8)
    ax.set_ylabel("Macro ECE (Lower is Better)")
    ax.set_title("(c) Probability Calibration (ECE)")
    ax.set_ylim(0, max(df_bench["macro_ece"].max() * 1.38, 0.08))
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    fig.suptitle(
        "Option 1: Digitization-Aware Fine-Tuning (PTB-XL Folds 1–8 Real + Simulated Artifacts)",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig_path = OUT_DIR / "fig_opt1_dig_finetune_gains.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[1C] DONE! Saved results & figure: {fig_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "render", "finetune", "eval"], default="all")
    parser.add_argument("--n-total", type=int, default=6000)
    parser.add_argument("--n-dig", type=int, default=1600)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--force-ft", action="store_true")
    args = parser.parse_args()

    if args.stage in ("all", "render"):
        stage_1a_build_corpus(n_total=args.n_total, n_dig=args.n_dig, workers=args.workers)
    if args.stage in ("all", "finetune"):
        stage_1b_finetune(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, force=args.force_ft)
    if args.stage in ("all", "eval"):
        stage_1c_evaluate()


if __name__ == "__main__":
    main()
