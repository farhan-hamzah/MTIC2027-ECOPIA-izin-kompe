"""
04_mtic_end2end_inference.py
----------------------------
MTIC Stage 2: End-to-End Paper ECG -> Open-ECG-Digitizer -> 12-Model SOTA Inference.

Strict Compliance (MTIC/access.md):
- Uses ONLY public PTB-XL Folds 1-8 trained models (6 full10s + 6 layout3x4),
  Folds 1-8 normalization stats, and Open-ECG-Digitizer (CODE-15% weights).
- Temperatures, thresholds, and ensemble weights are strictly fitted on Fold 9
  (NEVER Fold 10).
- Evaluates on Fold 10 Clean Scans (N=2,158) and Fold 10 Degraded Mobile Photos
  (N=500) with 1,000x patient-clustered bootstrap 95% CIs and paired bootstrap
  significance tests.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
EXP_DIR = Path(r"D:\farhanhamzah\static-annava\MTIC\experiments")
TRAIN_SCRIPT = EXP_DIR / "01_train_sota_ptbxl.py"
MODEL_DIR = EXP_DIR / "models"
SOTA_DIR = EXP_DIR / "results" / "sota_digital"
DIG_DIR = EXP_DIR / "results" / "digitization"
OUT_DIR = EXP_DIR / "results" / "end2end"

MANIFEST_PATH = EXP_DIR / "data_images" / "manifest_images.parquet"
PTBXL_META_PATH = Path(r"D:\farhanhamzah\ptb-xl\metadata_clean.parquet")

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
ARCHS = [
    "se_xresnet1d",
    "se_inception1d",
    "convnext1d_bigru_attn",
    "hr_inception1d",
    "hr_xresnet1d101",
    "hr_seresnet_bigru",
]


def load_train_module():
    spec = importlib.util.spec_from_file_location("mtic_sota", str(TRAIN_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mtic_sota"] = mod
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def predict_logits_per_sample_mask(
    model: nn.Module,
    X_np: np.ndarray,
    mask_np_3d: np.ndarray,
    suite: str,
    shift_fn,
    device: torch.device,
    batch_size: int = 256,
    use_tta: bool = True,
) -> np.ndarray:
    """
    Run inference on digitized signals X_np (N, 12, 1000) using REAL per-sample
    validity masks mask_np_3d (N, 12, 1000) float32 in {0.0, 1.0}.
    - full10s (12-ch): exact masked3x4 inference protocol (direct 10s pass).
    - layout3x4 (24-ch): 5-view shift + scale TTA shifting signal & mask identically.
    """
    model.eval()
    N = X_np.shape[0]
    all_logits = []
    use_cuda = device.type == "cuda"

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        xb = torch.from_numpy(X_np[start:end]).to(device, non_blocking=True)
        mb = torch.from_numpy(mask_np_3d[start:end]).to(device, non_blocking=True)
        B = xb.shape[0]

        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_cuda else torch.no_grad()
        with ctx:
            if suite == "full10s":
                logits = model(xb).float()
            else:
                if use_tta:
                    shifts_minus = torch.full((B,), -15, device=device, dtype=torch.long)
                    shifts_plus = torch.full((B,), 15, device=device, dtype=torch.long)
                    views = [
                        (torch.cat([xb, mb], dim=1), 2.0),
                        (torch.cat([shift_fn(xb, shifts_minus), shift_fn(mb, shifts_minus)], dim=1), 1.0),
                        (torch.cat([shift_fn(xb, shifts_plus), shift_fn(mb, shifts_plus)], dim=1), 1.0),
                        (torch.cat([xb * 0.95, mb], dim=1), 1.0),
                        (torch.cat([xb * 1.05, mb], dim=1), 1.0),
                    ]
                    logit_sum = 0.0
                    w_sum = 0.0
                    for x24, w in views:
                        logit_sum = logit_sum + w * model(x24).float()
                        w_sum += w
                    logits = logit_sum / w_sum
                else:
                    logits = model(torch.cat([xb, mb], dim=1)).float()

        all_logits.append(logits.cpu().numpy())

    return np.concatenate(all_logits, axis=0).astype(np.float32)


def paired_patient_bootstrap(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    patient_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Paired patient-clustered bootstrap test comparing Model A vs Model B
    (diff = A - B) on Macro AUROC and per-class AUROC.
    Returns diff point estimate, 95% CI, and two-sided + one-sided p-values.
    """
    rng = np.random.default_rng(seed)
    unique_pids = np.unique(patient_ids)
    pid_to_rows: Dict[float, List[int]] = {}
    for idx, pid in enumerate(patient_ids):
        pid_to_rows.setdefault(float(pid), []).append(idx)
    pid_arrays = [np.array(pid_to_rows[float(pid)], dtype=np.int64) for pid in unique_pids]
    n_patients = len(pid_arrays)

    auc_a_pt = roc_auc_score(y_true, probs_a, average=None)
    auc_b_pt = roc_auc_score(y_true, probs_b, average=None)
    diff_macro_pt = float(np.mean(auc_a_pt) - np.mean(auc_b_pt))
    diff_cls_pt = (auc_a_pt - auc_b_pt).astype(np.float64)

    boot_macro = np.empty(n_boot, dtype=np.float64)
    boot_cls = np.empty((n_boot, 5), dtype=np.float64)

    for b in range(n_boot):
        chosen = rng.integers(0, n_patients, size=n_patients)
        rows = np.concatenate([pid_arrays[i] for i in chosen])
        yt = y_true[rows]
        # Guard against degenerate single-class resample on N=500
        if np.any(yt.sum(axis=0) == 0) or np.any(yt.sum(axis=0) == len(yt)):
            boot_macro[b] = np.nan
            boot_cls[b] = np.nan
            continue
        aa = roc_auc_score(yt, probs_a[rows], average=None)
        ab = roc_auc_score(yt, probs_b[rows], average=None)
        boot_cls[b] = aa - ab
        boot_macro[b] = float(np.mean(aa) - np.mean(ab))

    valid = np.isfinite(boot_macro)
    bm = boot_macro[valid]
    lo, hi = np.percentile(bm, [2.5, 97.5])
    # Two-sided bootstrap p-value: 2 * min(P(diff <= 0), P(diff >= 0))
    p_le = float((np.sum(bm <= 0.0) + 1) / (len(bm) + 1))
    p_ge = float((np.sum(bm >= 0.0) + 1) / (len(bm) + 1))
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))

    per_class = {}
    for c, cname in enumerate(CLASSES):
        bc = boot_cls[valid, c]
        clo, chi = np.percentile(bc, [2.5, 97.5])
        cp_le = float((np.sum(bc <= 0.0) + 1) / (len(bc) + 1))
        cp_ge = float((np.sum(bc >= 0.0) + 1) / (len(bc) + 1))
        per_class[cname] = {
            "diff": float(diff_cls_pt[c]),
            "ci_lo": float(clo),
            "ci_hi": float(chi),
            "p_two_sided": float(min(1.0, 2.0 * min(cp_le, cp_ge))),
        }

    return {
        "n_valid_boot": int(valid.sum()),
        "diff_macro_auroc": diff_macro_pt,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_one_sided_gt0": p_le,
        "p_two_sided": p_two,
        "per_class": per_class,
    }


def evaluate_subset(
    name: str,
    subset_name: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray,
    patient_ids: np.ndarray,
    sota_mod,
    n_boot: int = 1000,
) -> Dict[str, Any]:
    m = sota_mod.compute_metrics(y_true, probs, thresholds)
    cis = sota_mod.patient_bootstrap_ci(y_true, probs, thresholds, patient_ids, n_boot=n_boot, seed=2026)
    row: Dict[str, Any] = {
        "pipeline": name,
        "subset": subset_name,
        "n": int(len(y_true)),
        "macro_auroc": m["macro_auroc"],
        "macro_auroc_ci_lo": cis["macro_auroc"][0],
        "macro_auroc_ci_hi": cis["macro_auroc"][1],
        "macro_auprc": m["macro_auprc"],
        "macro_auprc_ci_lo": cis["macro_auprc"][0],
        "macro_auprc_ci_hi": cis["macro_auprc"][1],
        "macro_f1": m["macro_f1"],
        "macro_f1_ci_lo": cis["macro_f1"][0],
        "macro_f1_ci_hi": cis["macro_f1"][1],
    }
    for c in CLASSES:
        row[f"auroc_{c}"] = m[f"auroc_{c}"]
        row[f"auroc_{c}_ci_lo"] = cis[f"auroc_{c}"][0]
        row[f"auroc_{c}_ci_hi"] = cis[f"auroc_{c}"][1]
        row[f"auprc_{c}"] = m[f"auprc_{c}"]
        row[f"f1_{c}"] = m[f"f1_{c}"]
    return row


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sota_mod = load_train_module()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[04_end2end] Device: {device}")

    # -----------------------------------------------------------------------
    # 1. Load & STRICTLY VERIFY Alignment of All Inputs
    # -----------------------------------------------------------------------
    manifest = pd.read_parquet(MANIFEST_PATH)
    dig_metrics = pd.read_parquet(DIG_DIR / "digitized_all_metrics.parquet")
    meta_ptbxl = pd.read_parquet(PTBXL_META_PATH)
    signals_raw = np.load(DIG_DIR / "digitized_all_signals_100hz.npy")
    valid_mask_raw = np.load(DIG_DIR / "digitized_all_valid_mask.npy")

    N = len(manifest)
    assert N == 4804, f"Expected 4804 images, got {N}"
    assert len(dig_metrics) == N, f"dig_metrics mismatch: {len(dig_metrics)} vs {N}"
    assert signals_raw.shape == (N, 1000, 12), f"Unexpected signals shape: {signals_raw.shape}"
    assert valid_mask_raw.shape == (N, 1000, 12), f"Unexpected mask shape: {valid_mask_raw.shape}"

    # Verify exact row-by-row identity between manifest and digitization metrics
    dig_metrics = dig_metrics.sort_values("manifest_idx").reset_index(drop=True)
    assert np.array_equal(dig_metrics["manifest_idx"].values, np.arange(N))
    assert np.array_equal(manifest["image_id"].values, dig_metrics["image_id"].values)
    assert np.array_equal(manifest["row_idx"].values, dig_metrics["row_idx"].values)
    assert np.array_equal(manifest["ecg_id"].values, dig_metrics["ecg_id"].values)
    assert np.array_equal(manifest["strat_fold"].values, dig_metrics["strat_fold"].values)
    assert np.array_equal(manifest["condition"].values, dig_metrics["condition"].values)

    # Verify exact alignment with ground-truth PTB-XL metadata_clean.parquet
    if "ecg_id" not in meta_ptbxl.columns:
        meta_ptbxl = meta_ptbxl.reset_index()
    ptbxl_sub = meta_ptbxl.iloc[manifest["row_idx"].values].reset_index(drop=True)
    assert np.array_equal(manifest["ecg_id"].values, ptbxl_sub["ecg_id"].values)
    assert np.array_equal(manifest["patient_id"].values, ptbxl_sub["patient_id"].values)
    assert np.array_equal(manifest["strat_fold"].values, ptbxl_sub["strat_fold"].values)
    for c in CLASSES:
        assert np.array_equal(manifest[c].values, ptbxl_sub[c].values), f"Label mismatch for {c}"

    # Verify zero patient_id leakage between Fold 9 and Fold 10
    f9_mask = ((manifest["strat_fold"] == 9) & (manifest["condition"] == "clean")).values
    f10_clean_mask = ((manifest["strat_fold"] == 10) & (manifest["condition"] == "clean")).values
    f10_deg_mask = ((manifest["strat_fold"] == 10) & (manifest["condition"] == "degraded")).values
    assert f9_mask.sum() == 2146 and f10_clean_mask.sum() == 2158 and f10_deg_mask.sum() == 500
    f9_pids = set(manifest.loc[f9_mask, "patient_id"].values)
    f10_pids = set(manifest.loc[f10_clean_mask | f10_deg_mask, "patient_id"].values)
    assert len(f9_pids & f10_pids) == 0, "Patient overlap between Fold 9 and Fold 10!"

    print(
        f"[04_end2end] Alignment VERIFIED 100%! "
        f"Fold9_clean={f9_mask.sum()}, Fold10_clean={f10_clean_mask.sum()}, "
        f"Fold10_degraded={f10_deg_mask.sum()}, 0 patient overlap."
    )

    y_all = manifest[CLASSES].values.astype(np.int8)
    pids_all = manifest["patient_id"].values.astype(np.float64)

    # -----------------------------------------------------------------------
    # 2. Align Digital Oracle Predictions (from sota_digital/*.npz)
    # -----------------------------------------------------------------------
    # Map Fold 9 and Fold 10 row_idx in metadata_clean.parquet to positions in sota_digital npz
    meta_f9_rows = np.where((meta_ptbxl["strat_fold"] == 9).values)[0]
    meta_f10_rows = np.where((meta_ptbxl["strat_fold"] == 10).values)[0]
    f9_pos_map = {int(r): i for i, r in enumerate(meta_f9_rows)}
    f10_pos_map = {int(r): i for i, r in enumerate(meta_f10_rows)}

    def align_digital_npz(npz_file: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = np.load(npz_file)
        logits_aligned = np.zeros((N, 5), dtype=np.float32)
        probs_aligned = np.zeros((N, 5), dtype=np.float32)
        for i in range(N):
            ridx = int(manifest.iloc[i]["row_idx"])
            sf = int(manifest.iloc[i]["strat_fold"])
            if sf == 9:
                pos = f9_pos_map[ridx]
                logits_aligned[i] = d["val_logits"][pos]
                probs_aligned[i] = d["val_probs"][pos]
                assert np.array_equal(y_all[i], d["y_val"][pos])
            else:
                pos = f10_pos_map[ridx]
                logits_aligned[i] = d["test_logits"][pos]
                probs_aligned[i] = d["test_probs"][pos]
                assert np.array_equal(y_all[i], d["y_test"][pos])
        return logits_aligned, probs_aligned, d["thresholds"].astype(np.float32)

    dig_oracle_dual12_logits, dig_oracle_dual12_probs, dig_oracle_dual12_th = align_digital_npz(
        SOTA_DIR / "preds_dual_suite_12model_ensemble_full10s.npz"
    )
    dig_oracle_l34_full_logits, dig_oracle_l34_full_probs, dig_oracle_l34_full_th = align_digital_npz(
        SOTA_DIR / "preds_layout3x4_ensemble_opt_full10s.npz"
    )
    dig_oracle_l34_3x4_logits, dig_oracle_l34_3x4_probs, dig_oracle_l34_3x4_th = align_digital_npz(
        SOTA_DIR / "preds_layout3x4_ensemble_opt_masked3x4.npz"
    )
    dig_oracle_f10_3x4_logits, dig_oracle_f10_3x4_probs, dig_oracle_f10_3x4_th = align_digital_npz(
        SOTA_DIR / "preds_full10s_ensemble_equal_masked3x4.npz"
    )
    print("[04_end2end] Digital Oracle predictions aligned & label-verified across all 4,804 records.")

    # -----------------------------------------------------------------------
    # 3. Preprocess Digitized Signals Using EXACT Folds 1-8 Normalization Stats
    # -----------------------------------------------------------------------
    norm_stats = np.load(MODEL_DIR / "norm_stats_folds1_8.npz")
    lead_mean = norm_stats["lead_mean"].astype(np.float32)
    lead_std = norm_stats["lead_std"].astype(np.float32)

    X_ncl = np.ascontiguousarray(np.transpose(signals_raw, (0, 2, 1)), dtype=np.float32)
    M_ncl = np.ascontiguousarray(np.transpose(valid_mask_raw, (0, 2, 1)), dtype=np.float32)
    # Clean any accidental non-finite values
    X_ncl = np.where(np.isfinite(X_ncl) & (M_ncl > 0.5), X_ncl, 0.0).astype(np.float32)

    t_prep = time.perf_counter()
    X_norm = sota_mod.preprocess_ecg_numpy(X_ncl, lead_mean, lead_std, mask=M_ncl)
    print(f"[04_end2end] Preprocessed {N} digitized signals in {time.perf_counter() - t_prep:.2f}s")

    # -----------------------------------------------------------------------
    # 4. Run All 12 Trained Models (6 full10s + 6 layout3x4)
    # -----------------------------------------------------------------------
    with open(SOTA_DIR / "benchmark_ptbxl_sota.json", "r", encoding="utf-8") as f:
        sota_meta = json.load(f)

    full10s_member_logits = np.zeros((N, len(ARCHS), 5), dtype=np.float32)
    layout3x4_member_logits = np.zeros((N, len(ARCHS), 5), dtype=np.float32)

    for suite, out_arr in [("full10s", full10s_member_logits), ("layout3x4", layout3x4_member_logits)]:
        in_ch = 12 if suite == "full10s" else 24
        for a_idx, arch in enumerate(ARCHS):
            ckpt_path = MODEL_DIR / f"{suite}_{arch}.pt"
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = sota_mod.build_model(arch, in_channels=in_ch, num_classes=5).to(device)
            model.load_state_dict(payload["state_dict"])
            model.eval()

            t_m = time.perf_counter()
            logits = predict_logits_per_sample_mask(
                model=model,
                X_np=X_norm,
                mask_np_3d=M_ncl,
                suite=suite,
                shift_fn=sota_mod.shift_time_batch,
                device=device,
                batch_size=256,
                use_tta=True,
            )
            out_arr[:, a_idx, :] = logits
            auc_f9 = roc_auc_score(y_all[f9_mask], logits[f9_mask], average="macro")
            auc_f10c = roc_auc_score(y_all[f10_clean_mask], logits[f10_clean_mask], average="macro")
            auc_f10d = roc_auc_score(y_all[f10_deg_mask], logits[f10_deg_mask], average="macro")
            print(
                f"  [{suite:9s} | {arch:22s}] {time.perf_counter() - t_m:5.2f}s | "
                f"F9_clean={auc_f9:.4f} | F10_clean={auc_f10c:.4f} | F10_deg={auc_f10d:.4f}"
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 5. Build Frozen Ensembles & Calibrate STRICTLY on Fold 9 Clean Digitized
    # -----------------------------------------------------------------------
    w_f10_opt_dict = sota_meta["suites"]["full10s"]["weights_masked3x4"]
    w_l34_opt_dict = sota_meta["suites"]["layout3x4"]["weights_masked3x4"]
    w_f10_opt = np.array([w_f10_opt_dict[f"full10s_{a}_s42"] for a in ARCHS], dtype=np.float64)
    w_f10_opt /= w_f10_opt.sum()
    w_l34_opt = np.array([w_l34_opt_dict[f"layout3x4_{a}_s42"] for a in ARCHS], dtype=np.float64)
    w_l34_opt /= w_l34_opt.sum()

    # Individual member Fold-9 calibrated probabilities (for epistemic variance in Stage 3!)
    full10s_member_probs = np.zeros_like(full10s_member_logits)
    layout3x4_member_probs = np.zeros_like(layout3x4_member_logits)
    layout3x4_member_temps = np.zeros((len(ARCHS), 5), dtype=np.float32)
    for a_idx in range(len(ARCHS)):
        t_f = sota_mod.fit_per_class_temperature(full10s_member_logits[f9_mask, a_idx], y_all[f9_mask])
        full10s_member_probs[:, a_idx, :] = sota_mod.sigmoid_np(
            full10s_member_logits[:, a_idx, :] / t_f.reshape(1, -1)
        )
        t_l = sota_mod.fit_per_class_temperature(layout3x4_member_logits[f9_mask, a_idx], y_all[f9_mask])
        layout3x4_member_temps[a_idx] = t_l
        layout3x4_member_probs[:, a_idx, :] = sota_mod.sigmoid_np(
            layout3x4_member_logits[:, a_idx, :] / t_l.reshape(1, -1)
        )

    # Ensembles (raw logits)
    f10_eq_logits = full10s_member_logits.mean(axis=1).astype(np.float32)
    f10_opt_logits = np.tensordot(full10s_member_logits, w_f10_opt, axes=([1], [0])).astype(np.float32)
    l34_eq_logits = layout3x4_member_logits.mean(axis=1).astype(np.float32)
    l34_opt_logits = np.tensordot(layout3x4_member_logits, w_l34_opt, axes=([1], [0])).astype(np.float32)

    def calibrate_on_dig_fold9(logits_all: np.ndarray):
        temps = sota_mod.fit_per_class_temperature(logits_all[f9_mask], y_all[f9_mask])
        probs_raw = sota_mod.sigmoid_np(logits_all).astype(np.float32)
        probs_cal = sota_mod.sigmoid_np(logits_all / temps.reshape(1, -1)).astype(np.float32)
        ths = sota_mod.fit_f1_thresholds(probs_cal[f9_mask], y_all[f9_mask])
        return probs_raw, probs_cal, temps, ths

    f10_eq_probs_raw, f10_eq_probs, f10_eq_temps, f10_eq_ths = calibrate_on_dig_fold9(f10_eq_logits)
    f10_opt_probs_raw, f10_opt_probs, f10_opt_temps, f10_opt_ths = calibrate_on_dig_fold9(f10_opt_logits)
    l34_eq_probs_raw, l34_eq_probs, l34_eq_temps, l34_eq_ths = calibrate_on_dig_fold9(l34_eq_logits)
    l34_opt_probs_raw, l34_opt_probs, l34_opt_temps, l34_opt_ths = calibrate_on_dig_fold9(l34_opt_logits)

    # Also compute Digital-Fold-9 temperature-scaled probabilities for layout3x4_opt (for Stage 3 comparison!)
    d_l34_3x4_npz = np.load(SOTA_DIR / "preds_layout3x4_ensemble_opt_masked3x4.npz")
    temps_l34_opt_digital9 = d_l34_3x4_npz["temperatures"].astype(np.float32)
    l34_opt_probs_dig9_temp = sota_mod.sigmoid_np(
        l34_opt_logits / temps_l34_opt_digital9.reshape(1, -1)
    ).astype(np.float32)

    # -----------------------------------------------------------------------
    # 6. Full Benchmark Evaluation (Clean Scans & Degraded Mobile Photos)
    # -----------------------------------------------------------------------
    pipelines = [
        ("digital_oracle_dual12_full10s", dig_oracle_dual12_probs, dig_oracle_dual12_th),
        ("digital_oracle_layout3x4_opt_full10s", dig_oracle_l34_full_probs, dig_oracle_l34_full_th),
        ("digital_oracle_layout3x4_opt_masked3x4", dig_oracle_l34_3x4_probs, dig_oracle_l34_3x4_th),
        ("digital_oracle_full10s_eq_masked3x4", dig_oracle_f10_3x4_probs, dig_oracle_f10_3x4_th),
        ("naive_end2end_full10s_eq", f10_eq_probs, f10_eq_ths),
        ("naive_end2end_full10s_opt", f10_opt_probs, f10_opt_ths),
        ("proposed_end2end_layout3x4_eq", l34_eq_probs, l34_eq_ths),
        ("proposed_end2end_layout3x4_opt", l34_opt_probs, l34_opt_ths),
    ]
    # Also include each individual member in both suites
    for a_idx, arch in enumerate(ARCHS):
        p_f = full10s_member_probs[:, a_idx, :]
        th_f = sota_mod.fit_f1_thresholds(p_f[f9_mask], y_all[f9_mask])
        pipelines.append((f"member_full10s_{arch}", p_f, th_f))
        p_l = layout3x4_member_probs[:, a_idx, :]
        th_l = sota_mod.fit_f1_thresholds(p_l[f9_mask], y_all[f9_mask])
        pipelines.append((f"member_layout3x4_{arch}", p_l, th_l))

    subsets = [
        ("fold10_clean", f10_clean_mask),
        ("fold10_degraded", f10_deg_mask),
        ("fold9_clean", f9_mask),
    ]

    bench_rows: List[Dict[str, Any]] = []
    print("\n[04_end2end] === END-TO-END DIAGNOSTIC BENCHMARK ===")
    for sub_name, smask in subsets:
        print(f"\n--- Subset: {sub_name} (N={int(smask.sum())}) ---")
        for pname, probs_arr, ths in pipelines:
            n_boot = 1000 if sub_name.startswith("fold10") else 200
            row = evaluate_subset(
                pname, sub_name, y_all[smask], probs_arr[smask], ths, pids_all[smask], sota_mod, n_boot=n_boot
            )
            bench_rows.append(row)
            if not pname.startswith("member_"):
                print(
                    f"  {pname:40s} | AUROC={row['macro_auroc']:.4f} "
                    f"({row['macro_auroc_ci_lo']:.4f}-{row['macro_auroc_ci_hi']:.4f}) | "
                    f"AUPRC={row['macro_auprc']:.4f} | F1={row['macro_f1']:.4f} | "
                    f"NORM={row['auroc_NORM']:.4f} MI={row['auroc_MI']:.4f} "
                    f"STTC={row['auroc_STTC']:.4f} CD={row['auroc_CD']:.4f} HYP={row['auroc_HYP']:.4f}"
                )

    # -----------------------------------------------------------------------
    # 7. Paired Patient-Clustered Bootstrap Significance Tests (2,000x)
    # -----------------------------------------------------------------------
    paired_tests: Dict[str, Any] = {}
    for sub_name, smask in [("fold10_clean", f10_clean_mask), ("fold10_degraded", f10_deg_mask)]:
        paired_tests[sub_name] = {
            "proposed_l34_opt_vs_naive_f10_eq": paired_patient_bootstrap(
                y_all[smask], l34_opt_probs[smask], f10_eq_probs[smask], pids_all[smask], n_boot=2000, seed=2026
            ),
            "proposed_l34_opt_vs_naive_f10_opt": paired_patient_bootstrap(
                y_all[smask], l34_opt_probs[smask], f10_opt_probs[smask], pids_all[smask], n_boot=2000, seed=2027
            ),
            "proposed_l34_opt_vs_digital_oracle_dual12": paired_patient_bootstrap(
                y_all[smask], l34_opt_probs[smask], dig_oracle_dual12_probs[smask], pids_all[smask], n_boot=2000, seed=2028
            ),
            "proposed_l34_opt_vs_digital_l34_opt_full10s": paired_patient_bootstrap(
                y_all[smask], l34_opt_probs[smask], dig_oracle_l34_full_probs[smask], pids_all[smask], n_boot=2000, seed=2029
            ),
            "proposed_l34_opt_vs_digital_l34_opt_masked3x4": paired_patient_bootstrap(
                y_all[smask], l34_opt_probs[smask], dig_oracle_l34_3x4_probs[smask], pids_all[smask], n_boot=2000, seed=2030
            ),
        }

    print("\n[04_end2end] === PAIRED BOOTSTRAP TESTS (2,000x patient-clustered) ===")
    for sub_name, tests in paired_tests.items():
        print(f"  [{sub_name}]")
        for tname, res in tests.items():
            print(
                f"    {tname:48s}: diff={res['diff_macro_auroc']:+.4f} "
                f"[{res['ci_lo']:+.4f}, {res['ci_hi']:+.4f}] | p_two={res['p_two_sided']:.5f}"
            )

    # -----------------------------------------------------------------------
    # 8. Save All Outputs (NPZ, CSV, JSON)
    # -----------------------------------------------------------------------
    npz_path = OUT_DIR / "end2end_predictions.npz"
    np.savez_compressed(
        npz_path,
        manifest_idx=np.arange(N, dtype=np.int32),
        row_idx=manifest["row_idx"].values.astype(np.int32),
        ecg_id=manifest["ecg_id"].values.astype(np.int32),
        patient_id=pids_all.astype(np.float64),
        strat_fold=manifest["strat_fold"].values.astype(np.int8),
        is_degraded=(manifest["condition"] == "degraded").values.astype(np.bool_),
        y_true=y_all,
        classes=np.array(CLASSES),
        archs=np.array(ARCHS),
        w_full10s_opt=w_f10_opt.astype(np.float32),
        w_layout3x4_opt=w_l34_opt.astype(np.float32),
        full10s_member_logits=full10s_member_logits,
        full10s_member_probs=full10s_member_probs,
        layout3x4_member_logits=layout3x4_member_logits,
        layout3x4_member_probs=layout3x4_member_probs,
        layout3x4_member_temps=layout3x4_member_temps,
        full10s_eq_logits=f10_eq_logits,
        full10s_eq_probs_raw=f10_eq_probs_raw,
        full10s_eq_probs=f10_eq_probs,
        full10s_eq_temps=f10_eq_temps,
        full10s_eq_thresholds=f10_eq_ths,
        full10s_opt_logits=f10_opt_logits,
        full10s_opt_probs=f10_opt_probs,
        layout3x4_eq_logits=l34_eq_logits,
        layout3x4_eq_probs=l34_eq_probs,
        layout3x4_opt_logits=l34_opt_logits,
        layout3x4_opt_probs_raw=l34_opt_probs_raw,
        layout3x4_opt_probs=l34_opt_probs,
        layout3x4_opt_probs_digital9_temp=l34_opt_probs_dig9_temp,
        layout3x4_opt_temps=l34_opt_temps,
        layout3x4_opt_temps_digital9=temps_l34_opt_digital9,
        layout3x4_opt_thresholds=l34_opt_ths,
        digital_dual12_logits=dig_oracle_dual12_logits,
        digital_dual12_probs=dig_oracle_dual12_probs,
        digital_l34_full10s_logits=dig_oracle_l34_full_logits,
        digital_l34_full10s_probs=dig_oracle_l34_full_probs,
        digital_l34_masked3x4_logits=dig_oracle_l34_3x4_logits,
        digital_l34_masked3x4_probs=dig_oracle_l34_3x4_probs,
    )

    bench_df = pd.DataFrame(bench_rows)
    csv_path = OUT_DIR / "end2end_benchmark.csv"
    bench_df.to_csv(csv_path, index=False)

    summary = {
        "n_total": int(N),
        "n_fold9_clean": int(f9_mask.sum()),
        "n_fold10_clean": int(f10_clean_mask.sum()),
        "n_fold10_degraded": int(f10_deg_mask.sum()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "weights_full10s_opt": {a: float(w) for a, w in zip(ARCHS, w_f10_opt)},
        "weights_layout3x4_opt": {a: float(w) for a, w in zip(ARCHS, w_l34_opt)},
        "temperatures_dig_fold9": {
            "full10s_eq": {c: float(t) for c, t in zip(CLASSES, f10_eq_temps)},
            "layout3x4_opt": {c: float(t) for c, t in zip(CLASSES, l34_opt_temps)},
            "layout3x4_opt_digital_fold9": {c: float(t) for c, t in zip(CLASSES, temps_l34_opt_digital9)},
        },
        "thresholds_dig_fold9": {
            "full10s_eq": {c: float(t) for c, t in zip(CLASSES, f10_eq_ths)},
            "layout3x4_opt": {c: float(t) for c, t in zip(CLASSES, l34_opt_ths)},
        },
        "paired_bootstrap_tests": paired_tests,
        "results": bench_rows,
    }
    json_path = OUT_DIR / "end2end_benchmark.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[04_end2end] DONE in {time.perf_counter() - t0:.2f}s!")
    print(f"  Saved: {npz_path}\n  Saved: {csv_path}\n  Saved: {json_path}")


if __name__ == "__main__":
    main()
