"""
05_mtic_uq_experiments.py
-------------------------
MTIC Stage 3: Application-Driven Uncertainty Quantification, ClassCover Conformal
Prediction, Quality-Gate Selective Abstention, and Probability Calibration.

All calibration parameters (temperatures, ClassCover quantiles, PAC Beta quantiles,
uncertainty normalization statistics, and abstention thresholds) are fitted STRICTLY
on Fold 9 (NEVER Fold 10).

Outputs in D:\\farhanhamzah\\static-annava\\MTIC\\experiments\\results\\uq\\:
  - uq_summary.json
  - uq_classcover_table.csv
  - uq_selective_abstention.csv
  - uq_calibration_table.csv
  - uq_per_sample_scores.parquet (consumed by Stage 4 XAI!)
  - fig_uq1_end2end_auroc_comparison.png (300 DPI)
  - fig_uq2_classcover_coverage.png (300 DPI)
  - fig_uq3_selective_abstention_aurc.png (300 DPI)
  - fig_uq4_calibration_reliability.png (300 DPI)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score

# ---------------------------------------------------------------------------
# Paths & Visual Style
# ---------------------------------------------------------------------------
EXP_DIR = Path(r"D:\farhanhamzah\static-annava\MTIC\experiments")
DIG_DIR = EXP_DIR / "results" / "digitization"
E2E_DIR = EXP_DIR / "results" / "end2end"
OUT_DIR = EXP_DIR / "results" / "uq"
MANIFEST_PATH = EXP_DIR / "data_images" / "manifest_images.parquet"

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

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

PALETTE = {
    "navy": "#1B365D",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "slate": "#475569",
    "gray": "#94A3B8",
}


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------

def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact binomial 95% Clopper-Pearson confidence interval."""
    if n <= 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (lo, hi)


def conformal_quantile_split(scores: np.ndarray, target_cov: float) -> float:
    """Finite-sample split conformal quantile ceil((n+1)*(1-alpha))/n."""
    n = len(scores)
    if n == 0:
        return 1.0
    s_sorted = np.sort(scores)
    k = int(math.ceil((n + 1) * target_cov))
    k = min(max(k, 1), n)
    return float(s_sorted[k - 1])


def conformal_quantile_pac_beta(scores: np.ndarray, target_cov: float, delta: float = 0.05) -> float:
    """
    Exact finite-sample PAC order-statistic Beta quantile rule:
    Choose smallest k in {1..n} such that P(Beta(k, n+1-k) >= target_cov) >= 1 - delta,
    i.e., CDF_Beta(target_cov; k, n+1-k) <= delta.
    """
    n = len(scores)
    if n == 0:
        return 1.0
    s_sorted = np.sort(scores)
    chosen_k = n
    for k in range(1, n + 1):
        if float(stats.beta.cdf(target_cov, k, n + 1 - k)) <= delta:
            chosen_k = k
            break
    return float(s_sorted[chosen_k - 1])


def fit_classcover_thresholds(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    target_cov: float,
    mode: str = "split",
    delta: float = 0.05,
) -> np.ndarray:
    """
    Compute per-class probability thresholds tau_c = 1 - q_c where q_c is the
    conformal quantile of non-conformity scores (1 - p_c) over positive Fold-9 cases.
    """
    ths = np.zeros(5, dtype=np.float64)
    for c in range(5):
        pos = cal_y[:, c] == 1
        scores = 1.0 - cal_probs[pos, c].astype(np.float64)
        if mode == "pac_beta":
            q = conformal_quantile_pac_beta(scores, target_cov, delta=delta)
        else:
            q = conformal_quantile_split(scores, target_cov)
        ths[c] = max(0.0, min(1.0, 1.0 - q))
    return ths.astype(np.float32)


def fit_pooled_conformal_threshold(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    target_cov: float,
) -> np.ndarray:
    """Single pooled threshold calibrated across all positive (i, c) pairs on Fold 9."""
    pos_scores = (1.0 - cal_probs[cal_y == 1]).astype(np.float64)
    q = conformal_quantile_split(pos_scores, target_cov)
    tau = max(0.0, min(1.0, 1.0 - q))
    return np.full(5, tau, dtype=np.float32)


def evaluate_prediction_sets(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate conformal prediction sets Gamma(x) = {c: p_c >= tau_c}."""
    pred_set = (probs >= thresholds.reshape(1, -1))
    set_sizes = pred_set.sum(axis=1)

    per_class = {}
    covs, fprs = [], []
    for c, cname in enumerate(CLASSES):
        pos = y_true[:, c] == 1
        neg = y_true[:, c] == 0
        n_pos = int(pos.sum())
        k_pos = int(pred_set[pos, c].sum())
        cov = k_pos / max(n_pos, 1)
        ci_lo, ci_hi = clopper_pearson_ci(k_pos, n_pos)

        n_neg = int(neg.sum())
        k_fp = int(pred_set[neg, c].sum())
        fpr = k_fp / max(n_neg, 1)
        covs.append(cov)
        fprs.append(fpr)
        per_class[cname] = {
            "n_pos": n_pos,
            "k_covered": k_pos,
            "coverage": float(cov),
            "ci_lo": float(ci_lo),
            "ci_hi": float(ci_hi),
            "fpr": float(fpr),
            "threshold": float(thresholds[c]),
        }

    # Sample-level positive coverage: fraction of true labels captured per sample (among samples with >=1 label)
    has_pos = y_true.sum(axis=1) > 0
    sample_recall = np.where(
        has_pos,
        (pred_set & (y_true == 1)).sum(axis=1) / np.maximum(y_true.sum(axis=1), 1),
        1.0,
    )
    all_label_covered = np.all(pred_set | (y_true == 0), axis=1)

    return {
        "macro_coverage": float(np.mean(covs)),
        "min_class_coverage": float(np.min(covs)),
        "all_label_exact_coverage": float(np.mean(all_label_covered[has_pos])),
        "macro_fpr": float(np.mean(fprs)),
        "avg_set_size": float(np.mean(set_sizes)),
        "std_set_size": float(np.std(set_sizes)),
        "empty_set_rate": float(np.mean(set_sizes == 0)),
        "uncertain_ge3_rate": float(np.mean(set_sizes >= 3)),
        "per_class": per_class,
        "_sample_recall": sample_recall,
        "_set_sizes": set_sizes,
        "_pred_set": pred_set,
    }


def compute_ece_brier_nll(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> Dict[str, Any]:
    """Compute per-class and macro ECE (equal-width 15 bins), Brier score, and binary NLL."""
    eps = 1e-7
    p_clip = np.clip(probs.astype(np.float64), eps, 1.0 - eps)
    yt = y_true.astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    per_class = {}
    eces, briers, nlls = [], [], []
    for c, cname in enumerate(CLASSES):
        yc = yt[:, c]
        pc = p_clip[:, c]
        brier = float(np.mean((pc - yc) ** 2))
        nll = float(-np.mean(yc * np.log(pc) + (1.0 - yc) * np.log(1.0 - pc)))

        ece = 0.0
        bins_info = []
        for b in range(n_bins):
            if b < n_bins - 1:
                m = (pc >= bin_edges[b]) & (pc < bin_edges[b + 1])
            else:
                m = (pc >= bin_edges[b]) & (pc <= bin_edges[b + 1])
            cnt = int(m.sum())
            if cnt > 0:
                conf = float(pc[m].mean())
                acc = float(yc[m].mean())
                ece += (cnt / len(pc)) * abs(acc - conf)
                bins_info.append({"bin_mid": float(0.5 * (bin_edges[b] + bin_edges[b + 1])), "conf": conf, "acc": acc, "n": cnt})
            else:
                bins_info.append({"bin_mid": float(0.5 * (bin_edges[b] + bin_edges[b + 1])), "conf": np.nan, "acc": np.nan, "n": 0})
        eces.append(ece)
        briers.append(brier)
        nlls.append(nll)
        per_class[cname] = {"ece": float(ece), "brier": brier, "nll": nll, "bins": bins_info}

    # Pooled reliability curve across all 5*N binary predictions
    p_flat = p_clip.ravel()
    y_flat = yt.ravel()
    pooled_bins = []
    pooled_ece = 0.0
    for b in range(n_bins):
        m = (p_flat >= bin_edges[b]) & (p_flat < bin_edges[b + 1] if b < n_bins - 1 else p_flat <= bin_edges[b + 1])
        cnt = int(m.sum())
        if cnt > 0:
            conf = float(p_flat[m].mean())
            acc = float(y_flat[m].mean())
            pooled_ece += (cnt / len(p_flat)) * abs(acc - conf)
            pooled_bins.append({"conf": conf, "acc": acc, "n": cnt})
        else:
            pooled_bins.append({"conf": np.nan, "acc": np.nan, "n": 0})

    return {
        "macro_ece": float(np.mean(eces)),
        "pooled_ece": float(pooled_ece),
        "macro_brier": float(np.mean(briers)),
        "macro_nll": float(np.mean(nlls)),
        "per_class": per_class,
        "pooled_bins": pooled_bins,
    }


def selective_prediction_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray,
    uncertainty: np.ndarray,
    coverages: np.ndarray,
) -> Dict[str, Any]:
    """
    Evaluate selective prediction (abstaining on highest uncertainty samples) across
    coverage grid (1.0 down to 0.60).
    Risk metric = multi-label Hamming error rate; also tracks Macro AUROC, Macro F1,
    and Any-Class Error Rate (1 - Exact Match).
    """
    N = len(y_true)
    order = np.argsort(uncertainty, kind="mergesort")  # ascending: most certain first
    preds = (probs >= thresholds.reshape(1, -1)).astype(int)
    sample_hamming_err = (preds != y_true).mean(axis=1)
    sample_any_err = (preds != y_true).any(axis=1).astype(np.float64)

    rows = []
    for cov in coverages:
        k = max(20, int(round(cov * N)))
        keep = order[:k]
        yt = y_true[keep]
        pr = probs[keep]
        pd_bin = preds[keep]

        # Guard if a class happens to lose all positives at very low coverage
        aucs = []
        f1s = []
        for c in range(5):
            if 0 < yt[:, c].sum() < len(yt):
                aucs.append(float(roc_auc_score(yt[:, c], pr[:, c])))
            f1s.append(float(f1_score(yt[:, c], pd_bin[:, c], zero_division=0)))

        rows.append({
            "coverage": float(k / N),
            "target_coverage": float(cov),
            "n_kept": int(k),
            "macro_auroc": float(np.mean(aucs)),
            "macro_f1": float(np.mean(f1s)),
            "hamming_error": float(sample_hamming_err[keep].mean()),
            "any_class_error": float(sample_any_err[keep].mean()),
        })

    # Full-range AURC (coverage 1/N .. 1.0) on Hamming Error & Any-Class Error
    sorted_hamming = sample_hamming_err[order]
    cum_hamming = np.cumsum(sorted_hamming) / np.arange(1, N + 1)
    aurc_hamming = float(np.mean(cum_hamming))

    sorted_any = sample_any_err[order]
    cum_any = np.cumsum(sorted_any) / np.arange(1, N + 1)
    aurc_any = float(np.mean(cum_any))

    # Optimal (oracle) AURC on Hamming error
    oracle_hamming = np.sort(sample_hamming_err)
    aurc_oracle = float(np.mean(np.cumsum(oracle_hamming) / np.arange(1, N + 1)))
    e_aurc_hamming = aurc_hamming - aurc_oracle

    # Selective AURC on clinically relevant operating window [0.60, 1.00]
    cov_arr = np.array([r["coverage"] for r in rows])[::-1]
    err_arr = np.array([r["hamming_error"] for r in rows])[::-1]
    aurc_60_100 = float(np.trapezoid(err_arr, cov_arr) / (cov_arr[-1] - cov_arr[0]))

    return {
        "aurc_hamming": aurc_hamming,
        "e_aurc_hamming": float(e_aurc_hamming),
        "aurc_60_100_hamming": aurc_60_100,
        "aurc_any_class": aurc_any,
        "curve": rows,
    }


# ---------------------------------------------------------------------------
# Plotting Functions (Publication-Quality 300 DPI, Zero Overlap)
# ---------------------------------------------------------------------------

def plot_fig_uq1(e2e_json: Dict[str, Any], out_path: Path) -> None:
    """Fig UQ1: Digital Oracle vs Naive End-to-End vs Proposed Layout-Aware End-to-End."""
    df = pd.DataFrame(e2e_json["results"])

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6), gridspec_kw={"width_ratios": [1.05, 1.35]})
    fig.subplots_adjust(wspace=0.25, top=0.83, bottom=0.23, left=0.06, right=0.98)

    # Panel A: Overall Macro AUROC across Clean (N=2158) & Degraded Mobile Photo (N=500)
    ax = axes[0]
    methods = [
        ("digital_oracle_dual12_full10s", "Digital 10s\nOracle", PALETTE["slate"]),
        ("naive_end2end_full10s_eq", "Naive End-to-End\n(12-ch full10s)", PALETTE["red"]),
        ("proposed_end2end_layout3x4_opt", "Proposed End-to-End\n(24-ch layout3x4)", PALETTE["blue"]),
    ]
    subsets = [("fold10_clean", "Fold 10 Clean Scans\n(N = 2,158)"), ("fold10_degraded", "Fold 10 Mobile Photos\n(N = 500)")]
    x = np.arange(len(subsets))
    width = 0.24

    for m_idx, (key, label, col) in enumerate(methods):
        vals, err_lo, err_hi = [], [], []
        for sub_key, _ in subsets:
            r = df[(df["pipeline"] == key) & (df["subset"] == sub_key)].iloc[0]
            vals.append(r["macro_auroc"])
            err_lo.append(r["macro_auroc"] - r["macro_auroc_ci_lo"])
            err_hi.append(r["macro_auroc_ci_hi"] - r["macro_auroc"])
        offset = (m_idx - 1) * width
        bars = ax.bar(
            x + offset, vals, width=width * 0.90, label=label, color=col,
            edgecolor="white", linewidth=0.8, yerr=[err_lo, err_hi],
            capsize=3.5, error_kw={"elinewidth": 1.1, "ecolor": "#1E293B"}
        )
        for bx, v, eh in zip(x + offset, vals, err_hi):
            ax.text(bx, v + eh + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Add significance brackets (Proposed vs Naive)
    pt = e2e_json["paired_bootstrap_tests"]
    for s_idx, (sub_key, _) in enumerate(subsets):
        p_val = pt[sub_key]["proposed_l34_opt_vs_naive_f10_eq"]["p_two_sided"]
        diff = pt[sub_key]["proposed_l34_opt_vs_naive_f10_eq"]["diff_macro_auroc"]
        p_txt = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"
        y_top = 0.966 if s_idx == 0 else 0.966
        x1 = x[s_idx] + 0.0
        x2 = x[s_idx] + width
        ax.plot([x1, x1, x2, x2], [y_top - 0.006, y_top, y_top, y_top - 0.006], color="#0F172A", lw=1.1)
        ax.text(0.5 * (x1 + x2), y_top + 0.003, f"+{diff:.3f}\n({p_txt})", ha="center", va="bottom", fontsize=8.0, color=PALETTE["navy"], fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in subsets], fontsize=9.5)
    ax.set_ylabel("Macro AUROC (95% Patient-Clustered CI)")
    ax.set_ylim(0.78, 1.005)
    ax.yaxis.grid(True, linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.set_title("A. End-to-End Diagnostic Macro AUROC", pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8.4, ncol=3, frameon=True)

    # Panel B: Per-Class AUROC Breakdown on Fold 10 Clean & Degraded
    ax2 = axes[1]
    xc = np.arange(len(CLASSES))
    w2 = 0.19
    series = [
        ("digital_oracle_dual12_full10s", "fold10_clean", "Digital Oracle (Clean)", PALETTE["slate"], ""),
        ("naive_end2end_full10s_eq", "fold10_clean", "Naive E2E (Clean)", "#EF4444", ""),
        ("proposed_end2end_layout3x4_opt", "fold10_clean", "Proposed E2E (Clean)", PALETTE["blue"], ""),
        ("proposed_end2end_layout3x4_opt", "fold10_degraded", "Proposed E2E (Mobile Photo)", PALETTE["teal"], "//"),
    ]
    for idx, (pkey, skey, lbl, col, hatch) in enumerate(series):
        r = df[(df["pipeline"] == pkey) & (df["subset"] == skey)].iloc[0]
        vals = [r[f"auroc_{c}"] for c in CLASSES]
        off = (idx - 1.5) * w2
        ax2.bar(
            xc + off, vals, width=w2 * 0.90, label=lbl, color=col,
            hatch=hatch, edgecolor="white", linewidth=0.7, alpha=0.95
        )
        for bx, v in zip(xc + off, vals):
            ax2.text(bx, v + 0.004, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, rotation=90)

    ax2.set_xticks(xc)
    ax2.set_xticklabels(CLASSES, fontsize=10, fontweight="bold")
    ax2.set_ylabel("Per-Class AUROC")
    ax2.set_ylim(0.75, 1.015)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.set_title("B. Per-Class AUROC Across Five PTB-XL Superclasses", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8.4, ncol=2, frameon=True)

    fig.suptitle(
        "MTIC End-to-End Paper-ECG Diagnostic Performance (Open-ECG-Digitizer + 6-Architecture Ensemble)",
        fontsize=12.5, fontweight="bold", y=0.96
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig_uq2(cc_results: Dict[str, Any], out_path: Path) -> None:
    """Fig UQ2: Per-class ClassCover empirical coverage at target 1-alpha = 0.90 across Clean & Mobile Photo."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8), sharey=True)
    fig.subplots_adjust(wspace=0.12, top=0.83, bottom=0.23, left=0.06, right=0.98)

    policies = [
        ("fixed_0.5", "Fixed (p ≥ 0.50)", PALETTE["gray"]),
        ("pooled_dig9", "Pooled Conformal", PALETTE["amber"]),
        ("digital_cal_classcover", "Naive Digital ClassCover", PALETTE["red"]),
        ("proposed_dig_classcover", "Proposed E2E ClassCover", PALETTE["blue"]),
        ("proposed_dig_classcover_pac", "Proposed E2E ClassCover-PAC", PALETTE["teal"]),
    ]

    for ax, (sub_key, title) in zip(axes, [
        ("fold10_clean", "A. Fold 10 Clean Scans (N = 2,158) — Target 90%"),
        ("fold10_degraded", "B. Fold 10 Mobile Photos (N = 500) — Target 90%"),
    ]):
        xc = np.arange(len(CLASSES))
        w = 0.16
        res_90 = cc_results["alpha_0.10"][sub_key]

        for p_idx, (pkey, plbl, col) in enumerate(policies):
            pr = res_90[pkey]
            vals = [pr["per_class"][c]["coverage"] for c in CLASSES]
            elo = [pr["per_class"][c]["coverage"] - pr["per_class"][c]["ci_lo"] for c in CLASSES]
            ehi = [pr["per_class"][c]["ci_hi"] - pr["per_class"][c]["coverage"] for c in CLASSES]
            off = (p_idx - 2.0) * w
            avg_sz = pr["avg_set_size"]
            lbl = f"{plbl} (|Γ|={avg_sz:.2f})"
            ax.bar(
                xc + off, vals, width=w * 0.90, label=lbl, color=col,
                edgecolor="white", linewidth=0.6, yerr=[elo, ehi],
                capsize=2.2, error_kw={"elinewidth": 0.9, "ecolor": "#334155"}
            )

        ax.axhline(0.90, color="#0F172A", linestyle="--", linewidth=1.4, label="Target Coverage (90%)")
        ax.set_xticks(xc)
        ax.set_xticklabels(CLASSES, fontsize=10, fontweight="bold")
        ax.set_ylim(0.12, 1.05)
        ax.yaxis.grid(True, linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.set_title(title, pad=10)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=7.8, ncol=2, frameon=True)

    axes[0].set_ylabel("Empirical Class-Conditional Coverage (95% Clopper-Pearson CI)")
    fig.suptitle(
        "End-to-End Digitization-Aware ClassCover Conformal Coverage Guarantees (1 − α = 0.90)",
        fontsize=12.5, fontweight="bold", y=0.96
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig_uq3(sel_results: Dict[str, Any], out_path: Path) -> None:
    """Fig UQ3: Selective Abstention Risk-Coverage & AUROC-Coverage Curves (Clean & Mobile Photos)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))
    fig.subplots_adjust(wspace=0.22, hspace=0.30, top=0.89, bottom=0.09, left=0.07, right=0.98)

    signals = [
        ("u_app_score", "Combined App Uncertainty (Proposed)", PALETTE["blue"], "-", 2.4),
        ("u_ens_std", "Ensemble Epistemic Std (6 Archs)", PALETTE["teal"], "--", 1.8),
        ("u_entropy", "Predictive Entropy", PALETTE["purple"], "-.", 1.6),
        ("u_dig_valid", "Digitization Quality Deficit", PALETTE["amber"], ":", 1.8),
        ("random", "Random Abstention Baseline", PALETTE["gray"], "--", 1.4),
    ]

    for col_idx, (sub_key, sub_title) in enumerate([
        ("fold10_clean", "Fold 10 Clean Scans (N = 2,158)"),
        ("fold10_degraded", "Fold 10 Mobile Photos (N = 500)"),
    ]):
        # Row 0: Risk-Coverage (Multi-Label Hamming Error Rate)
        ax_r = axes[0, col_idx]
        # Row 1: Macro AUROC vs Coverage
        ax_a = axes[1, col_idx]

        for skey, lbl, col, ls, lw in signals:
            info = sel_results[sub_key][skey]
            curve = info["curve"]
            covs = [r["coverage"] * 100.0 for r in curve]
            errs = [r["hamming_error"] * 100.0 for r in curve]
            aucs = [r["macro_auroc"] for r in curve]

            lbl_r = f"{lbl} (AURC={info['aurc_hamming']:.4f})" if skey != "random" else f"{lbl} (AURC={info['aurc_hamming']:.4f})"
            ax_r.plot(covs, errs, label=lbl_r, color=col, linestyle=ls, linewidth=lw, marker="o", markersize=3.2, markevery=2)
            ax_a.plot(covs, aucs, label=lbl, color=col, linestyle=ls, linewidth=lw, marker="o", markersize=3.2, markevery=2)

        # Annotate 85% coverage operating point on Proposed
        c_prop = sel_results[sub_key]["u_app_score"]["curve"]
        pt100 = next(r for r in c_prop if abs(r["target_coverage"] - 1.00) < 1e-3)
        pt85 = next(r for r in c_prop if abs(r["target_coverage"] - 0.85) < 1e-3)

        ax_r.axvline(85.0, color="#64748B", linestyle=":", linewidth=1.1)
        y_err_min = min(r["hamming_error"] * 100.0 for r in c_prop)
        ax_r.annotate(
            f"85% Cov:\n{pt85['hamming_error']*100:.2f}% err\n(−{(1 - pt85['hamming_error']/pt100['hamming_error'])*100:.1f}%)",
            xy=(85.0, pt85["hamming_error"] * 100.0),
            xytext=(87.5, y_err_min + 0.55),
            fontsize=8.2, fontweight="bold", color=PALETTE["navy"],
            bbox={"boxstyle": "round,pad=0.3", "fc": "#EFF6FF", "ec": PALETTE["blue"], "lw": 0.9},
            arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.1},
        )

        ax_a.axvline(85.0, color="#64748B", linestyle=":", linewidth=1.1)
        y_auc_max = max(r["macro_auroc"] for r in sel_results[sub_key]["u_ens_std"]["curve"])
        ax_a.annotate(
            f"85% Cov:\nAUROC {pt85['macro_auroc']:.4f}\n(+{pt85['macro_auroc'] - pt100['macro_auroc']:.4f})",
            xy=(85.0, pt85["macro_auroc"]),
            xytext=(87.2, y_auc_max - 0.0022),
            fontsize=8.2, fontweight="bold", color=PALETTE["navy"],
            bbox={"boxstyle": "round,pad=0.3", "fc": "#EFF6FF", "ec": PALETTE["blue"], "lw": 0.9},
            arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.1},
        )

        ax_r.set_title(f"{'A' if col_idx == 0 else 'B'}. Risk-Coverage — {sub_title}", pad=8)
        ax_r.set_xlabel("Coverage (% ECGs Auto-Accepted)")
        ax_r.set_ylabel("Multi-Label Hamming Error (%)")
        ax_r.set_xlim(58, 102)
        ax_r.grid(True, linestyle="--", alpha=0.32)
        ax_r.legend(loc="upper left", fontsize=7.6)

        ax_a.set_title(f"{'C' if col_idx == 0 else 'D'}. Macro AUROC vs Coverage — {sub_title}", pad=8)
        ax_a.set_xlabel("Coverage (% ECGs Auto-Accepted)")
        ax_a.set_ylabel("Retained-Set Macro AUROC")
        ax_a.set_xlim(58, 102)
        ax_a.grid(True, linestyle="--", alpha=0.32)
        ax_a.legend(loc="lower left", fontsize=7.8)

    fig.suptitle(
        "Application Quality-Gate Selective Abstention: Risk-Coverage & AUROC-Coverage Analysis",
        fontsize=12.8, fontweight="bold", y=0.96
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig_uq4(cal_results: Dict[str, Any], out_path: Path) -> None:
    """Fig UQ4: Reliability Diagrams & ECE/Brier Before vs After Digitized Temperature Scaling."""
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.7))
    fig.subplots_adjust(wspace=0.26, top=0.80, bottom=0.16, left=0.06, right=0.98)

    # Panel A: Fold 10 Clean Reliability (Uncalibrated vs Digital-9 Temp vs Digitized-9 Temp)
    panels = [
        (
            axes[0],
            "A. Fold 10 Clean Scans (N = 2,158)",
            [
                ("clean_raw", "Raw Sigmoid (Before TS)", PALETTE["red"], "--"),
                ("clean_digital9_ts", "Digital-Fold-9 TS", PALETTE["amber"], "-."),
                ("clean_dig9_ts", "Digitized-Fold-9 TS (Proposed)", PALETTE["blue"], "-"),
            ],
        ),
        (
            axes[1],
            "B. Fold 10 Mobile Photos (N = 500)",
            [
                ("degraded_raw", "Raw Sigmoid (Before TS)", PALETTE["red"], "--"),
                ("degraded_digital9_ts", "Digital-Fold-9 TS", PALETTE["amber"], "-."),
                ("degraded_dig9_ts", "Digitized-Fold-9 TS (Proposed)", PALETTE["teal"], "-"),
            ],
        ),
    ]

    for ax, title, entries in panels:
        ax.plot([0, 1], [0, 1], "k:", linewidth=1.2, label="Perfect Calibration")
        for key, lbl, col, ls in entries:
            cr = cal_results[key]
            pts = [b for b in cr["pooled_bins"] if np.isfinite(b["conf"]) and b["n"] >= 5]
            xs = [b["conf"] for b in pts]
            ys = [b["acc"] for b in pts]
            ax.plot(
                xs, ys, linestyle=ls, color=col, linewidth=2.0, marker="o", markersize=4.5,
                label=f"{lbl}\n  (ECE={cr['macro_ece']:.4f}, Brier={cr['macro_brier']:.4f})"
            )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Empirical Positive Frequency")
        ax.set_title(title, pad=8)
        ax.grid(True, linestyle="--", alpha=0.32)
        ax.legend(loc="upper left", fontsize=7.6)

    # Panel C: Summary Bar Chart of Macro ECE & Brier Score across Conditions
    ax3 = axes[2]
    labels = ["Digital\nOracle", "Clean\nRaw", "Clean\nDig-TS", "Mobile\nRaw", "Mobile\nDig-TS"]
    keys = ["digital_clean", "clean_raw", "clean_dig9_ts", "degraded_raw", "degraded_dig9_ts"]
    eces = [cal_results[k]["macro_ece"] for k in keys]
    briers = [cal_results[k]["macro_brier"] for k in keys]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax3.bar(x - w / 2, eces, width=w, color=PALETTE["blue"], label="Macro ECE (↓)")
    b2 = ax3.bar(x + w / 2, briers, width=w, color=PALETTE["teal"], label="Macro Brier Score (↓)")
    for rect in b1:
        h = rect.get_height()
        ax3.text(rect.get_x() + rect.get_width() / 2, h + 0.002, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for rect in b2:
        h = rect.get_height()
        ax3.text(rect.get_x() + rect.get_width() / 2, h + 0.002, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.8)
    ax3.set_ylabel("Calibration Error (Lower is Better)")
    ax3.set_ylim(0, max(max(eces), max(briers)) * 1.24)
    ax3.set_title("C. Macro ECE & Brier Summary", pad=8)
    ax3.yaxis.grid(True, linestyle="--", alpha=0.35)
    ax3.set_axisbelow(True)
    ax3.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "Probability Calibration Under Paper Scanning & Mobile Photo Degradation",
        fontsize=12.5, fontweight="bold", y=0.96
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Stage 3 Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load Stage 1 & Stage 2 outputs
    e2e = np.load(E2E_DIR / "end2end_predictions.npz")
    with open(E2E_DIR / "end2end_benchmark.json", "r", encoding="utf-8") as f:
        e2e_json = json.load(f)
    dig_metrics = pd.read_parquet(DIG_DIR / "digitized_all_metrics.parquet").sort_values("manifest_idx").reset_index(drop=True)
    manifest = pd.read_parquet(MANIFEST_PATH)

    y_all = e2e["y_true"].astype(np.int8)
    strat_fold = e2e["strat_fold"]
    is_deg = e2e["is_degraded"].astype(bool)

    f9 = (strat_fold == 9) & (~is_deg)
    f10_clean = (strat_fold == 10) & (~is_deg)
    f10_deg = (strat_fold == 10) & is_deg
    assert f9.sum() == 2146 and f10_clean.sum() == 2158 and f10_deg.sum() == 500

    p_l34_opt = e2e["layout3x4_opt_probs"]
    p_l34_raw = e2e["layout3x4_opt_probs_raw"]
    p_l34_dig9_ts = e2e["layout3x4_opt_probs_digital9_temp"]
    p_l34_members = e2e["layout3x4_member_probs"]  # (4804, 6, 5)
    ths_f1 = e2e["layout3x4_opt_thresholds"]

    p_digital_3x4 = e2e["digital_l34_masked3x4_probs"]
    p_digital_full = e2e["digital_l34_full10s_probs"]

    # =======================================================================
    # PART 1: End-to-End Digitization-Aware ClassCover Conformal Prediction
    # =======================================================================
    print("[05_uq] Part 1: Running ClassCover Conformal Prediction (1-alpha = 0.90 & 0.85)...")
    cc_results: Dict[str, Any] = {}
    cc_rows: List[Dict[str, Any]] = []
    pred_sets_90_proposed = None
    ths_90_proposed = None

    for alpha in (0.10, 0.15):
        target = round(1.0 - alpha, 2)
        akey = f"alpha_{alpha:.2f}"
        cc_results[akey] = {}

        th_fixed = np.full(5, 0.50, dtype=np.float32)
        th_pooled = fit_pooled_conformal_threshold(p_l34_opt[f9], y_all[f9], target)
        # Naive Digital ClassCover: calibrated on DIGITAL Fold 9 (full 10s & masked 3x4)
        th_digital_cal = fit_classcover_thresholds(p_digital_full[f9], y_all[f9], target, mode="split")
        th_digital3x4_cal = fit_classcover_thresholds(p_digital_3x4[f9], y_all[f9], target, mode="split")
        # Proposed End-to-End Digitized ClassCover (split & PAC Beta delta=0.05)
        th_proposed = fit_classcover_thresholds(p_l34_opt[f9], y_all[f9], target, mode="split")
        th_proposed_pac = fit_classcover_thresholds(p_l34_opt[f9], y_all[f9], target, mode="pac_beta", delta=0.05)

        if abs(alpha - 0.10) < 1e-6:
            ths_90_proposed = th_proposed.copy()
            pred_sets_90_proposed = (p_l34_opt >= th_proposed.reshape(1, -1))

        policy_defs = [
            ("fixed_0.5", th_fixed),
            ("pooled_dig9", th_pooled),
            ("digital_cal_classcover", th_digital_cal),
            ("digital3x4_cal_classcover", th_digital3x4_cal),
            ("proposed_dig_classcover", th_proposed),
            ("proposed_dig_classcover_pac", th_proposed_pac),
        ]

        for sub_name, smask in [("fold10_clean", f10_clean), ("fold10_degraded", f10_deg)]:
            cc_results[akey][sub_name] = {}
            eval_cache = {}
            for pname, th in policy_defs:
                res = evaluate_prediction_sets(y_all[smask], p_l34_opt[smask], th)
                eval_cache[pname] = res
                # Strip private numpy arrays for JSON
                res_json = {k: v for k, v in res.items() if not k.startswith("_")}
                cc_results[akey][sub_name][pname] = res_json

                row = {
                    "target_coverage": target,
                    "subset": sub_name,
                    "policy": pname,
                    "macro_coverage": res["macro_coverage"],
                    "min_class_coverage": res["min_class_coverage"],
                    "all_label_exact_coverage": res["all_label_exact_coverage"],
                    "macro_fpr": res["macro_fpr"],
                    "avg_set_size": res["avg_set_size"],
                    "empty_set_rate": res["empty_set_rate"],
                    "uncertain_ge3_rate": res["uncertain_ge3_rate"],
                }
                for c in CLASSES:
                    row[f"cov_{c}"] = res["per_class"][c]["coverage"]
                    row[f"cov_{c}_ci_lo"] = res["per_class"][c]["ci_lo"]
                    row[f"cov_{c}_ci_hi"] = res["per_class"][c]["ci_hi"]
                    row[f"fpr_{c}"] = res["per_class"][c]["fpr"]
                    row[f"th_{c}"] = res["per_class"][c]["threshold"]
                cc_rows.append(row)

            # Paired Wilcoxon signed-rank tests (per-sample recall & set size)
            wilcoxon_tests = {}
            ref = eval_cache["proposed_dig_classcover"]
            for cmp_name in ("fixed_0.5", "pooled_dig9", "digital_cal_classcover", "proposed_dig_classcover_pac"):
                other = eval_cache[cmp_name]
                diff_rec = ref["_sample_recall"] - other["_sample_recall"]
                diff_sz = ref["_set_sizes"].astype(float) - other["_set_sizes"].astype(float)
                try:
                    w_rec = stats.wilcoxon(diff_rec, zero_method="wilcox") if np.any(diff_rec != 0) else None
                    p_rec = float(w_rec.pvalue) if w_rec is not None else 1.0
                except Exception:
                    p_rec = float("nan")
                try:
                    w_sz = stats.wilcoxon(diff_sz, zero_method="wilcox") if np.any(diff_sz != 0) else None
                    p_sz = float(w_sz.pvalue) if w_sz is not None else 1.0
                except Exception:
                    p_sz = float("nan")
                wilcoxon_tests[f"proposed_vs_{cmp_name}"] = {
                    "mean_recall_diff": float(np.mean(diff_rec)),
                    "wilcoxon_p_recall": p_rec,
                    "mean_set_size_diff": float(np.mean(diff_sz)),
                    "wilcoxon_p_set_size": p_sz,
                }
            cc_results[akey][sub_name]["wilcoxon_tests"] = wilcoxon_tests

            print(f"  [1-a={target:.2f} | {sub_name}]")
            for pname, _ in policy_defs:
                r = cc_results[akey][sub_name][pname]
                c_str = " ".join(f"{c}={r['per_class'][c]['coverage']:.3f}" for c in CLASSES)
                print(
                    f"    {pname:28s} | Macro={r['macro_coverage']:.4f} Min={r['min_class_coverage']:.4f} | "
                    f"|G|={r['avg_set_size']:.3f} FPR={r['macro_fpr']:.4f} | {c_str}"
                )

    # =======================================================================
    # PART 2: Epistemic + Aleatoric Uncertainty & Quality-Gate Abstention
    # =======================================================================
    print("\n[05_uq] Part 2: Computing Inference-Time Uncertainty & Selective Abstention Curves...")
    # 1. Epistemic uncertainty: mean across 5 classes of std across 6 diverse architectures
    u_ens_std = p_l34_members.std(axis=1).mean(axis=1).astype(np.float64)

    # 2. Total uncertainty: mean binary predictive entropy across 5 classes (in bits, [0, 1])
    p_c = np.clip(p_l34_opt.astype(np.float64), 1e-7, 1.0 - 1e-7)
    u_entropy = (-(p_c * np.log2(p_c) + (1.0 - p_c) * np.log2(1.0 - p_c))).mean(axis=1)

    # 3. ClassCover (90%) prediction set size ambiguity
    assert pred_sets_90_proposed is not None
    set_size_90 = pred_sets_90_proposed.sum(axis=1).astype(np.int32)
    # Empty set (0) or >=2 overlapping classes indicate higher clinical ambiguity
    u_set_size = np.where(set_size_90 == 0, 2.5, np.maximum(0.0, set_size_90.astype(np.float64) - 1.0))

    # 4. Digitization quality score (strictly observable at inference time — ZERO ground truth!)
    vfrac = dig_metrics["valid_sample_fraction"].fillna(0.0).values.astype(np.float64)
    n_valid_leads = dig_metrics["n_valid_leads"].fillna(0.0).values.astype(np.float64)
    dig_success = dig_metrics["success"].fillna(False).values.astype(bool)

    # Physical grid anisotropy |mm_x - mm_y| / avg_mm (detects foreshortening / wrinkled grid)
    px_x = dig_metrics["pixel_spacing_x_mm"].fillna(0.0).values.astype(np.float64)
    px_y = dig_metrics["pixel_spacing_y_mm"].fillna(0.0).values.astype(np.float64)
    aspect_err = np.abs(px_x - px_y) / (0.5 * (px_x + px_y) + 1e-6)

    # Perspective tilt / skew directly from Open-ECG-Digitizer detected paper corners (source_points)
    persp_skew = np.zeros(len(dig_metrics), dtype=np.float64)
    for i, sp_str in enumerate(dig_metrics["source_points_json"].fillna("[]").values):
        try:
            pts = np.array(json.loads(sp_str), dtype=np.float64)
            if pts.shape == (4, 2):
                s = pts.sum(axis=1)
                d = np.diff(pts, axis=1).ravel()
                tl, tr, br, bl = pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]
                ang_top = abs(tr[1] - tl[1]) / (abs(tr[0] - tl[0]) + 1e-6)
                ang_bot = abs(br[1] - bl[1]) / (abs(br[0] - bl[0]) + 1e-6)
                ang_l = abs(bl[0] - tl[0]) / (abs(bl[1] - tl[1]) + 1e-6)
                ang_r = abs(br[0] - tr[0]) / (abs(br[1] - tr[1]) + 1e-6)
                persp_skew[i] = ang_top + ang_bot + ang_l + ang_r
            else:
                persp_skew[i] = 1.0
        except Exception:
            persp_skew[i] = 1.0

    # Deficit below nominal 3x4+1R coverage (0.3125 -> threshold 0.305) + missing leads + physical geometry distortion
    vfrac_deficit = np.clip((0.305 - vfrac) / 0.305, 0.0, 1.0)
    lead_deficit = np.clip((12.0 - n_valid_leads) / 12.0, 0.0, 1.0)
    u_dig_valid = (
        3.0 * (~dig_success).astype(np.float64)
        + 2.5 * vfrac_deficit
        + 2.0 * lead_deficit
        + np.clip(aspect_err / 0.015, 0.0, 4.0)
        + np.clip(persp_skew / 0.18, 0.0, 4.0)
    )

    # 5. Combined Calibrated Application Uncertainty Index (z-scored strictly on Fold 9 Clean!)
    def zscore_f9(arr: np.ndarray) -> np.ndarray:
        mu = float(np.mean(arr[f9]))
        sd = float(np.std(arr[f9])) + 1e-8
        return (arr - mu) / sd

    z_ens = zscore_f9(u_ens_std)
    z_ent = zscore_f9(u_entropy)
    z_set = zscore_f9(u_set_size)
    # Physical quality score is already on an intuitive [0, ~3] unit scale (0 = pristine scan, >=1 = degraded/tilted)
    u_app_raw = 0.44 * z_ens + 0.36 * z_ent + 0.12 * z_set + 0.45 * u_dig_valid
    # Map to intuitive [0, 1] calibrated percentile score relative to Fold 9 Clean empirical CDF
    f9_sorted = np.sort(u_app_raw[f9])
    u_app_score = np.searchsorted(f9_sorted, u_app_raw, side="right") / float(len(f9_sorted))
    # Preserve strict tail ordering above 1.0 for severely degraded images
    u_app_rank_score = u_app_raw.copy()

    # Selective prediction curves (1% steps: includes 100%, 95%, 90%, 85%, 80%, 70%, 60%)
    coverages = np.round(np.linspace(1.00, 0.60, 41), 4)
    rng = np.random.default_rng(2026)

    sel_results: Dict[str, Any] = {}
    sel_rows: List[Dict[str, Any]] = []

    for sub_name, smask in [("fold10_clean", f10_clean), ("fold10_degraded", f10_deg)]:
        sel_results[sub_name] = {}
        yt = y_all[smask]
        pr = p_l34_opt[smask]

        # Average 25 random permutations for stable Random Abstention baseline
        rand_curves = []
        rand_aurcs = []
        for r_i in range(25):
            r_u = rng.random(len(yt))
            rc = selective_prediction_curve(yt, pr, ths_f1, r_u, coverages)
            rand_curves.append(rc["curve"])
            rand_aurcs.append(rc["aurc_hamming"])
        avg_rand_curve = []
        for idx_c in range(len(coverages)):
            avg_rand_curve.append({
                "coverage": float(np.mean([rc[idx_c]["coverage"] for rc in rand_curves])),
                "target_coverage": float(coverages[idx_c]),
                "n_kept": int(round(np.mean([rc[idx_c]["n_kept"] for rc in rand_curves]))),
                "macro_auroc": float(np.mean([rc[idx_c]["macro_auroc"] for rc in rand_curves])),
                "macro_f1": float(np.mean([rc[idx_c]["macro_f1"] for rc in rand_curves])),
                "hamming_error": float(np.mean([rc[idx_c]["hamming_error"] for rc in rand_curves])),
                "any_class_error": float(np.mean([rc[idx_c]["any_class_error"] for rc in rand_curves])),
            })
        sel_results[sub_name]["random"] = {
            "aurc_hamming": float(np.mean(rand_aurcs)),
            "curve": avg_rand_curve,
        }

        for uname, uarr in [
            ("u_app_score", u_app_rank_score[smask]),
            ("u_ens_std", u_ens_std[smask]),
            ("u_entropy", u_entropy[smask]),
            ("u_set_size", u_set_size[smask]),
            ("u_dig_valid", u_dig_valid[smask]),
        ]:
            res = selective_prediction_curve(yt, pr, ths_f1, uarr, coverages)
            sel_results[sub_name][uname] = res
            for pt in res["curve"]:
                sel_rows.append({"subset": sub_name, "uncertainty_signal": uname, **pt})

        print(f"  [Selective Abstention | {sub_name}]")
        for uname in ("u_app_score", "u_ens_std", "u_entropy", "u_dig_valid", "random"):
            res = sel_results[sub_name][uname]
            pts = {round(r["target_coverage"], 2): r for r in res["curve"]}
            print(
                f"    {uname:14s} | AURC={res['aurc_hamming']:.4f} | "
                f"100%: AUROC={pts[1.0]['macro_auroc']:.4f} F1={pts[1.0]['macro_f1']:.4f} Err={pts[1.0]['hamming_error']*100:.2f}% | "
                f"90%: AUROC={pts[0.9]['macro_auroc']:.4f} F1={pts[0.9]['macro_f1']:.4f} Err={pts[0.9]['hamming_error']*100:.2f}% | "
                f"85%: AUROC={pts[0.85]['macro_auroc']:.4f} F1={pts[0.85]['macro_f1']:.4f} Err={pts[0.85]['hamming_error']*100:.2f}% | "
                f"80%: AUROC={pts[0.8]['macro_auroc']:.4f} F1={pts[0.8]['macro_f1']:.4f} Err={pts[0.8]['hamming_error']*100:.2f}%"
            )

    # Operating-point triage threshold frozen from Fold 9 Clean (85th & 90th percentile)
    triage_th_90 = float(np.quantile(u_app_rank_score[f9], 0.90))
    triage_th_85 = float(np.quantile(u_app_rank_score[f9], 0.85))
    triage_summary = {
        "fold9_90pct_threshold": triage_th_90,
        "fold9_85pct_threshold": triage_th_85,
        "flag_rate_at_90pct_th": {
            "fold10_clean": float(np.mean(u_app_rank_score[f10_clean] > triage_th_90)),
            "fold10_degraded": float(np.mean(u_app_rank_score[f10_deg] > triage_th_90)),
        },
        "flag_rate_at_85pct_th": {
            "fold10_clean": float(np.mean(u_app_rank_score[f10_clean] > triage_th_85)),
            "fold10_degraded": float(np.mean(u_app_rank_score[f10_deg] > triage_th_85)),
        },
    }

    # Degradation / Low-SNR detection analysis (Fold 10 Clean + Degraded combined)
    f10_both = f10_clean | f10_deg
    y_is_deg = is_deg[f10_both].astype(int)
    snr_f10 = dig_metrics.loc[f10_both, "mean_snr_db"].fillna(-10.0).values
    r_f10 = dig_metrics.loc[f10_both, "mean_pearson_r"].fillna(0.0).values
    y_low_snr10 = (snr_f10 < 10.0).astype(int)
    y_low_snr8 = (snr_f10 < 8.0).astype(int)

    degradation_detection = {}
    for uname, uarr in [
        ("u_app_score", u_app_rank_score[f10_both]),
        ("u_ens_std", u_ens_std[f10_both]),
        ("u_entropy", u_entropy[f10_both]),
        ("u_set_size", u_set_size[f10_both]),
        ("u_dig_valid", u_dig_valid[f10_both]),
    ]:
        sp_snr = stats.spearmanr(uarr, snr_f10)
        sp_r = stats.spearmanr(uarr, r_f10)
        degradation_detection[uname] = {
            "auroc_clean_vs_degraded": float(roc_auc_score(y_is_deg, uarr)),
            "auroc_low_snr_lt10db": float(roc_auc_score(y_low_snr10, uarr)) if 0 < y_low_snr10.sum() < len(y_low_snr10) else float("nan"),
            "auroc_low_snr_lt8db": float(roc_auc_score(y_low_snr8, uarr)) if 0 < y_low_snr8.sum() < len(y_low_snr8) else float("nan"),
            "spearman_vs_snr": float(sp_snr.statistic),
            "spearman_vs_snr_p": float(sp_snr.pvalue),
            "spearman_vs_pearson_r": float(sp_r.statistic),
            "spearman_vs_pearson_r_p": float(sp_r.pvalue),
        }

    print("\n  [Degradation & Low-SNR Detection (Fold 10 Clean + Degraded, N=2,658)]")
    for uname, d in degradation_detection.items():
        print(
            f"    {uname:14s} | AUROC(Clean vs Deg)={d['auroc_clean_vs_degraded']:.4f} | "
            f"AUROC(SNR<10dB)={d['auroc_low_snr_lt10db']:.4f} | "
            f"Spearman(u, SNR)={d['spearman_vs_snr']:+.4f} (p={d['spearman_vs_snr_p']:.2e})"
        )

    # =======================================================================
    # PART 3: Probability Calibration (ECE, Brier, NLL, Reliability Diagrams)
    # =======================================================================
    print("\n[05_uq] Part 3: Computing Probability Calibration (ECE, Brier, NLL)...")
    cal_results = {
        "digital_clean": compute_ece_brier_nll(y_all[f10_clean], p_digital_3x4[f10_clean]),
        "clean_raw": compute_ece_brier_nll(y_all[f10_clean], p_l34_raw[f10_clean]),
        "clean_digital9_ts": compute_ece_brier_nll(y_all[f10_clean], p_l34_dig9_ts[f10_clean]),
        "clean_dig9_ts": compute_ece_brier_nll(y_all[f10_clean], p_l34_opt[f10_clean]),
        "degraded_raw": compute_ece_brier_nll(y_all[f10_deg], p_l34_raw[f10_deg]),
        "degraded_digital9_ts": compute_ece_brier_nll(y_all[f10_deg], p_l34_dig9_ts[f10_deg]),
        "degraded_dig9_ts": compute_ece_brier_nll(y_all[f10_deg], p_l34_opt[f10_deg]),
    }

    cal_rows = []
    for k, cr in cal_results.items():
        row = {"setting": k, "macro_ece": cr["macro_ece"], "pooled_ece": cr["pooled_ece"], "macro_brier": cr["macro_brier"], "macro_nll": cr["macro_nll"]}
        for c in CLASSES:
            row[f"ece_{c}"] = cr["per_class"][c]["ece"]
            row[f"brier_{c}"] = cr["per_class"][c]["brier"]
        cal_rows.append(row)
        print(f"    {k:22s} | Macro ECE={cr['macro_ece']:.4f} | Pooled ECE={cr['pooled_ece']:.4f} | Brier={cr['macro_brier']:.4f} | NLL={cr['macro_nll']:.4f}")

    # =======================================================================
    # PART 4: Save Tables, Per-Sample Uncertainty Parquet, and 4 Figures
    # =======================================================================
    per_sample_df = pd.DataFrame({
        "manifest_idx": np.arange(len(manifest), dtype=np.int32),
        "image_id": manifest["image_id"].values,
        "row_idx": manifest["row_idx"].values,
        "ecg_id": manifest["ecg_id"].values,
        "strat_fold": strat_fold,
        "condition": manifest["condition"].values,
        "u_ens_std": u_ens_std,
        "u_entropy": u_entropy,
        "u_set_size_90": set_size_90,
        "u_dig_valid": u_dig_valid,
        "u_app_raw": u_app_rank_score,
        "u_app_pct": u_app_score,
        "triage_flag_85": (u_app_rank_score > triage_th_85),
        "triage_flag_90": (u_app_rank_score > triage_th_90),
    })
    for c_idx, cname in enumerate(CLASSES):
        per_sample_df[f"y_{cname}"] = y_all[:, c_idx]
        per_sample_df[f"prob_{cname}"] = p_l34_opt[:, c_idx]
        per_sample_df[f"cc90_{cname}"] = pred_sets_90_proposed[:, c_idx]

    per_sample_df.to_parquet(OUT_DIR / "uq_per_sample_scores.parquet", index=False)
    pd.DataFrame(cc_rows).to_csv(OUT_DIR / "uq_classcover_table.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT_DIR / "uq_selective_abstention.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(OUT_DIR / "uq_calibration_table.csv", index=False)

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "classcover": cc_results,
        "selective_abstention": sel_results,
        "triage_operating_points": triage_summary,
        "degradation_detection": degradation_detection,
        "calibration": cal_results,
        "classcover_90_thresholds_proposed": {c: float(t) for c, t in zip(CLASSES, ths_90_proposed)},
    }
    with open(OUT_DIR / "uq_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n[05_uq] Generating 4 publication-quality 300 DPI UQ figures...")
    plot_fig_uq1(e2e_json, OUT_DIR / "fig_uq1_end2end_auroc_comparison.png")
    plot_fig_uq2(cc_results, OUT_DIR / "fig_uq2_classcover_coverage.png")
    plot_fig_uq3(sel_results, OUT_DIR / "fig_uq3_selective_abstention_aurc.png")
    plot_fig_uq4(cal_results, OUT_DIR / "fig_uq4_calibration_reliability.png")

    print(f"[05_uq] DONE in {time.perf_counter() - t0:.2f}s! All outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
