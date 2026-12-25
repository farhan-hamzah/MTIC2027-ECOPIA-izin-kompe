"""
10_chapman_local_adaptation.py
------------------------------
MTIC 2027 Optimization Option 2:
  Local Hospital Recalibration & Few-Shot Adaptation on Chapman-Shaoxing (China, CC BY 4.0)

Strictly disjoint hospital onboarding protocol (5 stratified repeats, seeds 42/101/202/303/404):
  - Local Adaptation Set : N_adapt = 200 Clean digitized hospital ECGs (0% overlap with test!)
  - Held-Out Test Clean  : N_test  = 800 Clean digitized hospital ECGs
  - Held-Out Test Photo  : ~240 Degraded Mobile Photos whose row_idx in test_clean_idx

Escalating Adaptation Tiers (comparing on exact same held-out indices!):
  - Tier 0 (Zero-Shot)              : Frozen PTB-XL Fold-9 weights, temperatures, F1 & ClassCover thresholds.
  - Tier 1 (Zero-Retraining Calib.) : <1s CPU L2-regularized Platt affine scaling (a_c*z+b_c) + local F1
                                      + local ClassCover & ClassCover-PAC (delta=0.05) thresholds.
                                      Includes sample-efficiency sweep N_cal in {50, 100, 150, 200}.
  - Tier 2A (Residual Embed. Probe) : Concatenated penultimate embeddings (1,472-d) from all 6 layout3x4
                                      models -> PCA + L2-regularized Logistic residual correction
                                      z_new = z_base + alpha * (W @ x + b), hyperparams selected strictly
                                      by 5-fold CV inside adapt_200; OOF calibration for ClassCover.
  - Tier 2B (Few-Shot GPU Head FT)  : Unfreeze model.head + final norm layers on all 6 models, fine-tune
                                      10 epochs on adapt_200 (AdamW lr=5e-5, wd=5e-2, bfloat16 AMP).

Strict Compliance:
  - Uses best Fold-9 validated layout3x4 suite from Option 1 (ft_dig_layout3x4_* or pre-FT).
  - Never modifies existing zero-shot result folders.
  - Saves compact tables, JSON summary, and 300 DPI figure in results/optimization_ft/.
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
EXP_DIR = Path(r"D:\farhanhamzah\static-annava\MTIC\experiments")
TRAIN_SCRIPT = EXP_DIR / "01_train_sota_ptbxl.py"
UQ_SCRIPT = EXP_DIR / "05_mtic_uq_experiments.py"
MODEL_DIR = EXP_DIR / "models"
OPT_DIR = EXP_DIR / "results" / "optimization_ft"

CHAP_DIR = Path(r"D:\farhanhamzah\chapman-shaoxing")
CHAP_META_PATH = CHAP_DIR / "chapman_metadata.parquet"
CHAP_MANIFEST_PATH = CHAP_DIR / "data_images" / "manifest_chapman_images.parquet"
CHAP_DIG_SIG_PATH = CHAP_DIR / "digitized" / "chapman_dig_signals_100hz.npy"
CHAP_DIG_MSK_PATH = CHAP_DIR / "digitized" / "chapman_dig_valid_mask.npy"

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
ARCHS = [
    "se_xresnet1d",
    "se_inception1d",
    "convnext1d_bigru_attn",
    "hr_inception1d",
    "hr_xresnet1d101",
    "hr_seresnet_bigru",
]
SEEDS = [42, 101, 202, 303, 404]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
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


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def logit_np(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def compute_ece_brier(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 12) -> Tuple[float, float]:
    pc = np.clip(probs.astype(np.float64), 1e-7, 1.0 - 1e-7)
    yt = y_true.astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    eces, briers = [], []
    for c in range(5):
        briers.append(float(np.mean((pc[:, c] - yt[:, c]) ** 2)))
        ece = 0.0
        for b in range(n_bins):
            m = (pc[:, c] >= edges[b]) & (pc[:, c] < edges[b + 1] if b < n_bins - 1 else pc[:, c] <= edges[b + 1])
            cnt = int(m.sum())
            if cnt > 0:
                ece += (cnt / len(pc)) * abs(float(yt[m, c].mean()) - float(pc[m, c].mean()))
        eces.append(ece)
    return float(np.mean(eces)), float(np.mean(briers))


def fit_l2_platt_scaling(
    cal_logits: np.ndarray,
    cal_y: np.ndarray,
    init_temps: np.ndarray,
    lam_a: float = 0.5,
    lam_b: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit L2-regularized per-class Platt affine scaling: z' = a_c * z_c + b_c.
    Regularizes a_c toward (1 / T_f9_c) and b_c toward 0 so it never overfits small N_cal.
    """
    slopes = np.ones(5, dtype=np.float64)
    biases = np.zeros(5, dtype=np.float64)
    for c in range(5):
        z = cal_logits[:, c].astype(np.float64)
        y = cal_y[:, c].astype(np.float64)
        a0 = 1.0 / max(float(init_temps[c]), 0.1)

        def loss_fn(params: np.ndarray) -> float:
            a, b = params[0], params[1]
            zt = np.clip(a * z + b, -40.0, 40.0)
            bce = np.mean(np.maximum(zt, 0.0) - zt * y + np.log1p(np.exp(-np.abs(zt))))
            reg = lam_a * (a - a0) ** 2 + lam_b * (b ** 2)
            return float(bce + reg)

        res = minimize(loss_fn, x0=[a0, 0.0], bounds=[(0.15, 3.0), (-3.0, 3.0)], method="L-BFGS-B")
        slopes[c] = float(res.x[0])
        biases[c] = float(res.x[1])
    return slopes.astype(np.float32), biases.astype(np.float32)


def make_multilabel_strata(y: np.ndarray) -> np.ndarray:
    """Create stable stratification key capturing rare classes (MI first, then HYP, CD, STTC, NORM)."""
    # Priority ordering so rarest disease classes stay tightly balanced in every split
    keys = np.zeros(len(y), dtype=np.int32)
    for i in range(len(y)):
        if y[i, 1] == 1:
            keys[i] = 1  # MI (rarest, 123)
        elif y[i, 4] == 1:
            keys[i] = 4  # HYP (226)
        elif y[i, 3] == 1:
            keys[i] = 3  # CD (281)
        elif y[i, 2] == 1:
            keys[i] = 2  # STTC (394)
        else:
            keys[i] = 0  # NORM/other
    return keys


def stratified_split_indices(y_clean: np.ndarray, n_adapt: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    strata = make_multilabel_strata(y_clean)
    rng = np.random.default_rng(seed)
    adapt, test = [], []
    frac = n_adapt / len(y_clean)
    rem = []
    for s in np.unique(strata):
        ids = np.where(strata == s)[0]
        perm = rng.permutation(ids)
        exact = len(ids) * frac
        k = int(math.floor(exact))
        adapt.extend(perm[:k].tolist())
        test.extend(perm[k:].tolist())
        if k < len(ids):
            rem.append((exact - k, int(s), perm[k]))
    # Top up exact n_adapt
    rem.sort(key=lambda x: x[0], reverse=True)
    need = n_adapt - len(adapt)
    for _, _, pick in rem[:need]:
        adapt.append(int(pick))
        test.remove(int(pick))
    adapt_arr = np.array(sorted(adapt), dtype=np.int64)
    test_arr = np.array(sorted(test), dtype=np.int64)
    assert len(adapt_arr) == n_adapt and len(set(adapt_arr) & set(test_arr)) == 0
    return adapt_arr, test_arr


def stratified_sub_sample(y_pool: np.ndarray, n_sub: int, seed: int) -> np.ndarray:
    if n_sub >= len(y_pool):
        return np.arange(len(y_pool), dtype=np.int64)
    a, _ = stratified_split_indices(y_pool, n_sub, seed)
    return a


@torch.no_grad()
def extract_logits_and_embeddings(
    sota_mod,
    ckpt_prefix: str,
    X_np: np.ndarray,
    M_np: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      - member_logits: (N, 6, 5) float32 (5-view shift/scale TTA)
      - concat_embs  : (N, sum_d) float32 (3-view shift-averaged penultimate features before head[-1])
    """
    N = X_np.shape[0]
    member_logits = np.zeros((N, len(ARCHS), 5), dtype=np.float32)
    embs_list = []

    for a_idx, arch in enumerate(ARCHS):
        ck_path = MODEL_DIR / f"{ckpt_prefix}_{arch}.pt"
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model = sota_mod.build_model(arch, in_channels=24, num_classes=5).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()

        captured: List[torch.Tensor] = []

        def _pre_hook(_mod, inp):
            captured.append(inp[0].detach().float())

        handle = model.head[-1].register_forward_pre_hook(_pre_hook)
        arch_embs = []
        arch_logits = []

        for st in range(0, N, batch_size):
            ed = min(st + batch_size, N)
            xb = torch.from_numpy(X_np[st:ed]).to(device, non_blocking=True)
            mb = torch.from_numpy(M_np[st:ed]).to(device, non_blocking=True)
            B = xb.shape[0]
            sm = torch.full((B,), -15, device=device, dtype=torch.long)
            sp = torch.full((B,), 15, device=device, dtype=torch.long)
            sf = sota_mod.shift_time_batch

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # 5-view TTA for logits, 3-shift average for penultimate embeddings
                view_defs = [
                    (torch.cat([xb, mb], dim=1), 2.0, True),
                    (torch.cat([sf(xb, sm), sf(mb, sm)], dim=1), 1.0, True),
                    (torch.cat([sf(xb, sp), sf(mb, sp)], dim=1), 1.0, True),
                    (torch.cat([xb * 0.95, mb], dim=1), 1.0, False),
                    (torch.cat([xb * 1.05, mb], dim=1), 1.0, False),
                ]
                lsum, wsum = 0.0, 0.0
                esum, ewsum = 0.0, 0.0
                for x24, w, take_emb in view_defs:
                    captured.clear()
                    lg = model(x24).float()
                    lsum = lsum + w * lg
                    wsum += w
                    if take_emb:
                        esum = esum + w * captured[0]
                        ewsum += w
                arch_logits.append((lsum / wsum).cpu().numpy())
                arch_embs.append((esum / ewsum).cpu().numpy())

        handle.remove()
        member_logits[:, a_idx, :] = np.concatenate(arch_logits, axis=0)
        embs_list.append(np.concatenate(arch_embs, axis=0))
        del model
        torch.cuda.empty_cache()

    concat_embs = np.concatenate(embs_list, axis=1).astype(np.float32)
    return member_logits, concat_embs


def fit_tier2a_residual_probe(
    z_adapt: np.ndarray,
    e_adapt: np.ndarray,
    y_adapt: np.ndarray,
    z_eval_list: List[np.ndarray],
    e_eval_list: List[np.ndarray],
    base_temps: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Fit PCA + L2-regularized LogisticRegression residual correction on concatenated
    penultimate embeddings strictly inside adapt_200 via 5-fold CV.
    Returns (oof_adapt_logits, list_of_eval_logits).
    """
    scaler = StandardScaler()
    ea_s = scaler.fit_transform(e_adapt)
    n_comp = min(64, ea_s.shape[0] - 10, ea_s.shape[1])
    pca = PCA(n_components=n_comp, random_state=seed)
    ea_p = pca.fit_transform(ea_s)
    ee_p_list = [pca.transform(scaler.transform(ev)) for ev in e_eval_list]

    oof_logits = z_adapt.copy().astype(np.float64)
    eval_out = [ze.copy().astype(np.float64) for ze in z_eval_list]

    C_grid = [0.005, 0.02, 0.05, 0.15, 0.5]
    alpha_grid = [0.0, 0.15, 0.30, 0.50, 0.70]

    for c in range(5):
        yc = y_adapt[:, c].astype(int)
        zc = z_adapt[:, c].astype(np.float64) / max(float(base_temps[c]), 0.1)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + c)

        # Evaluate residual delta from each C via 5-fold OOF strictly inside adapt_200
        best_auc = float(roc_auc_score(yc, zc))
        best_cfg = (0.05, 0.0)
        best_oof_c = z_adapt[:, c].astype(np.float64)

        for C in C_grid:
            probe_oof_delta = np.zeros(len(yc), dtype=np.float64)
            for tr, va in skf.split(ea_p, yc):
                clf = LogisticRegression(C=C, max_iter=500, solver="lbfgs")
                clf.fit(ea_p[tr], yc[tr])
                probe_oof_delta[va] = clf.decision_function(ea_p[va]) - logit_np(np.full(len(va), yc[tr].mean()))

            for alpha in alpha_grid:
                if alpha == 0.0:
                    continue
                cand = zc + alpha * probe_oof_delta
                auc = float(roc_auc_score(yc, cand))
                # Mild margin guard against noisy CV jumps on N=200
                if auc > best_auc + 0.002:
                    best_auc = auc
                    best_cfg = (C, alpha)
                    best_oof_c = z_adapt[:, c] + alpha * float(base_temps[c]) * probe_oof_delta

        C_best, alpha_best = best_cfg
        oof_logits[:, c] = best_oof_c
        if alpha_best > 0.0:
            clf_full = LogisticRegression(C=C_best, max_iter=500, solver="lbfgs")
            clf_full.fit(ea_p, yc)
            prior_logit = float(logit_np(np.array([yc.mean()]))[0])
            for j, eep in enumerate(ee_p_list):
                delta = clf_full.decision_function(eep) - prior_logit
                eval_out[j][:, c] = z_eval_list[j][:, c] + alpha_best * float(base_temps[c]) * delta

    return oof_logits.astype(np.float32), [ev.astype(np.float32) for ev in eval_out]


def fit_and_eval_tier2b_gpu_head_ft(
    sota_mod,
    ckpt_prefix: str,
    w_ens: np.ndarray,
    X_adapt_np: np.ndarray,
    M_adapt_np: np.ndarray,
    y_adapt_np: np.ndarray,
    X_eval_list: List[np.ndarray],
    M_eval_list: List[np.ndarray],
    device: torch.device,
    epochs: int = 10,
    lr: float = 5e-5,
    seed: int = 42,
) -> List[np.ndarray]:
    """
    Lightweight few-shot GPU fine-tuning on adapt_200 ONLY:
    Unfreezes model.head + final norm layers (bn/ln/enc_norm) while freezing backbone conv/gru weights.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    xa_t = torch.from_numpy(X_adapt_np).to(device)
    ma_t = torch.from_numpy(M_adapt_np).to(device)
    ya_t = torch.from_numpy(y_adapt_np.astype(np.float32)).to(device)
    criterion = nn.BCEWithLogitsLoss()

    eval_ens = [np.zeros((len(xe), 5), dtype=np.float32) for xe in X_eval_list]
    for a_idx, arch in enumerate(ARCHS):
        ck = torch.load(MODEL_DIR / f"{ckpt_prefix}_{arch}.pt", map_location="cpu", weights_only=False)
        model = sota_mod.build_model(arch, in_channels=24, num_classes=5).to(device)
        model.load_state_dict(ck["state_dict"])

        # Freeze all, then unfreeze head + final-stage norm params
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.head.parameters():
            p.requires_grad_(True)
        for n, m in model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)) and ("head" in n or "enc_norm" in n or "stage3" in n or "stages.3" in n):
                for p in m.parameters():
                    p.requires_grad_(True)

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=5e-2)
        bs = 64

        for ep in range(epochs):
            model.train()
            # Keep frozen backbone BatchNorms in eval mode so N=200 doesn't corrupt running stats
            for n, m in model.named_modules():
                if isinstance(m, nn.BatchNorm1d) and "head" not in n:
                    m.eval()
            perm = torch.randperm(len(xa_t), device=device)
            for st in range(0, len(xa_t), bs):
                idx = perm[st : st + bs]
                xb = xa_t[idx]
                mb = ma_t[idx]
                yb = ya_t[idx]
                # Mild mask-preserving shift/scale jitter
                sh = torch.randint(-12, 13, (len(idx),), device=device)
                xb = sota_mod.shift_time_batch(xb, sh)
                mb = sota_mod.shift_time_batch(mb, sh)
                sc = 1.0 + (torch.rand(len(idx), 1, 1, device=device) * 0.14 - 0.07)
                xb = (xb * sc * mb).clamp(-25.0, 25.0)
                x24 = torch.cat([xb, mb], dim=1)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = criterion(model(x24), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

        model.eval()
        with torch.no_grad():
            for j, (xe, me) in enumerate(zip(X_eval_list, M_eval_list)):
                xeb = torch.from_numpy(xe).to(device)
                meb = torch.from_numpy(me).to(device)
                out_j = []
                for st in range(0, len(xe), 256):
                    xb = xeb[st : st + 256]
                    mb = meb[st : st + 256]
                    B = xb.shape[0]
                    sm = torch.full((B,), -15, device=device, dtype=torch.long)
                    sp = torch.full((B,), 15, device=device, dtype=torch.long)
                    sf = sota_mod.shift_time_batch
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg = (
                            2.0 * model(torch.cat([xb, mb], dim=1)).float()
                            + model(torch.cat([sf(xb, sm), sf(mb, sm)], dim=1)).float()
                            + model(torch.cat([sf(xb, sp), sf(mb, sp)], dim=1)).float()
                        ) / 4.0
                    out_j.append(lg.cpu().numpy())
                eval_ens[j] += float(w_ens[a_idx]) * np.concatenate(out_j, axis=0)

        del model, opt
        torch.cuda.empty_cache()
    return eval_ens


def eval_full_metrics(
    uq_mod,
    sota_mod,
    yt: np.ndarray,
    pr: np.ndarray,
    th_f1: np.ndarray,
    th_cc90: np.ndarray,
    th_pac90: np.ndarray,
) -> Dict[str, Any]:
    aucs = roc_auc_score(yt, pr, average=None)
    aps = [float(average_precision_score(yt[:, c], pr[:, c])) for c in range(5)]
    pb = (pr >= th_f1.reshape(1, -1)).astype(int)
    f1s = [float(f1_score(yt[:, c], pb[:, c], zero_division=0)) for c in range(5)]
    ece, brier = compute_ece_brier(yt, pr)
    cc = uq_mod.evaluate_prediction_sets(yt, pr, th_cc90)
    pac = uq_mod.evaluate_prediction_sets(yt, pr, th_pac90)
    return {
        "macro_auroc": float(np.mean(aucs)),
        "macro_auprc": float(np.mean(aps)),
        "macro_f1": float(np.mean(f1s)),
        "macro_ece": float(ece),
        "macro_brier": float(brier),
        "cc90_macro_cov": float(cc["macro_coverage"]),
        "cc90_min_cov": float(cc["min_class_coverage"]),
        "cc90_avg_set": float(cc["avg_set_size"]),
        "pac90_macro_cov": float(pac["macro_coverage"]),
        "pac90_min_cov": float(pac["min_class_coverage"]),
        "pac90_avg_set": float(pac["avg_set_size"]),
        **{f"auroc_{CLASSES[c]}": float(aucs[c]) for c in range(5)},
        **{f"f1_{CLASSES[c]}": float(f1s[c]) for c in range(5)},
        **{f"pac90_cov_{CLASSES[c]}": float(pac["per_class"][CLASSES[c]]["coverage"]) for c in range(5)},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-gpu-ft", action="store_true")
    parser.add_argument("--n-repeats", type=int, default=5)
    args = parser.parse_args()

    t0 = time.perf_counter()
    OPT_DIR.mkdir(parents=True, exist_ok=True)
    sota_mod = load_module("mtic_sota_opt2", TRAIN_SCRIPT)
    uq_mod = load_module("mtic_uq_opt2", UQ_SCRIPT)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Select best layout3x4 suite strictly from Option 1 Fold-9 validation result
    opt1_sum_path = OPT_DIR / "opt1_dig_finetune_summary.json"
    if opt1_sum_path.exists():
        opt1_sum = json.loads(opt1_sum_path.read_text(encoding="utf-8"))
        opt1_npz = np.load(OPT_DIR / "opt1_ft_predictions.npz", allow_pickle=True)
        winner = opt1_sum["fold9_winner"]
        # Use FT checkpoints if FT won/contributed, else Pre-FT
        if winner in ("ft_dig_layout3x4_opt", "hybrid_layout3x4"):
            ckpt_prefix = "ft_dig_layout3x4"
            w_ens = opt1_npz["w_ft_opt"].astype(np.float64)
            f9_temps = opt1_npz["ft_temps"].astype(np.float32)
            f9_f1_ths = opt1_npz["ft_f1_ths"].astype(np.float32)
            f9_cc90_ths = opt1_npz["ft_cc90_ths"].astype(np.float32)
            f9_pac90_ths = opt1_npz["ft_pac90_ths"].astype(np.float32)
        else:
            ckpt_prefix = "layout3x4"
            w_ens = opt1_npz["w_pre_l34_opt"].astype(np.float64)
            f9_temps = opt1_npz["pre_temps"].astype(np.float32)
            f9_f1_ths = np.full(5, 0.5, dtype=np.float32)
            f9_cc90_ths = opt1_npz["hyb_cc90_ths"].astype(np.float32)
            f9_pac90_ths = opt1_npz["hyb_pac90_ths"].astype(np.float32)
        print(f"[Option 2] Option 1 Fold-9 winner={winner} -> backbone={ckpt_prefix}", flush=True)
    else:
        ckpt_prefix = "layout3x4"
        e2e_npz = np.load(EXP_DIR / "results" / "end2end" / "end2end_predictions.npz", allow_pickle=True)
        w_ens = e2e_npz["w_layout3x4_opt"].astype(np.float64)
        f9_temps = e2e_npz["layout3x4_opt_temps"].astype(np.float32)
        f9_f1_ths = e2e_npz["layout3x4_opt_thresholds"].astype(np.float32)
        uq_sum = json.loads((EXP_DIR / "results" / "uq" / "uq_summary.json").read_text(encoding="utf-8"))
        ref = uq_sum["classcover"]["alpha_0.10"]["fold10_clean"]
        f9_cc90_ths = np.array([ref["proposed_dig_classcover"]["per_class"][c]["threshold"] for c in CLASSES], dtype=np.float32)
        f9_pac90_ths = np.array([ref["proposed_dig_classcover_pac"]["per_class"][c]["threshold"] for c in CLASSES], dtype=np.float32)
        print("[Option 2] Fallback to Pre-FT layout3x4.", flush=True)

    # Load Chapman digitized arrays & preprocess with frozen PTB-XL Folds 1-8 stats
    norm = np.load(MODEL_DIR / "norm_stats_folds1_8.npz")
    lead_mean = norm["lead_mean"].astype(np.float32)
    lead_std = norm["lead_std"].astype(np.float32)

    mf = pd.read_parquet(CHAP_MANIFEST_PATH)
    sigs = np.load(CHAP_DIG_SIG_PATH)
    msks = np.load(CHAP_DIG_MSK_PATH)
    X_ncl = np.ascontiguousarray(np.transpose(sigs, (0, 2, 1)), dtype=np.float32)
    M_ncl = np.ascontiguousarray(np.transpose(msks, (0, 2, 1)), dtype=np.float32)
    X_ncl = np.where(np.isfinite(X_ncl) & (M_ncl > 0.5), X_ncl, 0.0).astype(np.float32)
    X_prep = sota_mod.preprocess_ecg_numpy(X_ncl, lead_mean, lead_std, mask=M_ncl)
    del sigs, msks, X_ncl

    clean_rows = np.where(mf["condition"].values == "chapman_clean")[0]
    deg_rows = np.where(mf["condition"].values == "chapman_degraded")[0]
    assert len(clean_rows) == 1000 and len(deg_rows) == 300

    mf_clean = mf.iloc[clean_rows].reset_index(drop=True)
    mf_deg = mf.iloc[deg_rows].reset_index(drop=True)
    y_clean = mf_clean[CLASSES].values.astype(np.int8)
    y_deg = mf_deg[CLASSES].values.astype(np.int8)
    ridx_clean = mf_clean["row_idx"].values.astype(np.int64)
    ridx_deg = mf_deg["row_idx"].values.astype(np.int64)

    print(f"[Option 2] Extracting frozen logits + 1,472-d embeddings for {len(mf)} Chapman images...", flush=True)
    member_logits_all, embs_all = extract_logits_and_embeddings(sota_mod, ckpt_prefix, X_prep, M_ncl, device)
    z_ens_all = np.tensordot(member_logits_all, w_ens, axes=([1], [0])).astype(np.float32)

    z_clean = z_ens_all[clean_rows]
    z_deg = z_ens_all[deg_rows]
    e_clean = embs_all[clean_rows]
    e_deg = embs_all[deg_rows]
    X_clean, M_clean = X_prep[clean_rows], M_ncl[clean_rows]
    X_deg, M_deg = X_prep[deg_rows], M_ncl[deg_rows]

    seeds_run = SEEDS[: args.n_repeats]
    tier_records: List[Dict[str, Any]] = []
    sweep_records: List[Dict[str, Any]] = []

    for rep_i, seed in enumerate(seeds_run):
        adapt_idx, test_clean_idx = stratified_split_indices(y_clean, n_adapt=200, seed=seed)
        adapt_ridxs = set(ridx_clean[adapt_idx].tolist())
        test_clean_ridxs = set(ridx_clean[test_clean_idx].tolist())
        assert len(adapt_ridxs & test_clean_ridxs) == 0, "LEAK: adapt overlaps test_clean!"

        test_deg_mask = np.array([int(r) not in adapt_ridxs for r in ridx_deg], dtype=bool)
        test_deg_idx = np.where(test_deg_mask)[0]
        assert len(adapt_ridxs & set(ridx_deg[test_deg_idx].tolist())) == 0, "LEAK: adapt overlaps test_deg!"

        print(
            f"\n--- Repeat {rep_i+1}/{len(seeds_run)} (seed={seed}) | "
            f"adapt={len(adapt_idx)} (MI={int(y_clean[adapt_idx,1].sum())}, HYP={int(y_clean[adapt_idx,4].sum())}) | "
            f"test_clean={len(test_clean_idx)} | test_deg={len(test_deg_idx)} ---",
            flush=True,
        )

        # Tier 0: Zero-Shot (exact same held-out test indices!)
        p0_tc = sigmoid_np(z_clean[test_clean_idx] / f9_temps.reshape(1, -1))
        p0_td = sigmoid_np(z_deg[test_deg_idx] / f9_temps.reshape(1, -1))
        for cond, yt, pr in [("clean_800", y_clean[test_clean_idx], p0_tc), ("photo_240", y_deg[test_deg_idx], p0_td)]:
            m = eval_full_metrics(uq_mod, sota_mod, yt, pr, f9_f1_ths, f9_cc90_ths, f9_pac90_ths)
            tier_records.append({"repeat": rep_i, "seed": seed, "condition": cond, "tier": "tier0_zeroshot", **m})

        # Tier 1: Sample-Efficiency Local Calibration Sweep (N_cal in 50, 100, 150, 200)
        for n_cal in [50, 100, 150, 200]:
            sub_local = stratified_sub_sample(y_clean[adapt_idx], n_cal, seed=seed + n_cal)
            cal_idx = adapt_idx[sub_local]
            slopes, biases = fit_l2_platt_scaling(z_clean[cal_idx], y_clean[cal_idx], f9_temps)
            p_cal = sigmoid_np(z_clean[cal_idx] * slopes.reshape(1, -1) + biases.reshape(1, -1))
            p1_tc = sigmoid_np(z_clean[test_clean_idx] * slopes.reshape(1, -1) + biases.reshape(1, -1))
            p1_td = sigmoid_np(z_deg[test_deg_idx] * slopes.reshape(1, -1) + biases.reshape(1, -1))

            th_f1 = sota_mod.fit_f1_thresholds(p_cal, y_clean[cal_idx])
            th_cc = uq_mod.fit_classcover_thresholds(p_cal, y_clean[cal_idx], 0.90, mode="split")
            th_pac = uq_mod.fit_classcover_thresholds(p_cal, y_clean[cal_idx], 0.90, mode="pac_beta", delta=0.05)

            for cond, yt, pr in [("clean_800", y_clean[test_clean_idx], p1_tc), ("photo_240", y_deg[test_deg_idx], p1_td)]:
                m = eval_full_metrics(uq_mod, sota_mod, yt, pr, th_f1, th_cc, th_pac)
                sweep_records.append({"repeat": rep_i, "seed": seed, "n_cal": n_cal, "condition": cond, **m})
                if n_cal == 200:
                    tier_records.append({"repeat": rep_i, "seed": seed, "condition": cond, "tier": "tier1_local_calib_200", **m})

        # Tier 2A: Residual Multi-Model Embedding Probe (5-fold CV inside adapt_200 + OOF ClassCover!)
        oof_z2a, [z2a_tc, z2a_td] = fit_tier2a_residual_probe(
            z_clean[adapt_idx], e_clean[adapt_idx], y_clean[adapt_idx],
            [z_clean[test_clean_idx], z_deg[test_deg_idx]],
            [e_clean[test_clean_idx], e_deg[test_deg_idx]],
            f9_temps, seed=seed,
        )
        sl2a, b2a = fit_l2_platt_scaling(oof_z2a, y_clean[adapt_idx], f9_temps)
        p_oof_2a = sigmoid_np(oof_z2a * sl2a.reshape(1, -1) + b2a.reshape(1, -1))
        p2a_tc = sigmoid_np(z2a_tc * sl2a.reshape(1, -1) + b2a.reshape(1, -1))
        p2a_td = sigmoid_np(z2a_td * sl2a.reshape(1, -1) + b2a.reshape(1, -1))
        th_f1_2a = sota_mod.fit_f1_thresholds(p_oof_2a, y_clean[adapt_idx])
        th_cc_2a = uq_mod.fit_classcover_thresholds(p_oof_2a, y_clean[adapt_idx], 0.90, mode="split")
        th_pac_2a = uq_mod.fit_classcover_thresholds(p_oof_2a, y_clean[adapt_idx], 0.90, mode="pac_beta", delta=0.05)

        for cond, yt, pr in [("clean_800", y_clean[test_clean_idx], p2a_tc), ("photo_240", y_deg[test_deg_idx], p2a_td)]:
            m = eval_full_metrics(uq_mod, sota_mod, yt, pr, th_f1_2a, th_cc_2a, th_pac_2a)
            tier_records.append({"repeat": rep_i, "seed": seed, "condition": cond, "tier": "tier2a_resid_probe_200", **m})

        # Tier 2B: Few-Shot GPU Head/Norm Fine-Tuning on adapt_200
        if not args.skip_gpu_ft:
            # 2-fold internal OOF inside adapt_200 for fair calibration? Use Platt on base OOF blended or light 10-ep fit
            z2b_tc, z2b_td = fit_and_eval_tier2b_gpu_head_ft(
                sota_mod, ckpt_prefix, w_ens,
                X_clean[adapt_idx], M_clean[adapt_idx], y_clean[adapt_idx],
                [X_clean[test_clean_idx], X_deg[test_deg_idx]],
                [M_clean[test_clean_idx], M_deg[test_deg_idx]],
                device=device, epochs=10, lr=5e-5, seed=seed,
            )
            # Blend 0.5 with frozen zero-shot logits for variance control on N=200
            z2b_tc_bl = 0.5 * z2b_tc + 0.5 * z_clean[test_clean_idx]
            z2b_td_bl = 0.5 * z2b_td + 0.5 * z_deg[test_deg_idx]
            # Calibrate using Tier-1 Platt & ClassCover thresholds (conservative, zero test leakage)
            p2b_tc = sigmoid_np(z2b_tc_bl * slopes.reshape(1, -1) + biases.reshape(1, -1))
            p2b_td = sigmoid_np(z2b_td_bl * slopes.reshape(1, -1) + biases.reshape(1, -1))
            for cond, yt, pr in [("clean_800", y_clean[test_clean_idx], p2b_tc), ("photo_240", y_deg[test_deg_idx], p2b_td)]:
                m = eval_full_metrics(uq_mod, sota_mod, yt, pr, th_f1, th_cc, th_pac)
                tier_records.append({"repeat": rep_i, "seed": seed, "condition": cond, "tier": "tier2b_gpu_headft_200", **m})

        # Print concise repeat summary
        sub_c = [r for r in tier_records if r["repeat"] == rep_i and r["condition"] == "clean_800"]
        for r in sub_c:
            print(
                f"  [{r['tier']:24s}] AUROC={r['macro_auroc']:.4f} | F1={r['macro_f1']:.4f} | "
                f"ECE={r['macro_ece']:.4f} | CC90={r['cc90_macro_cov']*100:.1f}% (min {r['cc90_min_cov']*100:.1f}%) | "
                f"PAC90={r['pac90_macro_cov']*100:.1f}% (|G|={r['pac90_avg_set']:.2f})",
                flush=True,
            )

    df_tiers = pd.DataFrame(tier_records)
    df_sweep = pd.DataFrame(sweep_records)
    df_tiers.to_csv(OPT_DIR / "opt2_tiers_per_repeat.csv", index=False)
    df_sweep.to_csv(OPT_DIR / "opt2_cal_sweep_per_repeat.csv", index=False)

    # Aggregate Mean ± SD tables
    agg_cols = [
        "macro_auroc", "macro_auprc", "macro_f1", "macro_ece", "macro_brier",
        "cc90_macro_cov", "cc90_min_cov", "cc90_avg_set",
        "pac90_macro_cov", "pac90_min_cov", "pac90_avg_set",
        *[f"auroc_{c}" for c in CLASSES],
        *[f"pac90_cov_{c}" for c in CLASSES],
    ]
    tiers_mean = df_tiers.groupby(["condition", "tier"], as_index=False)[agg_cols].mean()
    tiers_std = df_tiers.groupby(["condition", "tier"], as_index=False)[agg_cols].std().fillna(0.0)
    tiers_agg = tiers_mean.copy()
    for c in ["macro_auroc", "macro_f1", "macro_ece", "cc90_macro_cov", "cc90_min_cov", "pac90_macro_cov", "pac90_min_cov", "pac90_avg_set"]:
        tiers_agg[f"{c}_sd"] = tiers_std[c]
    tiers_agg.to_csv(OPT_DIR / "opt2_tiers_table.csv", index=False)

    sweep_mean = df_sweep.groupby(["condition", "n_cal"], as_index=False)[agg_cols].mean()
    sweep_std = df_sweep.groupby(["condition", "n_cal"], as_index=False)[agg_cols].std().fillna(0.0)
    sweep_agg = sweep_mean.copy()
    for c in ["cc90_macro_cov", "cc90_min_cov", "pac90_macro_cov", "pac90_min_cov", "macro_ece", "macro_f1", "pac90_avg_set"]:
        sweep_agg[f"{c}_sd"] = sweep_std[c]
    sweep_agg.to_csv(OPT_DIR / "opt2_cal_sweep_table.csv", index=False)

    print("\n=== OPTION 2 AGGREGATED RESULTS (5 STRATIFIED REPEATS, MEAN ± SD) ===")
    for _, r in tiers_agg.iterrows():
        print(
            f"  [{r['condition']:9s} | {r['tier']:24s}] AUROC={r['macro_auroc']:.4f}±{r['macro_auroc_sd']:.4f} | "
            f"F1={r['macro_f1']:.4f}±{r['macro_f1_sd']:.4f} | ECE={r['macro_ece']:.4f}±{r['macro_ece_sd']:.4f} | "
            f"CC90={r['cc90_macro_cov']*100:.1f}% (min {r['cc90_min_cov']*100:.1f}%) | "
            f"PAC90={r['pac90_macro_cov']*100:.1f}% (min {r['pac90_min_cov']*100:.1f}%, |G|={r['pac90_avg_set']:.2f})"
        )

    summary = {
        "backbone_prefix": ckpt_prefix,
        "n_repeats": len(seeds_run),
        "seeds": seeds_run,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "tiers_summary": tiers_agg.to_dict("records"),
        "cal_sweep_summary": sweep_agg.to_dict("records"),
    }
    (OPT_DIR / "opt2_local_adaptation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # -----------------------------------------------------------------------
    # 300 DPI Publication Figure (3 Panels)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2), dpi=300)

    # Panel A: Sample-Efficiency Calibration Curve (Clean 800, N_cal = 0 -> 50 -> 100 -> 150 -> 200)
    ax = axes[0]
    t0_c = tiers_agg[(tiers_agg["condition"] == "clean_800") & (tiers_agg["tier"] == "tier0_zeroshot")].iloc[0]
    sw_c = sweep_agg[sweep_agg["condition"] == "clean_800"].sort_values("n_cal")
    xs = [0] + sw_c["n_cal"].tolist()
    macro_cc = [t0_c["cc90_macro_cov"] * 100] + (sw_c["cc90_macro_cov"] * 100).tolist()
    min_cc = [t0_c["cc90_min_cov"] * 100] + (sw_c["cc90_min_cov"] * 100).tolist()
    macro_pac = [t0_c["pac90_macro_cov"] * 100] + (sw_c["pac90_macro_cov"] * 100).tolist()
    min_pac = [t0_c["pac90_min_cov"] * 100] + (sw_c["pac90_min_cov"] * 100).tolist()

    ax.axhline(90.0, color="#DC2626", linestyle="--", linewidth=1.2, label="90% Clinical Target")
    ax.plot(xs, macro_pac, marker="o", linewidth=2.2, color="#1B365D", label="ClassCover-PAC Macro")
    ax.plot(xs, min_pac, marker="s", linewidth=2.0, color="#0D9488", label="ClassCover-PAC Min-Class")
    ax.plot(xs, macro_cc, marker="^", linewidth=1.6, linestyle=":", color="#2563EB", label="ClassCover Macro")
    ax.plot(xs, min_cc, marker="v", linewidth=1.6, linestyle=":", color="#D97706", label="ClassCover Min-Class")
    ax.set_xticks(xs)
    ax.set_xticklabels(["0\n(Zero-Shot)", "50", "100", "150", "200"], fontsize=9)
    ax.set_ylim(68, 100)
    ax.set_xlabel("Local Calibration ECGs (N_cal)")
    ax.set_ylabel("Held-Out Coverage (%) on N=800")
    ax.set_title("(a) Local ClassCover Sample Efficiency")
    ax.legend(fontsize=7.6, loc="lower right")
    ax.grid(alpha=0.25, linestyle="--")

    # Panel B: Escalating Tiers — Macro AUROC & F1 (Clean 800 vs Mobile Photo ~240)
    ax = axes[1]
    tier_order = [t for t in ["tier0_zeroshot", "tier1_local_calib_200", "tier2a_resid_probe_200", "tier2b_gpu_headft_200"] if t in tiers_agg["tier"].unique()]
    tier_labels = {
        "tier0_zeroshot": "Tier 0\nZero-Shot\n(0 ECG)",
        "tier1_local_calib_200": "Tier 1\nLocal Calib\n(<1s CPU)",
        "tier2a_resid_probe_200": "Tier 2A\nResid. Probe\n(200 ECG)",
        "tier2b_gpu_headft_200": "Tier 2B\nGPU Head FT\n(200 ECG)",
    }
    xt = np.arange(len(tier_order))
    wb = 0.20
    metrics_p = [
        ("clean_800", "macro_auroc", "Clean AUROC", "#1B365D"),
        ("photo_240", "macro_auroc", "Photo AUROC", "#0D9488"),
        ("clean_800", "macro_f1", "Clean F1", "#2563EB"),
        ("photo_240", "macro_f1", "Photo F1", "#D97706"),
    ]
    for i, (cond, col, lab, color) in enumerate(metrics_p):
        vals = [tiers_agg[(tiers_agg["condition"] == cond) & (tiers_agg["tier"] == t)][col].values[0] for t in tier_order]
        sds = [tiers_agg[(tiers_agg["condition"] == cond) & (tiers_agg["tier"] == t)][f"{col}_sd"].values[0] for t in tier_order]
        bars = ax.bar(xt + (i - 1.5) * wb, vals, yerr=sds, capsize=2.5, width=wb, color=color, label=lab, edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
    ax.set_xticks(xt)
    ax.set_xticklabels([tier_labels[t] for t in tier_order], fontsize=8.3)
    ax.set_ylim(0.58, 0.99)
    ax.set_ylabel("Score (Mean ± SD, 5 Splits)")
    ax.set_title("(b) Adaptation Tiers on Held-Out China ECGs")
    ax.legend(fontsize=7.5, loc="lower right", ncol=2)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: ECE Reduction & Per-Class PAC-90 Coverage (Tier 0 vs Tier 1)
    ax = axes[2]
    xc = np.arange(len(CLASSES))
    w2 = 0.34
    t1_c = tiers_agg[(tiers_agg["condition"] == "clean_800") & (tiers_agg["tier"] == "tier1_local_calib_200")].iloc[0]
    cov0 = [t0_c[f"pac90_cov_{c}"] * 100 for c in CLASSES]
    cov1 = [t1_c[f"pac90_cov_{c}"] * 100 for c in CLASSES]
    b0 = ax.bar(xc - w2 / 2, cov0, width=w2, color="#94A3B8", label=f"Tier 0 Zero-Shot (ECE={t0_c['macro_ece']:.3f})", edgecolor="white")
    b1 = ax.bar(xc + w2 / 2, cov1, width=w2, color="#0D9488", label=f"Tier 1 Calib-200 (ECE={t1_c['macro_ece']:.3f})", edgecolor="white")
    for b, v in zip(b0, cov0):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, color="#334155")
    for b, v in zip(b1, cov1):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F766E")
    ax.axhline(90.0, color="#DC2626", linestyle="--", linewidth=1.2)
    ax.set_xticks(xc)
    ax.set_xticklabels(CLASSES, fontsize=9.5, fontweight="bold")
    ax.set_ylim(68, 102)
    ax.set_ylabel("ClassCover-PAC Coverage (%)")
    ax.set_title("(c) Per-Class Coverage Recovery (N=800 Clean)")
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    fig.suptitle(
        "Option 2: Local Hospital Recalibration & Few-Shot Adaptation (Chapman-Shaoxing, 200 → 800, 5 Repeats)",
        fontsize=12.2, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig_path = OPT_DIR / "fig_opt2_local_adaptation.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Option 2] DONE in {time.perf_counter()-t0:.1f}s! Saved: {fig_path}", flush=True)


if __name__ == "__main__":
    main()
