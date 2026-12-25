"""
11_direct_image_baseline.py
---------------------------
MTIC 2027 Optimization Option 3:
  Direct 2D Image-Only SOTA Baselines (NO Digitization Stage!)

Strict Compliance (MTIC/access.md):
  - NEVER uses aimed_physionet2024 --init ecg, fmenegui/cinc_of5, or ECGFounder.
  - Initializes ONLY from public torchvision ImageNet-1K pretrained weights:
      1. convnext_tiny_384      : ConvNeXt-Tiny (IMAGENET1K_V1), 384x384 (matching aimed_physionet2024 family)
      2. convnext_tiny_512x640  : ConvNeXt-Tiny (IMAGENET1K_V1), 512x640 aspect-preserving high-res
      3. resnet50_512x640       : ResNet-50 (IMAGENET1K_V2), 512x640 classic 2D CNN baseline
  - Trained strictly on 6,000 rendered PTB-XL Folds 1-8 paper ECGs (3,000 Clean + 3,000 Degraded).
  - Model selection, ensemble weights, temperatures, F1 & ClassCover thresholds fitted
    STRICTLY on PTB-XL Fold 9 Clean Scans (N=2,146).
  - Evaluated head-to-head vs Proposed Digitization + Layout-Aware 1D Ensemble across ALL 4 benchmarks:
      1. PTB-XL Fold 10 Clean Paper Scans (N=2,158)
      2. PTB-XL Fold 10 Degraded Mobile Photos (N=500)
      3. Chapman-Shaoxing Clean Paper Scans (N=1,000, Zero-Shot Germany->China)
      4. Chapman-Shaoxing Degraded Mobile Photos (N=300, Zero-Shot Germany->China)
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import truststore
truststore.inject_into_ssl()

import argparse
import importlib.util
import json
import math
import random
import sys
import time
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
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tvm

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
EXP_DIR = Path(r"D:\farhanhamzah\static-annava\MTIC\experiments")
TRAIN_SCRIPT = EXP_DIR / "01_train_sota_ptbxl.py"
UQ_SCRIPT = EXP_DIR / "05_mtic_uq_experiments.py"
MODEL_DIR = EXP_DIR / "models"
OPT_DIR = EXP_DIR / "results" / "optimization_ft"
E2E_DIR = EXP_DIR / "results" / "end2end"
CHAP_EXT_DIR = EXP_DIR / "results" / "external_chapman"
OUT_DIR = EXP_DIR / "results" / "direct_image_baseline"

F18_MANIFEST = Path(r"D:\farhanhamzah\ptb-xl\f1_8_paper_corpus\manifest_f1_8_all6000.parquet")
PTBXL_MANIFEST = EXP_DIR / "data_images" / "manifest_images.parquet"
CHAP_MANIFEST = Path(r"D:\farhanhamzah\chapman-shaoxing\data_images\manifest_chapman_images.parquet")

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MODEL_SPECS = [
    {"name": "convnext_tiny_384", "arch": "convnext_tiny", "hw": (384, 384), "bs": 32, "accum": 1, "lr": 1.0e-4},
    {"name": "convnext_tiny_512x640", "arch": "convnext_tiny", "hw": (512, 640), "bs": 16, "accum": 2, "lr": 8.0e-5},
    {"name": "resnet50_512x640", "arch": "resnet50", "hw": (512, 640), "bs": 16, "accum": 2, "lr": 1.5e-4},
]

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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def build_2d_model(arch: str, num_classes: int = 5, pretrained: bool = True) -> nn.Module:
    if arch == "convnext_tiny":
        weights = tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.convnext_tiny(weights=weights)
        in_f = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_f, num_classes)
        return model
    elif arch == "resnet50":
        weights = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = tvm.resnet50(weights=weights)
        in_f = model.fc.in_features
        model.fc = nn.Linear(in_f, num_classes)
        return model
    else:
        raise ValueError(f"Unknown 2D arch: {arch}")


class ECGPaperImageDataset(Dataset):
    def __init__(self, paths: List[str], labels: np.ndarray, hw: Tuple[int, int], training: bool = False):
        self.paths = paths
        self.labels = labels.astype(np.float32)
        self.h, self.w = hw
        self.training = training

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_bgr = cv2.imread(self.paths[idx], cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read image: {self.paths[idx]}")
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA)

        if self.training:
            # Mild clinically valid 2D geometric & photometric augmentations
            if random.random() < 0.65:
                ang = random.uniform(-6.0, 6.0)
                tx = random.uniform(-0.03, 0.03) * self.w
                ty = random.uniform(-0.03, 0.03) * self.h
                sc = random.uniform(0.94, 1.06)
                M = cv2.getRotationMatrix2D((self.w * 0.5, self.h * 0.5), ang, sc)
                M[0, 2] += tx
                M[1, 2] += ty
                img = cv2.warpAffine(img, M, (self.w, self.h), borderMode=cv2.BORDER_REPLICATE)
            if random.random() < 0.5:
                alpha = random.uniform(0.82, 1.18)
                beta = random.uniform(-18.0, 18.0)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            if random.random() < 0.3:
                g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                img = np.stack([g, g, g], axis=-1)
            if random.random() < 0.3:
                noise = np.random.normal(0.0, random.uniform(2.0, 7.0), size=img.shape).astype(np.float32)
                img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            if random.random() < 0.2:
                eh = random.randint(max(8, self.h // 16), max(16, self.h // 8))
                ew = random.randint(max(8, self.w // 16), max(16, self.w // 8))
                y0 = random.randint(0, self.h - eh)
                x0 = random.randint(0, self.w - ew)
                img[y0 : y0 + eh, x0 : x0 + ew] = int(np.median(img))

        x = img.astype(np.float32) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        x_t = torch.from_numpy(np.ascontiguousarray(np.transpose(x, (2, 0, 1))))
        y_t = torch.from_numpy(self.labels[idx])
        return x_t, y_t


@torch.no_grad()
def predict_2d_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    out = []
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(xb).float()
        out.append(lg.cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def train_one_2d(
    spec: Dict[str, Any],
    train_paths: List[str],
    train_y: np.ndarray,
    val_paths: List[str],
    val_y: np.ndarray,
    device: torch.device,
    epochs: int = 14,
    num_workers: int = 4,
    force: bool = False,
) -> Path:
    name = spec["name"]
    ckpt_path = MODEL_DIR / f"direct2d_{name}.pt"
    if ckpt_path.exists() and not force:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "state_dict" in ck and "best_val9_auroc" in ck:
            print(f"  [SKIP] {name:24s} already trained (F9_clean={ck['best_val9_auroc']:.4f})", flush=True)
            return ckpt_path

    set_seed(2027 + hash(name) % 1000)
    hw = tuple(spec["hw"])
    bs = int(spec["bs"])
    accum = int(spec["accum"])
    lr = float(spec["lr"])

    ds_tr = ECGPaperImageDataset(train_paths, train_y, hw=hw, training=True)
    ds_va = ECGPaperImageDataset(val_paths, val_y, hw=hw, training=False)
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0), drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=bs * 2, shuffle=False, num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0))

    model = build_2d_model(spec["arch"], num_classes=5, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    total_opt_steps = max(1, (len(dl_tr) // accum) * epochs)
    warmup_steps = max(1, len(dl_tr) // accum)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = -1.0
    best_ep = 0
    best_state = None
    t0 = time.perf_counter()
    print(f"\n[Direct2D] Training {name} (hw={hw}, bs={bs}x{accum}, lr={lr}, ep={epochs})...", flush=True)

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ep_loss = 0.0
        for step, (xb, yb) in enumerate(dl_tr):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = criterion(logits, yb) / float(accum)
            loss.backward()
            ep_loss += float(loss.item()) * float(accum)
            if (step + 1) % accum == 0 or (step + 1) == len(dl_tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        ep_loss /= len(dl_tr)
        val_logits = predict_2d_logits(model, dl_va, device)
        val_auc = float(roc_auc_score(val_y, val_logits, average="macro"))
        tag = ""
        if val_auc > best_auc:
            best_auc = val_auc
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            tag = " *BEST*"
        print(f"  ep {ep:02d}/{epochs} | loss={ep_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | F9_clean_AUROC={val_auc:.4f}{tag} ({time.perf_counter()-t0:.0f}s)", flush=True)

    payload = {
        "name": name,
        "arch": spec["arch"],
        "hw": list(hw),
        "best_val9_auroc": best_auc,
        "best_epoch": best_ep,
        "train_seconds": round(time.perf_counter() - t0, 2),
        "state_dict": best_state,
    }
    torch.save(payload, ckpt_path)
    del model, optimizer, scheduler, dl_tr, dl_va
    torch.cuda.empty_cache()
    return ckpt_path


def compute_ece_brier(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> Tuple[float, float]:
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


def bootstrap_ci(y_true, probs, thresholds, cluster_ids=None, n_boot=1000, seed=2026):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if cluster_ids is not None:
        mp: Dict[float, List[int]] = {}
        for i, p in enumerate(cluster_ids):
            mp.setdefault(float(p), []).append(i)
        grps = [np.array(v, dtype=np.int64) for v in mp.values()]
        ng = len(grps)
    else:
        grps, ng = None, n

    aucs = np.array(roc_auc_score(y_true, probs, average=None))
    aps = np.array([average_precision_score(y_true[:, c], probs[:, c]) for c in range(5)])
    pb = (probs >= thresholds.reshape(1, -1)).astype(int)
    f1s = np.array([f1_score(y_true[:, c], pb[:, c], zero_division=0) for c in range(5)])
    bm = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([grps[i] for i in rng.integers(0, ng, size=ng)]) if grps is not None else rng.integers(0, n, size=n)
        yt = y_true[idx]
        if np.any(yt.sum(axis=0) == 0) or np.any(yt.sum(axis=0) == len(yt)):
            bm[b] = np.nan
            continue
        bm[b] = float(np.mean(roc_auc_score(yt, probs[idx], average=None)))
    bmv = bm[np.isfinite(bm)]
    return {
        "macro_auroc": float(np.mean(aucs)),
        "ci_lo": float(np.percentile(bmv, 2.5)),
        "ci_hi": float(np.percentile(bmv, 97.5)),
        "macro_auprc": float(np.mean(aps)),
        "macro_f1": float(np.mean(f1s)),
        "per_class_auroc": {CLASSES[c]: float(aucs[c]) for c in range(5)},
    }


def paired_boot_diff(y_true, pa, pb, cluster_ids=None, n_boot=2000, seed=2026):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if cluster_ids is not None:
        mp: Dict[float, List[int]] = {}
        for i, p in enumerate(cluster_ids):
            mp.setdefault(float(p), []).append(i)
        grps = [np.array(v, dtype=np.int64) for v in mp.values()]
        ng = len(grps)
    else:
        grps, ng = None, n
    diff_pt = float(roc_auc_score(y_true, pa, average="macro") - roc_auc_score(y_true, pb, average="macro"))
    bm = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([grps[i] for i in rng.integers(0, ng, size=ng)]) if grps is not None else rng.integers(0, n, size=n)
        yt = y_true[idx]
        if np.any(yt.sum(axis=0) == 0) or np.any(yt.sum(axis=0) == len(yt)):
            bm[b] = np.nan
            continue
        bm[b] = float(roc_auc_score(yt, pa[idx], average="macro") - roc_auc_score(yt, pb[idx], average="macro"))
    bmv = bm[np.isfinite(bm)]
    lo, hi = np.percentile(bmv, [2.5, 97.5])
    p_two = float(min(1.0, 2.0 * min((np.sum(bmv <= 0) + 1) / (len(bmv) + 1), (np.sum(bmv >= 0) + 1) / (len(bmv) + 1))))
    return {"diff": diff_pt, "ci_lo": float(lo), "ci_hi": float(hi), "p_two_sided": p_two}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sota_mod = load_module("mtic_sota_opt3", TRAIN_SCRIPT)
    uq_mod = load_module("mtic_uq_opt3", UQ_SCRIPT)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load manifests & verify zero leakage
    mf_tr = pd.read_parquet(F18_MANIFEST)
    assert (mf_tr["strat_fold"] <= 8).all(), "LEAK: non-F1-8 row in training manifest!"
    mf_ptb = pd.read_parquet(PTBXL_MANIFEST)
    mf_ch = pd.read_parquet(CHAP_MANIFEST)
    assert len(set(mf_tr["patient_id"]) & set(mf_ptb["patient_id"])) == 0, "LEAK: F1-8 overlaps F9/F10!"

    f9_m = ((mf_ptb["strat_fold"] == 9) & (mf_ptb["condition"] == "clean")).values
    f10c_m = ((mf_ptb["strat_fold"] == 10) & (mf_ptb["condition"] == "clean")).values
    f10d_m = ((mf_ptb["strat_fold"] == 10) & (mf_ptb["condition"] == "degraded")).values
    ch_c_m = (mf_ch["condition"].values == "chapman_clean")
    ch_d_m = (mf_ch["condition"].values == "chapman_degraded")

    tr_paths = mf_tr["image_path"].tolist()
    tr_y = mf_tr[CLASSES].values.astype(np.float32)
    f9_paths = mf_ptb.loc[f9_m, "image_path"].tolist()
    f9_y = mf_ptb.loc[f9_m, CLASSES].values.astype(np.int8)
    ptb_all_paths = mf_ptb["image_path"].tolist()
    ptb_all_y = mf_ptb[CLASSES].values.astype(np.int8)
    ptb_pids = mf_ptb["patient_id"].values.astype(np.float64)
    ch_all_paths = mf_ch["image_path"].tolist()
    ch_all_y = mf_ch[CLASSES].values.astype(np.int8)

    # Train all 3 public-ImageNet 2D baselines
    if not args.eval_only:
        for spec in MODEL_SPECS:
            train_one_2d(
                spec, tr_paths, tr_y, f9_paths, f9_y,
                device=device, epochs=args.epochs, num_workers=args.workers, force=args.force,
            )

    # Inference across ALL 4,804 PTB-XL + 1,300 Chapman images
    ptb_logits_all = np.zeros((len(mf_ptb), len(MODEL_SPECS), 5), dtype=np.float32)
    ch_logits_all = np.zeros((len(mf_ch), len(MODEL_SPECS), 5), dtype=np.float32)

    print("\n[Direct2D] Running inference across PTB-XL (4,804) & Chapman (1,300)...", flush=True)
    for m_idx, spec in enumerate(MODEL_SPECS):
        name = spec["name"]
        hw = tuple(spec["hw"])
        bs_eval = int(spec["bs"]) * 2
        ck = torch.load(MODEL_DIR / f"direct2d_{name}.pt", map_location="cpu", weights_only=False)
        model = build_2d_model(spec["arch"], num_classes=5, pretrained=False).to(device)
        model.load_state_dict(ck["state_dict"])

        dl_ptb = DataLoader(ECGPaperImageDataset(ptb_all_paths, ptb_all_y, hw=hw, training=False), batch_size=bs_eval, shuffle=False, num_workers=args.workers, pin_memory=True)
        dl_ch = DataLoader(ECGPaperImageDataset(ch_all_paths, ch_all_y, hw=hw, training=False), batch_size=bs_eval, shuffle=False, num_workers=args.workers, pin_memory=True)
        ptb_logits_all[:, m_idx, :] = predict_2d_logits(model, dl_ptb, device)
        ch_logits_all[:, m_idx, :] = predict_2d_logits(model, dl_ch, device)
        del model
        torch.cuda.empty_cache()

        print(
            f"  [{name:24s}] F9c={roc_auc_score(ptb_all_y[f9_m], ptb_logits_all[f9_m, m_idx], average='macro'):.4f} | "
            f"F10c={roc_auc_score(ptb_all_y[f10c_m], ptb_logits_all[f10c_m, m_idx], average='macro'):.4f} | "
            f"F10d={roc_auc_score(ptb_all_y[f10d_m], ptb_logits_all[f10d_m, m_idx], average='macro'):.4f} | "
            f"ChapC={roc_auc_score(ch_all_y[ch_c_m], ch_logits_all[ch_c_m, m_idx], average='macro'):.4f} | "
            f"ChapD={roc_auc_score(ch_all_y[ch_d_m], ch_logits_all[ch_d_m, m_idx], average='macro'):.4f}",
            flush=True,
        )

    # Fold-9 ensemble weight & calibration for Direct 2D Ensemble
    w_2d = sota_mod.optimize_ensemble_weights_fold9(
        [ptb_logits_all[f9_m, i, :] for i in range(len(MODEL_SPECS))], ptb_all_y[f9_m], seed=42
    )
    ens2d_ptb_l = np.tensordot(ptb_logits_all, w_2d, axes=([1], [0]))
    ens2d_ch_l = np.tensordot(ch_logits_all, w_2d, axes=([1], [0]))

    def cal_f9(pl, cl):
        temps = sota_mod.fit_per_class_temperature(pl[f9_m], ptb_all_y[f9_m])
        pp = sigmoid_np(pl / temps.reshape(1, -1)).astype(np.float32)
        pc = sigmoid_np(cl / temps.reshape(1, -1)).astype(np.float32)
        th_f1 = sota_mod.fit_f1_thresholds(pp[f9_m], ptb_all_y[f9_m])
        th_pac = uq_mod.fit_classcover_thresholds(pp[f9_m], ptb_all_y[f9_m], 0.90, mode="pac_beta", delta=0.05)
        return pp, pc, temps, th_f1, th_pac

    # Load Stage 2 / Option 1 E2E baselines for head-to-head comparison
    e2e_npz = np.load(E2E_DIR / "end2end_predictions.npz", allow_pickle=True)
    opt1_npz = np.load(OPT_DIR / "opt1_ft_predictions.npz", allow_pickle=True)
    opt1_sum = json.loads((OPT_DIR / "opt1_dig_finetune_summary.json").read_text(encoding="utf-8"))

    # Align E2E probabilities across all 4 benchmarks
    e2e_models = {}
    # Naive E2E (full10s_eq)
    e2e_models["naive_e2e_1d"] = (
        e2e_npz["full10s_eq_probs"].astype(np.float32),
        None,
        e2e_npz["full10s_eq_thresholds"].astype(np.float32),
        None,
    )
    # Proposed Pre-FT layout3x4_opt
    p_pre_f9 = e2e_npz["layout3x4_opt_probs"][f9_m]
    e2e_models["proposed_e2e_pre_ft"] = (
        e2e_npz["layout3x4_opt_probs"].astype(np.float32),
        opt1_npz["pre_chap_opt_probs"].astype(np.float32),
        e2e_npz["layout3x4_opt_thresholds"].astype(np.float32),
        uq_mod.fit_classcover_thresholds(p_pre_f9, ptb_all_y[f9_m], 0.90, mode="pac_beta", delta=0.05),
    )
    # Proposed Option 1 Winner (Hybrid / FT)
    e2e_models["proposed_e2e_opt1_best"] = (
        opt1_npz["hyb_ptb_probs"].astype(np.float32),
        opt1_npz["hyb_chap_probs"].astype(np.float32),
        opt1_npz["hyb_f1_ths"].astype(np.float32),
        opt1_npz["hyb_pac90_ths"].astype(np.float32),
    )

    # All Direct-2D entries
    direct_entries = {}
    for m_idx, spec in enumerate(MODEL_SPECS):
        pp, pc, temps, th_f1, th_pac = cal_f9(ptb_logits_all[:, m_idx, :], ch_logits_all[:, m_idx, :])
        direct_entries[spec["name"]] = (pp, pc, th_f1, th_pac)
    pp_ens, pc_ens, temps_ens, th_f1_ens, th_pac_ens = cal_f9(ens2d_ptb_l, ens2d_ch_l)
    direct_entries["direct2d_ensemble"] = (pp_ens, pc_ens, th_f1_ens, th_pac_ens)

    all_compare = {**direct_entries, **e2e_models}
    benchmarks = [
        ("ptbxl_f10_clean", ptb_all_y[f10c_m], ptb_pids[f10c_m], f10c_m, "ptb"),
        ("ptbxl_f10_degraded", ptb_all_y[f10d_m], ptb_pids[f10d_m], f10d_m, "ptb"),
        ("chapman_clean", ch_all_y[ch_c_m], None, ch_c_m, "ch"),
        ("chapman_degraded", ch_all_y[ch_d_m], None, ch_d_m, "ch"),
    ]

    rows = []
    print("\n=== OPTION 3: HEAD-TO-HEAD DIRECT 2D IMAGE-ONLY vs PROPOSED E2E ===")
    for bname, yt, pids, mask, src in benchmarks:
        for mname, (pp, pc, th_f1, th_pac) in all_compare.items():
            pr_full = pp if src == "ptb" else pc
            if pr_full is None:
                continue
            pr = pr_full[mask]
            bm = bootstrap_ci(yt, pr, th_f1, cluster_ids=pids, n_boot=1000, seed=2026)
            ece, brier = compute_ece_brier(yt, pr)
            pac = uq_mod.evaluate_prediction_sets(yt, pr, th_pac) if th_pac is not None else {"macro_coverage": np.nan, "avg_set_size": np.nan}
            rows.append({
                "benchmark": bname, "model": mname, "n": int(len(yt)),
                "macro_auroc": round(bm["macro_auroc"], 4), "ci_lo": round(bm["ci_lo"], 4), "ci_hi": round(bm["ci_hi"], 4),
                "macro_auprc": round(bm["macro_auprc"], 4), "macro_f1": round(bm["macro_f1"], 4),
                "macro_ece": round(ece, 4), "macro_brier": round(brier, 4),
                "pac90_macro_cov": round(pac["macro_coverage"], 4) if np.isfinite(pac["macro_coverage"]) else None,
                "pac90_avg_set": round(pac["avg_set_size"], 3) if np.isfinite(pac["avg_set_size"]) else None,
                **{f"auroc_{c}": round(bm["per_class_auroc"][c], 4) for c in CLASSES},
            })
            print(
                f"  [{bname:18s} | {mname:24s}] AUROC={bm['macro_auroc']:.4f} [{bm['ci_lo']:.4f}-{bm['ci_hi']:.4f}] | "
                f"F1={bm['macro_f1']:.4f} | ECE={ece:.4f} | |G|={pac['avg_set_size']:.2f}"
                if np.isfinite(pac["avg_set_size"]) else
                f"  [{bname:18s} | {mname:24s}] AUROC={bm['macro_auroc']:.4f} [{bm['ci_lo']:.4f}-{bm['ci_hi']:.4f}] | F1={bm['macro_f1']:.4f}"
            )

    # Paired bootstrap tests: Proposed E2E Opt1 Best vs Direct 2D Ensemble & ConvNeXt-Tiny-384
    paired = {}
    for bname, yt, pids, mask, src in benchmarks:
        pr_e2e = (all_compare["proposed_e2e_opt1_best"][0 if src == "ptb" else 1])[mask]
        pr_2de = (all_compare["direct2d_ensemble"][0 if src == "ptb" else 1])[mask]
        pr_cn3 = (all_compare["convnext_tiny_384"][0 if src == "ptb" else 1])[mask]
        paired[f"{bname}__e2e_vs_direct2d_ens"] = paired_boot_diff(yt, pr_e2e, pr_2de, pids)
        paired[f"{bname}__e2e_vs_convnext384"] = paired_boot_diff(yt, pr_e2e, pr_cn3, pids)

    print("\n=== PAIRED BOOTSTRAP TESTS (2,000x): PROPOSED E2E vs DIRECT 2D ===")
    for k, v in paired.items():
        print(f"  {k:44s}: diff={v['diff']:+.4f} [{v['ci_lo']:+.4f}, {v['ci_hi']:+.4f}] p={v['p_two_sided']:.4g}")

    df_res = pd.DataFrame(rows)
    df_res.to_csv(OUT_DIR / "direct2d_vs_e2e_comparison.csv", index=False)
    np.savez_compressed(
        OUT_DIR / "direct2d_predictions.npz",
        models=np.array([s["name"] for s in MODEL_SPECS]),
        w_direct2d=w_2d.astype(np.float32),
        ptb_logits_all=ptb_logits_all,
        ch_logits_all=ch_logits_all,
        ens2d_ptb_probs=pp_ens,
        ens2d_ch_probs=pc_ens,
        ens2d_temps=temps_ens,
        ens2d_f1_ths=th_f1_ens,
        ens2d_pac90_ths=th_pac_ens,
    )
    summary = {
        "weights_direct2d": {s["name"]: float(w) for s, w in zip(MODEL_SPECS, w_2d)},
        "opt1_winner_used": opt1_sum["fold9_winner"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "paired_bootstrap_tests": paired,
        "results": rows,
    }
    (OUT_DIR / "direct2d_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # -----------------------------------------------------------------------
    # 300 DPI Publication Figure (3 Panels)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=300)
    b_keys = ["ptbxl_f10_clean", "ptbxl_f10_degraded", "chapman_clean", "chapman_degraded"]
    b_labels = ["PTB-XL F10\nClean Scan\n(N=2,158)", "PTB-XL F10\nMobile Photo\n(N=500)", "Chapman\nClean Scan*\n(N=1,000)", "Chapman\nMobile Photo*\n(N=300)"]

    # Panel A: Head-to-Head Macro AUROC across all 4 benchmarks
    ax = axes[0]
    x = np.arange(len(b_keys))
    w = 0.20
    plot_models = [
        ("convnext_tiny_384", "ConvNeXt-T 384 (2D)", "#94A3B8"),
        ("direct2d_ensemble", "Direct 2D Ensemble (3-m)", "#D97706"),
        ("proposed_e2e_pre_ft", "Proposed E2E Pre-FT", "#0D9488"),
        ("proposed_e2e_opt1_best", "Proposed E2E Best (Opt1)", "#1B365D"),
    ]
    for i, (mkey, mlab, col) in enumerate(plot_models):
        vals = [df_res[(df_res["benchmark"] == bk) & (df_res["model"] == mkey)]["macro_auroc"].values[0] for bk in b_keys]
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=col, label=mlab, edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(b_labels, fontsize=8.3)
    ymin = max(0.50, min(df_res[df_res["model"].isin([m[0] for m in plot_models])]["macro_auroc"].min() - 0.05, 0.72))
    ax.set_ylim(ymin, 1.00)
    ax.set_ylabel("Macro AUROC")
    ax.set_title("(a) Direct 2D vs Proposed E2E (*Zero-Shot)")
    ax.legend(fontsize=7.3, loc="lower left")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: Per-Class AUROC on Cross-Country Zero-Shot Chapman Clean
    ax = axes[1]
    xc = np.arange(len(CLASSES))
    w3 = 0.25
    for i, (mkey, mlab, col) in enumerate([
        ("direct2d_ensemble", "Direct 2D Ens.", "#D97706"),
        ("proposed_e2e_pre_ft", "E2E Pre-FT", "#0D9488"),
        ("proposed_e2e_opt1_best", "E2E Best (Opt1)", "#1B365D"),
    ]):
        row = df_res[(df_res["benchmark"] == "chapman_clean") & (df_res["model"] == mkey)].iloc[0]
        vals = [row[f"auroc_{c}"] for c in CLASSES]
        bars = ax.bar(xc + (i - 1) * w3, vals, width=w3, color=col, label=mlab, edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(xc)
    ax.set_xticklabels(CLASSES, fontsize=9.5, fontweight="bold")
    ax.set_ylim(min(0.65, ymin), 1.02)
    ax.set_ylabel("Zero-Shot AUROC")
    ax.set_title("(b) Cross-Country Per-Class (China Clean)")
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: ClassCover-PAC Average Prediction Set Size |Γ| (Lower = Sharper Uncertainty)
    ax = axes[2]
    for i, (mkey, mlab, col) in enumerate([
        ("direct2d_ensemble", "Direct 2D Ens.", "#D97706"),
        ("proposed_e2e_pre_ft", "E2E Pre-FT", "#0D9488"),
        ("proposed_e2e_opt1_best", "E2E Best (Opt1)", "#1B365D"),
    ]):
        vals = [df_res[(df_res["benchmark"] == bk) & (df_res["model"] == mkey)]["pac90_avg_set"].values[0] for bk in b_keys]
        bars = ax.bar(x + (i - 1) * w3, vals, width=w3, color=col, label=mlab, edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["PTB-XL\nClean", "PTB-XL\nPhoto", "Chapman\nClean*", "Chapman\nPhoto*"], fontsize=8.6)
    ax.set_ylabel("Avg Prediction Set Size |Γ| (90% PAC)")
    ax.set_title("(c) Conformal Efficiency (Lower = Sharper)")
    ymax_s = df_res[df_res["model"].isin(["direct2d_ensemble", "proposed_e2e_pre_ft", "proposed_e2e_opt1_best"])]["pac90_avg_set"].max()
    ax.set_ylim(0, max(3.6, ymax_s * 1.25))
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    fig.suptitle(
        "Option 3: Direct 2D Image-Only (Public ImageNet, No Digitization) vs Proposed 2-Stage End-to-End Pipeline",
        fontsize=12.2, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig_path = OUT_DIR / "fig_opt3_direct_image_vs_e2e.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Option 3] DONE in {time.perf_counter()-t0:.1f}s! Saved: {fig_path}", flush=True)


if __name__ == "__main__":
    main()
