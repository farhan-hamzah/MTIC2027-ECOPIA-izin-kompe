"""
06_mtic_xai_experiments.py
--------------------------
MTIC Stage 4: Application-Driven Explainable AI (XAI) for End-to-End Paper ECGs.

1. Multi-Method ECG Attribution on Digitized Signals (6-model layout3x4 ensemble):
   - Integrated Gradients (IG, 24-step midpoint quadrature, baseline = zero-signal
     with identical validity mask!)
   - Input x Gradient (IxG, 6-model ensemble)
   - 1D Grad-CAM (CNN members: se_xresnet1d, se_inception1d, hr_inception1d)
   - All attributions strictly masked to valid digitized regions.
2. Quantitative Faithfulness Evaluation (250 stratified Fold 10 Clean positive cases,
   50 per superclass: NORM, MI, STTC, CD, HYP):
   - Deletion AUC (lower = better) vs Random Deletion baseline
   - Insertion AUC (higher = better) vs Random Insertion baseline
   - Lead-Occlusion Faithfulness Spearman Correlation (IG lead mass vs true prob drop)
   - Disease x 12-Lead Clinical Attribution Matrix
3. Application-Ready 300 DPI Visual Case Cards (back-projecting digitized IG saliency
   directly onto the ORIGINAL 3x4 paper ECG image / degraded mobile photo!):
   - case_card_1_MI.png
   - case_card_2_STTC.png
   - case_card_3_CD.png
   - case_card_4_HYP.png
   - case_card_5_multilabel.png
   - case_card_6_degraded_abstain.png
   - fig_xai1_faithfulness_curves.png
   - fig_xai2_lead_importance_heatmap.png
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from scipy.ndimage import gaussian_filter1d
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
EXP_DIR = Path(r"D:\farhanhamzah\static-annava\MTIC\experiments")
TRAIN_SCRIPT = EXP_DIR / "01_train_sota_ptbxl.py"
MODEL_DIR = EXP_DIR / "models"
DIG_DIR = EXP_DIR / "results" / "digitization"
E2E_DIR = EXP_DIR / "results" / "end2end"
UQ_DIR = EXP_DIR / "results" / "uq"
OUT_DIR = EXP_DIR / "results" / "xai"

MANIFEST_PATH = EXP_DIR / "data_images" / "manifest_images.parquet"
PTBXL_SIGNAL_PATH = Path(r"D:\farhanhamzah\ptb-xl\X_100hz_float32.npy")

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
CLASS_FULL = {
    "NORM": "Normal ECG",
    "MI": "Myocardial Infarction",
    "STTC": "ST/T Change",
    "CD": "Conduction Disturbance",
    "HYP": "Hypertrophy",
}
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_TO_IDX = {l: i for i, l in enumerate(LEAD_NAMES)}
LEAD_COL_WINDOW = {
    "I": (0, 250), "II": (0, 250), "III": (0, 250),
    "aVR": (250, 500), "aVL": (250, 500), "aVF": (250, 500),
    "V1": (500, 750), "V2": (500, 750), "V3": (500, 750),
    "V4": (750, 1000), "V5": (750, 1000), "V6": (750, 1000),
}
ARCHS = [
    "se_xresnet1d",
    "se_inception1d",
    "convnext1d_bigru_attn",
    "hr_inception1d",
    "hr_xresnet1d101",
    "hr_seresnet_bigru",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_train_module():
    spec = importlib.util.spec_from_file_location("mtic_sota_xai", str(TRAIN_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mtic_sota_xai"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Differentiable 6-Model Layout3x4 Ensemble Wrapper
# ---------------------------------------------------------------------------

class Layout3x4Ensemble(nn.Module):
    """Wraps all 6 layout3x4 architectures with frozen Fold-9 weights & temperatures."""

    def __init__(
        self,
        sota_mod,
        weights: np.ndarray,
        temperatures: np.ndarray,
        device: torch.device,
    ):
        super().__init__()
        self.models = nn.ModuleList()
        for arch in ARCHS:
            ckpt = torch.load(MODEL_DIR / f"layout3x4_{arch}.pt", map_location="cpu", weights_only=False)
            m = sota_mod.build_model(arch, in_channels=24, num_classes=5)
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.models.append(m)
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))
        self.register_buffer("temps", torch.tensor(temperatures, dtype=torch.float32))
        self.to(device)
        self.eval()

    def forward_logits(self, x_sig: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x24 = torch.cat([x_sig, mask], dim=1)
        out = 0.0
        for w, m in zip(self.weights, self.models):
            out = out + w * m(x24)
        return out

    def forward_probs(self, x_sig: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(x_sig, mask)
        return torch.sigmoid(logits / self.temps.view(1, -1))


# ---------------------------------------------------------------------------
# Attribution Methods (IG, Input x Gradient, 1D Grad-CAM)
# ---------------------------------------------------------------------------

def compute_integrated_gradients(
    ens: Layout3x4Ensemble,
    x_np: np.ndarray,
    m_np: np.ndarray,
    target_class: int,
    device: torch.device,
    n_steps: int = 24,
) -> np.ndarray:
    """
    Integrated Gradients on 6-model layout3x4 ensemble:
      Baseline = zero signal with IDENTICAL validity mask m_np.
      Batches all n_steps midpoint alphas in a single GPU pass.
    Returns signed attribution of shape (12, 1000) float32, masked to valid regions.
    """
    alphas = torch.linspace(0.5 / n_steps, 1.0 - 0.5 / n_steps, n_steps, device=device).view(n_steps, 1, 1)
    x_t = torch.from_numpy(x_np).to(device).unsqueeze(0)  # (1, 12, 1000)
    m_t = torch.from_numpy(m_np).to(device).unsqueeze(0).expand(n_steps, -1, -1)

    x_interp = (x_t * alphas).detach().requires_grad_(True)

    # Disable cuDNN RNN kernel during backward so BiGRU supports exact eval-mode gradients!
    with torch.backends.cudnn.flags(enabled=False):
        logits = ens.forward_logits(x_interp, m_t)
        target_sum = logits[:, target_class].sum()
        grads = torch.autograd.grad(target_sum, x_interp, retain_graph=False, create_graph=False)[0]

    avg_grad = grads.mean(dim=0)  # (12, 1000)
    ig = (x_t.squeeze(0) * avg_grad * m_t[0]).detach().cpu().numpy().astype(np.float32)
    return ig


def compute_input_x_grad(
    ens: Layout3x4Ensemble,
    x_np: np.ndarray,
    m_np: np.ndarray,
    target_class: int,
    device: torch.device,
) -> np.ndarray:
    """Input x Gradient on the 6-model ensemble, masked to valid regions."""
    x_t = torch.from_numpy(x_np).to(device).unsqueeze(0).detach().requires_grad_(True)
    m_t = torch.from_numpy(m_np).to(device).unsqueeze(0)
    with torch.backends.cudnn.flags(enabled=False):
        logits = ens.forward_logits(x_t, m_t)
        grads = torch.autograd.grad(logits[0, target_class], x_t)[0]
    ixg = (x_t.squeeze(0) * grads.squeeze(0) * m_t.squeeze(0)).detach().cpu().numpy().astype(np.float32)
    return ixg


def compute_gradcam_1d_cnn(
    ens: Layout3x4Ensemble,
    x_np: np.ndarray,
    m_np: np.ndarray,
    target_class: int,
    device: torch.device,
) -> np.ndarray:
    """
    1D Grad-CAM averaged across the 3 pure-CNN layout3x4 members:
      - se_xresnet1d (index 0, final stage: stages)
      - se_inception1d (index 1, final stage: stages[-1][-1])
      - hr_inception1d (index 3, final stage: stages[-1][-1])
    Temporal Grad-CAM is weighted per-lead by valid-lead input gradient energy so it
    produces a full (12, 1000) attribution map compatible with lead-time faithfulness!
    """
    cnn_specs = [
        (0, ens.models[0].stages),
        (1, ens.models[1].stages[-1][-1]),
        (3, ens.models[3].stages[-1][-1]),
    ]
    x_t = torch.from_numpy(x_np).to(device).unsqueeze(0).detach().requires_grad_(True)
    m_t = torch.from_numpy(m_np).to(device).unsqueeze(0)
    x24 = torch.cat([x_t, m_t], dim=1)

    cam_acc = np.zeros((1000,), dtype=np.float32)
    lead_grad_acc = np.zeros((12, 1000), dtype=np.float32)
    w_sum = 0.0

    for m_idx, target_layer in cnn_specs:
        acts = []
        grads = []

        def fwd_hook(_mod, _inp, out):
            acts.append(out)

        def bwd_hook(_mod, _gin, gout):
            grads.append(gout[0])

        h1 = target_layer.register_forward_hook(fwd_hook)
        h2 = target_layer.register_full_backward_hook(bwd_hook)
        try:
            x_cur = x_t.detach().clone().requires_grad_(True)
            logits = ens.models[m_idx](torch.cat([x_cur, m_t], dim=1))
            score = logits[0, target_class]
            ens.models[m_idx].zero_grad(set_to_none=True)
            score.backward()

            a = acts[0].detach()  # (1, C, T')
            g = grads[0].detach()  # (1, C, T')
            alpha = g.mean(dim=-1, keepdim=True)  # (1, C, 1)
            cam = F.relu((alpha * a).sum(dim=1, keepdim=True))  # (1, 1, T')
            cam_up = F.interpolate(cam, size=1000, mode="linear", align_corners=False).squeeze().cpu().numpy()
            if cam_up.max() > 1e-8:
                cam_up = cam_up / cam_up.max()

            inp_g = x_cur.grad.detach().squeeze(0).abs().cpu().numpy()
            w = float(ens.weights[m_idx].item())
            cam_acc += w * cam_up
            lead_grad_acc += w * inp_g
            w_sum += w
        finally:
            h1.remove()
            h2.remove()

    cam_1d = cam_acc / max(w_sum, 1e-6)  # (1000,)
    # Smooth per-lead gradient envelope (25-sample window) to modulate 1D Grad-CAM per lead
    lead_env = np.stack([gaussian_filter1d(lead_grad_acc[l], sigma=8.0) for l in range(12)], axis=0)
    gcam_map = (cam_1d[None, :] * lead_env * m_np).astype(np.float32)
    return gcam_map


# ---------------------------------------------------------------------------
# Faithfulness: Deletion AUC, Insertion AUC, Lead-Occlusion Spearman
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_deletion_insertion(
    ens: Layout3x4Ensemble,
    x_np: np.ndarray,
    m_np: np.ndarray,
    attr_map: np.ndarray,
    target_class: int,
    fracs: np.ndarray,
    device: torch.device,
    patch_len: int = 25,
    random_seed: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate Deletion & Insertion probability curves over valid 0.25s (25-sample)
    lead-time patches. Batches all fracs in ONE GPU forward pass!
    """
    n_patches_per_lead = 1000 // patch_len
    valid_patches: List[Tuple[int, int, int, float]] = []
    abs_attr = np.abs(attr_map) * m_np

    for l in range(12):
        for p in range(n_patches_per_lead):
            s0 = p * patch_len
            s1 = s0 + patch_len
            if m_np[l, s0:s1].sum() >= 5.0:
                score = float(abs_attr[l, s0:s1].sum() / max(m_np[l, s0:s1].sum(), 1.0))
                valid_patches.append((l, s0, s1, score))

    n_vp = len(valid_patches)
    if random_seed is not None:
        rng = np.random.default_rng(random_seed)
        order = rng.permutation(n_vp)
    else:
        scores = np.array([vp[3] for vp in valid_patches], dtype=np.float64)
        order = np.argsort(-scores, kind="mergesort")  # highest importance first

    K = len(fracs)
    x_del = np.repeat(x_np[None, :, :], K, axis=0)
    m_del = np.repeat(m_np[None, :, :], K, axis=0)
    x_ins = np.zeros((K, 12, 1000), dtype=np.float32)
    m_ins = np.zeros((K, 12, 1000), dtype=np.float32)

    for fi, frac in enumerate(fracs):
        k_top = int(round(frac * n_vp))
        top_idx = order[:k_top]
        for idx in top_idx:
            l, s0, s1, _ = valid_patches[idx]
            x_del[fi, l, s0:s1] = 0.0
            m_del[fi, l, s0:s1] = 0.0
            x_ins[fi, l, s0:s1] = x_np[l, s0:s1]
            m_ins[fi, l, s0:s1] = m_np[l, s0:s1]

    # Single batched GPU pass for both deletion & insertion
    x_cat = torch.from_numpy(np.concatenate([x_del, x_ins], axis=0)).to(device)
    m_cat = torch.from_numpy(np.concatenate([m_del, m_ins], axis=0)).to(device)
    probs = ens.forward_probs(x_cat, m_cat)[:, target_class].cpu().numpy()
    return probs[:K], probs[K:]


@torch.no_grad()
def evaluate_lead_occlusion(
    ens: Layout3x4Ensemble,
    x_np: np.ndarray,
    m_np: np.ndarray,
    target_class: int,
    device: torch.device,
) -> np.ndarray:
    """
    Mask each of the 12 leads individually (signal=0, mask=0) and measure actual
    target-class probability drop: p(full) - p(without lead l).
    """
    x_batch = np.repeat(x_np[None, :, :], 13, axis=0)
    m_batch = np.repeat(m_np[None, :, :], 13, axis=0)
    for l in range(12):
        x_batch[l + 1, l, :] = 0.0
        m_batch[l + 1, l, :] = 0.0
    probs = ens.forward_probs(
        torch.from_numpy(x_batch).to(device),
        torch.from_numpy(m_batch).to(device),
    )[:, target_class].cpu().numpy()
    base_p = probs[0]
    drops = base_p - probs[1:]  # (12,)
    return drops.astype(np.float32)


# ---------------------------------------------------------------------------
# Back-Projection of IG Saliency onto Original Paper ECG Photo
# ---------------------------------------------------------------------------

def render_paper_overlay(
    image_path: str,
    lead_boxes_json: str,
    row_y_centers_json: str,
    px_per_mv: float,
    sig_mv: np.ndarray,
    valid_mask: np.ndarray,
    attr_map: np.ndarray,
    is_degraded: bool,
    source_points_json: str,
    top_lead_name: str,
) -> np.ndarray:
    """
    Back-project the (12, 1000) digitized IG saliency directly onto the original
    paper ECG image (RGB uint8) using lead_boxes_json (and perspective homography
    via Open-ECG-Digitizer source_points for tilted/wrinkled mobile photos!).
    """
    orig_rgb = np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    H, W = orig_rgb.shape[:2]

    lead_boxes = json.loads(lead_boxes_json)
    row_centers = json.loads(row_y_centers_json)

    # Smooth |IG| saliency per lead (sigma=3 samples = 30 ms) and normalize to [0, 1]
    sal = np.abs(attr_map) * valid_mask
    sal_sm = np.stack([gaussian_filter1d(sal[l], sigma=3.0) for l in range(12)], axis=0)
    vmax = float(np.percentile(sal_sm[valid_mask > 0.5], 99.5)) if np.any(valid_mask > 0.5) else 1.0
    sal_norm = np.clip(sal_sm / max(vmax, 1e-8), 0.0, 1.0)

    # Build clean-coordinate heatmap canvas (same W x H as canonical render)
    heat_canvas = np.zeros((H, W), dtype=np.float32)

    row_map = {
        "I": 0, "aVR": 0, "V1": 0, "V4": 0,
        "II": 1, "aVL": 1, "V2": 1, "V5": 1,
        "III": 2, "aVF": 2, "V3": 2, "V6": 2,
    }

    def paint_trace_heat(box: List[float], y_center: float, lead_idx: int, s0: int, s1: int) -> None:
        x0, y0, x1, y1 = box
        n_seg = s1 - s0
        xs = np.linspace(x0, x1, n_seg)
        vals = sal_norm[lead_idx, s0:s1]
        trace_mv = np.clip(sig_mv[lead_idx, s0:s1], -2.4, 2.4)
        ys = y_center - trace_mv * px_per_mv
        band_half = max(14, int(round(0.32 * (y1 - y0))))
        for k in range(n_seg):
            v = float(vals[k])
            if v < 0.16:
                continue
            cx = int(round(xs[k]))
            cy = int(round(ys[k]))
            rx = max(4, int(round((x1 - x0) / n_seg * 1.4)))
            ry = band_half
            xa, xb = max(0, cx - rx), min(W, cx + rx + 1)
            ya, yb = max(0, cy - ry), min(H, cy + ry + 1)
            if xb <= xa or yb <= ya:
                continue
            # Vertical Gaussian falloff around actual ECG trace for crisp beat localization
            yy = np.arange(ya, yb, dtype=np.float32) - cy
            profile = np.exp(-0.5 * (yy / (ry * 0.52)) ** 2) * v
            heat_canvas[ya:yb, xa:xb] = np.maximum(heat_canvas[ya:yb, xa:xb], profile[:, None])

    for lname, (s0, s1) in LEAD_COL_WINDOW.items():
        if lname in lead_boxes:
            paint_trace_heat(lead_boxes[lname], row_centers[row_map[lname]], LEAD_TO_IDX[lname], s0, s1)
    if "II_rhythm" in lead_boxes:
        paint_trace_heat(lead_boxes["II_rhythm"], row_centers[3], LEAD_TO_IDX["II"], 0, 1000)

    # Highlight box for top contributing lead in clean coords
    top_box_poly = None
    if top_lead_name in lead_boxes:
        bx0, by0, bx1, by1 = lead_boxes[top_lead_name]
        top_box_poly = np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=np.float32)

    # If degraded mobile photo, warp clean heatmap & box using Open-ECG-Digitizer source_points!
    if is_degraded and source_points_json and source_points_json != "[]":
        try:
            pts = np.array(json.loads(source_points_json), dtype=np.float32)
            if pts.shape == (4, 2):
                # Order 4 corners consistently as [TL, TR, BR, BL]
                s = pts.sum(axis=1)
                d = np.diff(pts, axis=1).ravel()
                ordered = np.array([
                    pts[np.argmin(s)],
                    pts[np.argmin(d)],
                    pts[np.argmax(s)],
                    pts[np.argmax(d)],
                ], dtype=np.float32)
                # Note: Open-ECG-Digitizer's source_points are in (x, y) or (y, x)?
                # Check aspect ratio: W > H (1980 > 1530). If max col0 < max col1, swap!
                if ordered[:, 0].max() < ordered[:, 1].max() and W > H:
                    pts_xy = pts[:, ::-1]
                    s = pts_xy.sum(axis=1)
                    d = np.diff(pts_xy, axis=1).ravel()
                    ordered = np.array([
                        pts_xy[np.argmin(s)],
                        pts_xy[np.argmin(d)],
                        pts_xy[np.argmax(s)],
                        pts_xy[np.argmax(d)],
                    ], dtype=np.float32)
                src_clean = np.array([[0, 0], [W, 0], [W, H], [0, H]], dtype=np.float32)
                H_warp = cv2.getPerspectiveTransform(src_clean, ordered)
                heat_canvas = cv2.warpPerspective(heat_canvas, H_warp, (W, H), flags=cv2.INTER_LINEAR)
                if top_box_poly is not None:
                    top_box_poly = cv2.perspectiveTransform(top_box_poly[None, :, :], H_warp)[0]
        except Exception:
            pass

    # Blend smooth translucent warm heatmap (YlOrRd) onto paper ECG image
    cmap = plt.get_cmap("YlOrRd")
    heat_rgba = cmap(heat_canvas)  # (H, W, 4) float in [0, 1]
    alpha = np.clip((heat_canvas - 0.14) / 0.86, 0.0, 1.0) * 0.62
    out = orig_rgb.astype(np.float32) * (1.0 - alpha[:, :, None]) + (heat_rgba[:, :, :3] * 255.0) * alpha[:, :, None]
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    # Draw crisp blue border around #1 contributing lead
    if top_box_poly is not None:
        pts_int = np.round(top_box_poly).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(out_u8, [pts_int], isClosed=True, color=(29, 78, 216), thickness=5, lineType=cv2.LINE_AA)

    return out_u8


# ---------------------------------------------------------------------------
# Visual Case Card Generator (Application-Ready 300 DPI)
# ---------------------------------------------------------------------------

def save_case_card(
    out_path: Path,
    case_title: str,
    overlay_rgb: np.ndarray,
    gt_sig_mv: np.ndarray,
    dig_sig_mv: np.ndarray,
    valid_mask: np.ndarray,
    attr_ig: np.ndarray,
    probs: np.ndarray,
    cc90_thresholds: np.ndarray,
    cc90_set: np.ndarray,
    y_true: np.ndarray,
    primary_class: int,
    uq_row: pd.Series,
    dig_row: pd.Series,
) -> None:
    """Create a polished clinical application case card combining XAI + UQ + Triage."""
    # Compute fair per-valid-sample lead importance (%)
    lead_imp = np.zeros(12, dtype=np.float64)
    for l in range(12):
        cnt = max(float(valid_mask[l].sum()), 1.0)
        lead_imp[l] = float((np.abs(attr_ig[l]) * valid_mask[l]).sum() / cnt)
    lead_imp_pct = 100.0 * lead_imp / max(lead_imp.sum(), 1e-8)
    top_leads = np.argsort(-lead_imp_pct)
    top1_idx = int(top_leads[0])
    top1_name = LEAD_NAMES[top1_idx]

    fig = plt.figure(figsize=(16.2, 10.4), dpi=300)
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.55, 1.0],
        height_ratios=[1.75, 1.0],
        wspace=0.16, hspace=0.25,
        left=0.055, right=0.975, top=0.91, bottom=0.06,
    )

    # Header Title Banner
    flagged = bool(uq_row["triage_flag_90"])
    status_txt = "FLAG: RETAKE PHOTO / REFER CARDIOLOGIST" if flagged else "AUTO-ACCEPT: HIGH CLINICAL CONFIDENCE"
    status_col = "#B91C1C" if flagged else "#0F766E"
    fig.text(0.055, 0.955, f"MTIC Clinical ECG AI — {case_title}", fontsize=14.0, fontweight="bold", color="#0F172A")
    fig.text(
        0.975, 0.955, f"  {status_txt}  ",
        fontsize=10.5, fontweight="bold", color="white", ha="right", va="center",
        bbox={"boxstyle": "round,pad=0.38", "fc": status_col, "ec": "none"},
    )

    # Panel A (Top-Left): Paper ECG with Back-Projected IG Saliency Overlay
    ax_img = fig.add_subplot(gs[0, 0])
    ax_img.imshow(overlay_rgb)
    ax_img.set_xticks([])
    ax_img.set_yticks([])
    for sp in ax_img.spines.values():
        sp.set_visible(True)
        sp.set_color("#CBD5E1")
        sp.set_linewidth(1.2)
    cond_lbl = "Degraded Mobile Photo" if str(uq_row["condition"]) == "degraded" else "Clean 3×4 Scan"
    ax_img.set_title(
        f"A. Back-Projected IG ({CLASSES[primary_class]}) — Top Lead: {top1_name} [{cond_lbl}]",
        fontsize=10.3, pad=6,
    )

    # Add compact horizontal colorbar inside bottom-right corner of image
    sm = plt.cm.ScalarMappable(cmap="YlOrRd", norm=plt.Normalize(vmin=0, vmax=1))
    cax = ax_img.inset_axes([0.74, 0.025, 0.24, 0.032])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.set_ticklabels(["Low", "Med", "High IG"])
    cb.ax.tick_params(labelsize=7.5, colors="#0F172A")
    cax.set_facecolor("white")

    # Panel B (Top-Right): Clinical Decision Card (Probabilities + ClassCover 90% + UQ)
    gs_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.25, 1.0], hspace=0.30)
    ax_prob = fig.add_subplot(gs_right[0])
    y_pos = np.arange(len(CLASSES))[::-1]
    colors_bar = ["#1D4ED8" if cc90_set[i] else "#94A3B8" for i in range(5)]
    bars = ax_prob.barh(y_pos, probs, height=0.58, color=colors_bar, edgecolor="white", linewidth=0.8)

    # Plot ClassCover 90% per-class thresholds
    for i, yp in enumerate(y_pos):
        th = cc90_thresholds[i]
        ax_prob.plot([th, th], [yp - 0.34, yp + 0.34], color="#DC2626", linewidth=2.0)
        gt_mark = " [GT]" if y_true[i] == 1 else ""
        in_set = " ∈ Γ₉₀" if cc90_set[i] else ""
        ax_prob.text(
            min(probs[i] + 0.02, 0.99), yp,
            f"{probs[i]*100:.1f}%{in_set}{gt_mark}",
            va="center", ha="left", fontsize=8.8,
            fontweight="bold" if (cc90_set[i] or y_true[i] == 1) else "normal",
            color="#0F172A",
        )

    ax_prob.set_yticks(y_pos)
    ax_prob.set_yticklabels(CLASSES, fontsize=10, fontweight="bold")
    ax_prob.set_xlim(0.0, 1.38)
    ax_prob.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_prob.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_prob.xaxis.grid(True, linestyle="--", alpha=0.35)
    ax_prob.set_axisbelow(True)
    ax_prob.set_title("B. Predicted Risk & ClassCover 90% Set (Red Line = τ₉₀)", fontsize=10.5, pad=6)

    # Panel B2: Structured UQ & Quality-Gate Clinical Summary Box
    ax_card = fig.add_subplot(gs_right[1])
    ax_card.axis("off")
    cc_names = [CLASSES[i] for i in range(5) if cc90_set[i]]
    gt_names = [CLASSES[i] for i in range(5) if y_true[i] == 1]
    cc_str = "{" + ", ".join(cc_names) + "}" if cc_names else "∅ (Empty — Ambiguous)"
    gt_str = ", ".join(gt_names) if gt_names else "None"

    box_bg = "#FEF2F2" if flagged else "#F0FDFA"
    box_ec = "#DC2626" if flagged else "#0D9488"
    rect = FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.03,rounding_size=0.04",
                          fc=box_bg, ec=box_ec, lw=1.6, transform=ax_card.transAxes)
    ax_card.add_patch(rect)

    lines = [
        ("CLINICAL UQ & QUALITY-GATE CARD", 10.2, "bold", box_ec),
        (f"ECG ID: {int(uq_row['ecg_id'])}   |   Ground Truth: {gt_str}", 9.2, "bold", "#0F172A"),
        (f"90% Conformal Set Γ(x):  {cc_str}   (|Γ| = {int(uq_row['u_set_size_90'])})", 9.1, "bold", "#1E3A8A"),
        (f"Epistemic Std (6 Archs): {uq_row['u_ens_std']:.4f}   |   Entropy: {uq_row['u_entropy']:.3f} bits", 8.9, "normal", "#1E293B"),
        (f"Digitization Quality:  layout={dig_row['layout_name']}  |  SNR={dig_row['mean_snr_db']:.1f} dB  |  r={dig_row['mean_pearson_r']:.3f}", 8.9, "normal", "#1E293B"),
        (f"App Uncertainty Index:  {uq_row['u_app_pct']*100:.1f}th pct (Fold-9 Clean scale)", 9.0, "bold", "#0F172A"),
        (f"Triage Action:  {'ABSTAIN — Photo/signal uncertainty high; retake or refer!' if flagged else 'ACCEPT — High confidence; ready for clinician review.'}", 9.0, "bold", box_ec),
    ]
    ys = np.linspace(0.87, 0.11, len(lines))
    for (txt, fs, fw, col), yv in zip(lines, ys):
        ax_card.text(0.04, yv, txt, fontsize=fs, fontweight=fw, color=col, va="center", transform=ax_card.transAxes)

    # Panel C (Bottom-Left): Zoom-in Waveform on #1 Most Salient Lead (Digitized vs Ground Truth + IG band)
    ax_wave = fig.add_subplot(gs[1, 0])
    s0, s1 = LEAD_COL_WINDOW[top1_name]
    t_sec = np.arange(s0, s1) / 100.0
    gt_seg = gt_sig_mv[top1_idx, s0:s1] - np.median(gt_sig_mv[top1_idx, s0:s1])
    dig_seg = dig_sig_mv[top1_idx, s0:s1]
    vm_seg = valid_mask[top1_idx, s0:s1] > 0.5
    if np.any(vm_seg):
        dig_seg = np.where(vm_seg, dig_seg - np.median(dig_seg[vm_seg]), np.nan)

    sal_seg = gaussian_filter1d(np.abs(attr_ig[top1_idx, s0:s1]) * valid_mask[top1_idx, s0:s1], sigma=2.5)
    sal_seg = sal_seg / max(float(sal_seg.max()), 1e-8)

    ymin = float(np.nanmin([np.nanmin(gt_seg), np.nanmin(dig_seg)])) - 0.25
    ymax = float(np.nanmax([np.nanmax(gt_seg), np.nanmax(dig_seg)])) + 0.25
    # Shaded IG saliency vertical ribbons behind waveform
    ax_wave.imshow(
        sal_seg[None, :], aspect="auto", cmap="YlOrRd", alpha=0.52,
        extent=[t_sec[0], t_sec[-1], ymin, ymax], origin="lower", vmin=0.1, vmax=1.0,
    )
    ax_wave.plot(t_sec, gt_seg, color="#64748B", linewidth=1.3, linestyle="--", label="PTB-XL Digital Ground Truth")
    ax_wave.plot(t_sec, dig_seg, color="#0F172A", linewidth=1.8, label="Open-ECG-Digitizer Signal")
    ax_wave.set_xlim(t_sec[0], t_sec[-1])
    ax_wave.set_ylim(ymin, ymax)
    ax_wave.set_xlabel("Time Window (seconds)")
    ax_wave.set_ylabel("Amplitude (mV)")
    r_lead = dig_row.get(f"r_{top1_name}", np.nan)
    snr_lead = dig_row.get(f"snr_{top1_name}", np.nan)
    ax_wave.set_title(
        f"C. Most Salient Lead Zoom-In: Lead {top1_name} (Lead r = {r_lead:.3f}, SNR = {snr_lead:.1f} dB) + IG Heatband",
        fontsize=10.5, pad=6,
    )
    ax_wave.grid(True, linestyle=":", alpha=0.45)
    ax_wave.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # Panel D (Bottom-Right): Top-6 Lead Contribution Bar Chart
    ax_lead = fig.add_subplot(gs[1, 1])
    top6 = top_leads[:6][::-1]
    l_names = [LEAD_NAMES[i] for i in top6]
    l_vals = [lead_imp_pct[i] for i in top6]
    l_cols = ["#1D4ED8" if i == top1_idx else "#3B82F6" for i in top6]
    ax_lead.barh(np.arange(6), l_vals, height=0.60, color=l_cols, edgecolor="white")
    for idx_b, v in enumerate(l_vals):
        ax_lead.text(v + 0.5, idx_b, f"{v:.1f}%", va="center", ha="left", fontsize=9.0, fontweight="bold")
    ax_lead.set_yticks(np.arange(6))
    ax_lead.set_yticklabels([f"Lead {ln}" for ln in l_names], fontsize=9.5, fontweight="bold")
    ax_lead.set_xlim(0, max(l_vals) * 1.25)
    ax_lead.set_xlabel("Normalized Lead Attribution Share (%)")
    ax_lead.set_title(f"D. Top-6 Lead Contributions for {CLASSES[primary_class]}", fontsize=10.5, pad=6)
    ax_lead.xaxis.grid(True, linestyle="--", alpha=0.35)
    ax_lead.set_axisbelow(True)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Quantitative XAI Plots (Faithfulness Curves + Disease x Lead Heatmap)
# ---------------------------------------------------------------------------

def plot_faithfulness_curves(
    fracs: np.ndarray,
    curves: Dict[str, Dict[str, np.ndarray]],
    aucs: Dict[str, Dict[str, float]],
    lead_occ_corrs: Dict[str, List[float]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9))
    fig.subplots_adjust(wspace=0.26, top=0.81, bottom=0.16, left=0.055, right=0.985)

    methods = [
        ("ig", "Ensemble Integrated Gradients (Proposed)", "#2563EB", "-", 2.4),
        ("ixg", "Ensemble Input × Gradient", "#0D9488", "--", 1.9),
        ("gradcam", "1D Grad-CAM (CNN Ensemble)", "#7C3AED", "-.", 1.8),
        ("random", "Random Baseline (3 Seeds)", "#64748B", ":", 1.7),
    ]
    pct = fracs * 100.0

    # Panel A: Deletion Curve (Lower AUC = Better)
    ax = axes[0]
    for mkey, lbl, col, ls, lw in methods:
        mean_c = curves[mkey]["del_mean"]
        se_c = curves[mkey]["del_se"]
        auc_v = aucs[mkey]["deletion_auc"]
        ax.plot(pct, mean_c, label=f"{lbl}\n  (Del AUC = {auc_v:.3f} ↓)", color=col, linestyle=ls, linewidth=lw, marker="o", markersize=3.5)
        ax.fill_between(pct, mean_c - 1.96 * se_c, mean_c + 1.96 * se_c, color=col, alpha=0.12)
    ax.set_xlabel("% Top Salient Valid Segments Masked")
    ax.set_ylabel("Mean Target-Class Probability")
    ax.set_title("A. Faithfulness Deletion Curve (↓ Better)", pad=8)
    ax.set_xlim(0, 100)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.32)
    ax.legend(loc="upper right", fontsize=7.6)

    # Panel B: Insertion Curve (Higher AUC = Better)
    ax2 = axes[1]
    for mkey, lbl, col, ls, lw in methods:
        mean_c = curves[mkey]["ins_mean"]
        se_c = curves[mkey]["ins_se"]
        auc_v = aucs[mkey]["insertion_auc"]
        ax2.plot(pct, mean_c, label=f"{lbl}\n  (Ins AUC = {auc_v:.3f} ↑)", color=col, linestyle=ls, linewidth=lw, marker="o", markersize=3.5)
        ax2.fill_between(pct, mean_c - 1.96 * se_c, mean_c + 1.96 * se_c, color=col, alpha=0.12)
    ax2.set_xlabel("% Top Salient Valid Segments Revealed")
    ax2.set_ylabel("Mean Target-Class Probability")
    ax2.set_title("B. Faithfulness Insertion Curve (↑ Better)", pad=8)
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, linestyle="--", alpha=0.32)
    ax2.legend(loc="lower right", fontsize=7.6)

    # Panel C: Per-Class Lead-Occlusion Spearman Correlation Distribution
    ax3 = axes[2]
    data_box = [lead_occ_corrs[c] for c in CLASSES]
    bp = ax3.boxplot(
        data_box, tick_labels=CLASSES, patch_artist=True, widths=0.52,
        medianprops={"color": "#0F172A", "linewidth": 2.0},
        whiskerprops={"color": "#475569"},
        capprops={"color": "#475569"},
        flierprops={"marker": "o", "markersize": 3.0, "alpha": 0.45, "markerfacecolor": "#94A3B8"},
    )
    box_cols = ["#DBEAFE", "#FEE2E2", "#FEF3C7", "#E0E7FF", "#CCFBF1"]
    for patch, bc in zip(bp["boxes"], box_cols):
        patch.set_facecolor(bc)
        patch.set_edgecolor("#1E3A8A")
        patch.set_linewidth(1.1)
    for i, vals in enumerate(data_box):
        med = float(np.median(vals))
        ax3.text(i + 1, med + 0.04, f"{med:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E3A8A")
    ax3.axhline(0.0, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax3.set_ylabel("Spearman ρ (IG Lead Mass vs True Lead Occlusion Δp)")
    ax3.set_ylim(-0.25, 1.08)
    ax3.set_title("C. Lead-Occlusion Faithfulness (N = 250)", pad=8)
    ax3.yaxis.grid(True, linestyle="--", alpha=0.32)

    fig.suptitle(
        "Quantitative XAI Faithfulness Evaluation on Digitized Fold 10 Paper ECGs (50 Stratified Positives / Class)",
        fontsize=12.5, fontweight="bold", y=0.96,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_lead_importance_heatmap(lead_matrix: np.ndarray, out_path: Path) -> None:
    """5 diseases x 12 leads normalized clinical attribution heatmap."""
    fig, ax = plt.subplots(figsize=(12.8, 4.9))
    fig.subplots_adjust(left=0.20, right=0.93, top=0.80, bottom=0.17)

    im = ax.imshow(lead_matrix, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=float(np.max(lead_matrix)) * 1.05)

    for r in range(len(CLASSES)):
        for c in range(len(LEAD_NAMES)):
            v = lead_matrix[r, c]
            txt_col = "white" if v > float(np.max(lead_matrix)) * 0.56 else "#0F172A"
            ax.text(c, r, f"{v:.1f}%", ha="center", va="center", fontsize=9.2, fontweight="bold", color=txt_col)

    # Vertical divider separating Limb Leads (I..aVF) and Precordial Leads (V1..V6)
    ax.axvline(5.5, color="#DC2626", linewidth=2.2, linestyle="--")
    ax.text(2.5, -0.78, "Limb & Augmented Leads (I – aVF)", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#1E3A8A")
    ax.text(8.5, -0.78, "Precordial Chest Leads (V1 – V6)", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#B91C1C")

    ax.set_xticks(np.arange(len(LEAD_NAMES)))
    ax.set_xticklabels(LEAD_NAMES, fontsize=10.5, fontweight="bold")
    ax.set_yticks(np.arange(len(CLASSES)))
    ax.set_yticklabels([f"{c}\n({CLASS_FULL[c]})" for c in CLASSES], fontsize=9.3, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Mean Per-Sample Lead Attribution Share (%)", fontsize=9.5)

    ax.set_title(
        "Clinical Lead-Level Attribution Map Across PTB-XL Superclasses (Fold 10 Digitized True Positives, N = 250)",
        fontsize=11.8, fontweight="bold", pad=26,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Stage 4 Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sota_mod = load_train_module()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[06_xai] Device: {device}")

    # Load all verified inputs
    manifest = pd.read_parquet(MANIFEST_PATH)
    dig_metrics = pd.read_parquet(DIG_DIR / "digitized_all_metrics.parquet").sort_values("manifest_idx").reset_index(drop=True)
    uq_df = pd.read_parquet(UQ_DIR / "uq_per_sample_scores.parquet")
    with open(UQ_DIR / "uq_summary.json", "r", encoding="utf-8") as f:
        uq_summary = json.load(f)
    e2e = np.load(E2E_DIR / "end2end_predictions.npz")
    norm_stats = np.load(MODEL_DIR / "norm_stats_folds1_8.npz")

    signals_raw = np.load(DIG_DIR / "digitized_all_signals_100hz.npy")
    valid_mask_raw = np.load(DIG_DIR / "digitized_all_valid_mask.npy")
    X_gt_mmap = np.load(PTBXL_SIGNAL_PATH, mmap_mode="r")

    lead_mean = norm_stats["lead_mean"].astype(np.float32)
    lead_std = norm_stats["lead_std"].astype(np.float32)

    X_ncl = np.ascontiguousarray(np.transpose(signals_raw, (0, 2, 1)), dtype=np.float32)
    M_ncl = np.ascontiguousarray(np.transpose(valid_mask_raw, (0, 2, 1)), dtype=np.float32)
    X_ncl = np.where(np.isfinite(X_ncl) & (M_ncl > 0.5), X_ncl, 0.0).astype(np.float32)
    X_norm = sota_mod.preprocess_ecg_numpy(X_ncl, lead_mean, lead_std, mask=M_ncl)

    y_all = e2e["y_true"].astype(np.int8)
    probs_all = e2e["layout3x4_opt_probs"]
    ths_f1 = e2e["layout3x4_opt_thresholds"]
    cc90_ths = np.array([uq_summary["classcover_90_thresholds_proposed"][c] for c in CLASSES], dtype=np.float32)
    cc90_sets = (probs_all >= cc90_ths.reshape(1, -1))

    # Build differentiable 6-model ensemble
    ens = Layout3x4Ensemble(
        sota_mod=sota_mod,
        weights=e2e["w_layout3x4_opt"],
        temperatures=e2e["layout3x4_opt_temps"],
        device=device,
    )
    print("[06_xai] Loaded 6-architecture layout3x4 ensemble for XAI.")

    # -----------------------------------------------------------------------
    # 1. Select 250 Stratified Fold 10 Clean Positive Cases (50 per class)
    # -----------------------------------------------------------------------
    f10_clean = ((manifest["strat_fold"] == 10) & (manifest["condition"] == "clean")).values
    f10_deg = ((manifest["strat_fold"] == 10) & (manifest["condition"] == "degraded")).values
    rng = np.random.default_rng(2026)

    selected_pairs: List[Tuple[int, int]] = []  # (manifest_idx, class_idx)
    for c in range(5):
        # True positives in Fold 10 Clean with successful digitization
        tp_idx = np.where(
            f10_clean
            & (y_all[:, c] == 1)
            & (probs_all[:, c] >= ths_f1[c])
            & dig_metrics["success"].values.astype(bool)
        )[0]
        # Stratified across probability quantiles (so we don't only pick easiest cases)
        order_p = tp_idx[np.argsort(probs_all[tp_idx, c])]
        if len(order_p) >= 50:
            pick_pos = np.linspace(0, len(order_p) - 1, 50, dtype=int)
            chosen = order_p[pick_pos]
        else:
            chosen = order_p
        for idx in chosen:
            selected_pairs.append((int(idx), c))

    print(f"[06_xai] Running IG + IxG + 1D Grad-CAM + Faithfulness on {len(selected_pairs)} stratified Fold 10 positives...")

    fracs = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0], dtype=np.float64)
    K = len(fracs)
    del_curves = {m: [] for m in ("ig", "ixg", "gradcam", "random")}
    ins_curves = {m: [] for m in ("ig", "ixg", "gradcam", "random")}

    lead_matrix_sum = np.zeros((5, 12), dtype=np.float64)
    lead_matrix_cnt = np.zeros(5, dtype=np.int32)
    lead_occ_corrs: Dict[str, List[float]] = {c: [] for c in CLASSES}
    lead_occ_drops_sum = np.zeros((5, 12), dtype=np.float64)

    t_eval = time.perf_counter()
    for step_i, (m_idx, c_idx) in enumerate(selected_pairs):
        x_i = X_norm[m_idx]
        m_i = M_ncl[m_idx]

        ig_map = compute_integrated_gradients(ens, x_i, m_i, c_idx, device, n_steps=24)
        ixg_map = compute_input_x_grad(ens, x_i, m_i, c_idx, device)
        gcam_map = compute_gradcam_1d_cnn(ens, x_i, m_i, c_idx, device)

        # Deletion & Insertion curves
        for mkey, amap in [("ig", ig_map), ("ixg", ixg_map), ("gradcam", gcam_map)]:
            dc, ic = evaluate_deletion_insertion(ens, x_i, m_i, amap, c_idx, fracs, device, patch_len=25)
            del_curves[mkey].append(dc)
            ins_curves[mkey].append(ic)

        # Random deletion/insertion (averaged over 3 seeds per sample)
        r_dels, r_inss = [], []
        for rs in range(3):
            dc_r, ic_r = evaluate_deletion_insertion(
                ens, x_i, m_i, ig_map, c_idx, fracs, device, patch_len=25, random_seed=10000 + step_i * 10 + rs
            )
            r_dels.append(dc_r)
            r_inss.append(ic_r)
        del_curves["random"].append(np.mean(r_dels, axis=0))
        ins_curves["random"].append(np.mean(r_inss, axis=0))

        # Fair per-valid-sample lead importance (%) for Clinical Heatmap
        l_mean = np.array([
            float((np.abs(ig_map[l]) * m_i[l]).sum() / max(float(m_i[l].sum()), 1.0)) for l in range(12)
        ])
        if l_mean.sum() > 1e-8:
            lead_matrix_sum[c_idx] += 100.0 * l_mean / l_mean.sum()
            lead_matrix_cnt[c_idx] += 1

        # Lead-Occlusion Faithfulness Spearman correlation (raw lead sum matches removing full lead l!)
        l_sum = np.array([float((np.abs(ig_map[l]) * m_i[l]).sum()) for l in range(12)])
        occ_drops = evaluate_lead_occlusion(ens, x_i, m_i, c_idx, device)
        lead_occ_drops_sum[c_idx] += occ_drops
        if np.std(l_sum) > 1e-9 and np.std(occ_drops) > 1e-9:
            rho = float(stats.spearmanr(l_sum, occ_drops).statistic)
            if np.isfinite(rho):
                lead_occ_corrs[CLASSES[c_idx]].append(rho)

        if (step_i + 1) % 50 == 0 or step_i == len(selected_pairs) - 1:
            print(f"  [{step_i + 1}/{len(selected_pairs)}] elapsed={time.perf_counter() - t_eval:.1f}s")

    # Aggregate Faithfulness Metrics
    curve_stats: Dict[str, Dict[str, np.ndarray]] = {}
    faithfulness_summary: Dict[str, Dict[str, float]] = {}
    for mkey in ("ig", "ixg", "gradcam", "random"):
        d_arr = np.stack(del_curves[mkey], axis=0)  # (N, K)
        i_arr = np.stack(ins_curves[mkey], axis=0)
        d_aucs = np.trapezoid(d_arr, fracs, axis=1)
        i_aucs = np.trapezoid(i_arr, fracs, axis=1)
        curve_stats[mkey] = {
            "del_mean": d_arr.mean(axis=0),
            "del_se": d_arr.std(axis=0) / np.sqrt(len(d_arr)),
            "ins_mean": i_arr.mean(axis=0),
            "ins_se": i_arr.std(axis=0) / np.sqrt(len(i_arr)),
        }
        faithfulness_summary[mkey] = {
            "deletion_auc": float(d_aucs.mean()),
            "deletion_auc_std": float(d_aucs.std()),
            "insertion_auc": float(i_aucs.mean()),
            "insertion_auc_std": float(i_aucs.std()),
            "del_at_20pct": float(d_arr[:, 3].mean()),
            "ins_at_20pct": float(i_arr[:, 3].mean()),
        }

    # Paired Wilcoxon test: IG vs Random on Deletion AUC & Insertion AUC
    ig_del_aucs = np.trapezoid(np.stack(del_curves["ig"], axis=0), fracs, axis=1)
    rd_del_aucs = np.trapezoid(np.stack(del_curves["random"], axis=0), fracs, axis=1)
    ig_ins_aucs = np.trapezoid(np.stack(ins_curves["ig"], axis=0), fracs, axis=1)
    rd_ins_aucs = np.trapezoid(np.stack(ins_curves["random"], axis=0), fracs, axis=1)
    p_del_vs_rand = float(stats.wilcoxon(ig_del_aucs - rd_del_aucs).pvalue)
    p_ins_vs_rand = float(stats.wilcoxon(ig_ins_aucs - rd_ins_aucs).pvalue)

    lead_matrix = lead_matrix_sum / np.maximum(lead_matrix_cnt[:, None], 1)
    all_occ_rhos = [r for c in CLASSES for r in lead_occ_corrs[c]]

    print("\n[06_xai] === QUANTITATIVE XAI FAITHFULNESS RESULTS (N=250) ===")
    for mkey, fs in faithfulness_summary.items():
        print(
            f"  {mkey:10s} | Del AUC={fs['deletion_auc']:.4f} (↓) | Ins AUC={fs['insertion_auc']:.4f} (↑) | "
            f"Del@20%={fs['del_at_20pct']:.3f} | Ins@20%={fs['ins_at_20pct']:.3f}"
        )
    print(f"  Wilcoxon IG vs Random: Del p={p_del_vs_rand:.3e} | Ins p={p_ins_vs_rand:.3e}")
    print(
        f"  Lead-Occlusion Spearman rho: Overall Mean={np.mean(all_occ_rhos):.4f}, "
        f"Median={np.median(all_occ_rhos):.4f} | "
        + " ".join(f"{c}={np.median(lead_occ_corrs[c]):.3f}" for c in CLASSES)
    )

    # Save Faithfulness & Heatmap Plots
    plot_faithfulness_curves(fracs, curve_stats, faithfulness_summary, lead_occ_corrs, OUT_DIR / "fig_xai1_faithfulness_curves.png")
    plot_lead_importance_heatmap(lead_matrix, OUT_DIR / "fig_xai2_lead_importance_heatmap.png")

    # -----------------------------------------------------------------------
    # 2. Select & Render 6 Application-Ready Visual Case Cards (300 DPI)
    # -----------------------------------------------------------------------
    print("\n[06_xai] Generating 6 Application-Ready End-to-End Visual Case Cards...")

    def pick_clean_single_class(c_idx: int) -> int:
        # Clear single-label true positive, Auto-Accept (not flagged), high SNR
        mask = (
            f10_clean
            & (y_all[:, c_idx] == 1)
            & (y_all.sum(axis=1) == 1)
            & (~uq_df["triage_flag_90"].values.astype(bool))
            & (probs_all[:, c_idx] >= 0.78)
            & (dig_metrics["mean_snr_db"].fillna(0).values >= 13.0)
        )
        cand = np.where(mask)[0]
        if len(cand) == 0:
            mask = f10_clean & (y_all[:, c_idx] == 1) & (probs_all[:, c_idx] >= 0.65)
            cand = np.where(mask)[0]
        # Pick highest-probability, clean-SNR representative
        best = cand[np.argmax(probs_all[cand, c_idx] + 0.01 * dig_metrics["mean_snr_db"].values[cand])]
        return int(best)

    def pick_multilabel() -> Tuple[int, int]:
        # Prefer MI + CD or MI + STTC where both are true positives in ClassCover 90% set
        for c1, c2 in [(1, 3), (1, 2), (2, 4)]:
            mask = (
                f10_clean
                & (y_all[:, c1] == 1)
                & (y_all[:, c2] == 1)
                & (probs_all[:, c1] >= 0.68)
                & (probs_all[:, c2] >= 0.68)
                & (~uq_df["triage_flag_90"].values.astype(bool))
            )
            cand = np.where(mask)[0]
            if len(cand) > 0:
                best = cand[np.argmax(probs_all[cand, c1] + probs_all[cand, c2])]
                return int(best), c1
        # Fallback: any multi-label positive
        cand = np.where(f10_clean & (y_all.sum(axis=1) >= 2))[0]
        best = cand[np.argmax(probs_all[cand].max(axis=1))]
        return int(best), int(np.argmax(probs_all[best]))

    def pick_degraded_abstain() -> Tuple[int, int]:
        # Degraded mobile photo that gets FLAGGED by Quality-Gate (triage_flag_90 == True)
        # Prefer an image that still digitized (success=True) with visible wrinkles/tilt and high uncertainty!
        mask = (
            f10_deg
            & (uq_df["triage_flag_90"].values.astype(bool))
            & (dig_metrics["success"].values.astype(bool))
            & (y_all[:, 0] == 0)  # pathological case where abstention protects patient safety!
        )
        cand = np.where(mask)[0]
        if len(cand) == 0:
            cand = np.where(f10_deg & uq_df["triage_flag_90"].values.astype(bool))[0]
        # Choose a high-uncertainty (top quartile) case with realistic mobile photo SNR (4-10 dB)
        score = uq_df["u_app_raw"].values[cand] - 0.15 * np.abs(dig_metrics["mean_snr_db"].fillna(5.0).values[cand] - 7.5)
        best = int(cand[np.argmax(score)])
        # Explain the highest-probability pathological class
        c_best = int(np.argmax(probs_all[best]))
        return best, c_best

    mi_idx = pick_clean_single_class(1)
    sttc_idx = pick_clean_single_class(2)
    cd_idx = pick_clean_single_class(3)
    hyp_idx = pick_clean_single_class(4)
    multi_idx, multi_cls = pick_multilabel()
    deg_idx, deg_cls = pick_degraded_abstain()

    case_specs = [
        ("case_card_1_MI.png", "Case 1: Myocardial Infarction (MI)", mi_idx, 1),
        ("case_card_2_STTC.png", "Case 2: ST/T Change (STTC)", sttc_idx, 2),
        ("case_card_3_CD.png", "Case 3: Conduction Disturbance (CD)", cd_idx, 3),
        ("case_card_4_HYP.png", "Case 4: Ventricular Hypertrophy (HYP)", hyp_idx, 4),
        ("case_card_5_multilabel.png", "Case 5: Multi-Label Pathology (Co-Occurring Disease)", multi_idx, multi_cls),
        ("case_card_6_degraded_abstain.png", "Case 6: Degraded Mobile Photo — Quality-Gate Abstention", deg_idx, deg_cls),
    ]

    case_records = []
    for fname, title, m_idx, c_idx in case_specs:
        x_i = X_norm[m_idx]
        m_i = M_ncl[m_idx]
        ig_map = compute_integrated_gradients(ens, x_i, m_i, c_idx, device, n_steps=32)

        # Top lead (fair per-valid-sample)
        l_imp = np.array([float((np.abs(ig_map[l]) * m_i[l]).sum() / max(float(m_i[l].sum()), 1.0)) for l in range(12)])
        top_lead = LEAD_NAMES[int(np.argmax(l_imp))]

        man_row = manifest.iloc[m_idx]
        dig_row = dig_metrics.iloc[m_idx]
        uq_row = uq_df.iloc[m_idx]
        gt_sig = np.array(X_gt_mmap[int(man_row["row_idx"])], dtype=np.float32).T  # (12, 1000)

        overlay_rgb = render_paper_overlay(
            image_path=str(man_row["image_path"]),
            lead_boxes_json=str(man_row["lead_boxes_json"]),
            row_y_centers_json=str(man_row["row_y_centers_px_json"]),
            px_per_mv=float(man_row["px_per_mm"]) * float(man_row["mm_per_mv"]),
            sig_mv=X_ncl[m_idx],
            valid_mask=m_i,
            attr_map=ig_map,
            is_degraded=(str(man_row["condition"]) == "degraded"),
            source_points_json=str(dig_row["source_points_json"]),
            top_lead_name=top_lead,
        )

        out_card = OUT_DIR / fname
        save_case_card(
            out_path=out_card,
            case_title=title,
            overlay_rgb=overlay_rgb,
            gt_sig_mv=gt_sig,
            dig_sig_mv=X_ncl[m_idx],
            valid_mask=m_i,
            attr_ig=ig_map,
            probs=probs_all[m_idx],
            cc90_thresholds=cc90_ths,
            cc90_set=cc90_sets[m_idx],
            y_true=y_all[m_idx],
            primary_class=c_idx,
            uq_row=uq_row,
            dig_row=dig_row,
        )
        case_records.append({
            "file": str(out_card),
            "title": title,
            "manifest_idx": int(m_idx),
            "ecg_id": int(man_row["ecg_id"]),
            "condition": str(man_row["condition"]),
            "explained_class": CLASSES[c_idx],
            "top_lead": top_lead,
            "true_labels": [CLASSES[i] for i in range(5) if y_all[m_idx, i] == 1],
            "cc90_set": [CLASSES[i] for i in range(5) if cc90_sets[m_idx, i]],
            "probs": {CLASSES[i]: round(float(probs_all[m_idx, i]), 4) for i in range(5)},
            "u_app_pct": round(float(uq_row["u_app_pct"]), 4),
            "triage_flag_90": bool(uq_row["triage_flag_90"]),
            "snr_db": round(float(dig_row["mean_snr_db"]), 2),
        })
        print(f"  Saved {fname:34s} | ecg_id={int(man_row['ecg_id']):5d} | top_lead={top_lead:3s} | flagged={bool(uq_row['triage_flag_90'])}")

    # Save XAI Summary JSON & Lead Matrix CSV
    lead_df = pd.DataFrame(lead_matrix, index=CLASSES, columns=LEAD_NAMES)
    lead_df.to_csv(OUT_DIR / "xai_lead_importance_matrix.csv")

    top_leads_per_class = {}
    for c_idx, cname in enumerate(CLASSES):
        order_l = np.argsort(-lead_matrix[c_idx])
        top_leads_per_class[cname] = [
            {"lead": LEAD_NAMES[i], "share_pct": round(float(lead_matrix[c_idx, i]), 2)}
            for i in order_l[:5]
        ]

    xai_summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_evaluated": int(len(selected_pairs)),
        "faithfulness": faithfulness_summary,
        "wilcoxon_ig_vs_random": {
            "deletion_auc_p": p_del_vs_rand,
            "insertion_auc_p": p_ins_vs_rand,
        },
        "lead_occlusion_spearman": {
            "overall_mean": float(np.mean(all_occ_rhos)),
            "overall_median": float(np.median(all_occ_rhos)),
            "per_class_median": {c: float(np.median(lead_occ_corrs[c])) for c in CLASSES},
            "per_class_mean": {c: float(np.mean(lead_occ_corrs[c])) for c in CLASSES},
        },
        "top_5_leads_per_disease": top_leads_per_class,
        "lead_importance_matrix_pct": {
            CLASSES[r]: {LEAD_NAMES[c]: round(float(lead_matrix[r, c]), 3) for c in range(12)}
            for r in range(5)
        },
        "case_cards": case_records,
    }
    with open(OUT_DIR / "xai_summary.json", "w", encoding="utf-8") as f:
        json.dump(xai_summary, f, indent=2)

    print(f"\n[06_xai] DONE in {time.perf_counter() - t0:.2f}s! All outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
