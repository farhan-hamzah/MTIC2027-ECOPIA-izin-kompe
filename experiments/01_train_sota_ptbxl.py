"""
MTIC SOTA ECG Classifier Engineering — PTB-XL 5-Superclass Benchmark & 3x4 Paper-ECG Layout Suite.

Strict Compliance:
- 100% public PTB-XL dataset only (X_100hz_float32.npy + metadata_clean.parquet).
- Official PTB-XL splits: Train = Folds 1..8, Val/Cal = Fold 9, Test = Fold 10.
- Normalization, model selection, ensemble weights, temperature scaling, and F1 thresholds
  are fitted STRICTLY on Folds 1..8 (training) and Fold 9 (validation/calibration).
  Fold 10 is NEVER touched until final frozen evaluation.
- All models trained strictly from scratch on Folds 1..8.

Architectures (3 genuinely diverse 1D ECG families):
  1. se_xresnet1d         : Multi-Scale Stem SE-xResNet1d50 + Stochastic Depth + ConcatPool
  2. se_inception1d       : Deep Multi-Scale SE-InceptionTime (k=5,11,21,41) + Residual + SE + ConcatPool
  3. convnext1d_bigru_attn: Large-Kernel ConvNeXt1d + 2-Layer BiGRU + 4-Head Temporal Attention + ConcatPool

Suites:
  1. full10s   (12-ch): Digital SOTA suite trained with multi-scale random crops + multi-crop TTA.
  2. layout3x4 (24-ch): Layout-aware [12 signal + 12 binary validity mask] suite trained on 60% jittered
                        3x4+Lead-II-rhythm paper layouts + digitization noise / 40% full 10s signals.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# Constants & Canonical Paths
# ==============================================================================

DATA_DIR = Path(r"D:\farhanhamzah\ptb-xl")
X_PATH = DATA_DIR / "X_100hz_float32.npy"
META_PATH = DATA_DIR / "metadata_clean.parquet"

EXP_DIR = Path(r"D:\farhanhamzah\static-annava\MTIC\experiments")
MODEL_DIR = EXP_DIR / "models"
RESULTS_DIR = EXP_DIR / "results" / "sota_digital"

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
ARCHS = [
    "se_xresnet1d",
    "se_inception1d",
    "convnext1d_bigru_attn",
    "hr_inception1d",
    "hr_xresnet1d101",
    "hr_seresnet_bigru",
]
HR_CROP_LEN = {
    "hr_inception1d": 250,
    "hr_xresnet1d101": 250,
    "hr_seresnet_bigru": 500,
}
CLIP_Z = 25.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==============================================================================
# Canonical 3x4 Paper-ECG Layout Mask & Preprocessing
# ==============================================================================

def make_canonical_3x4_mask(length: int = 1000, include_rhythm_ii: bool = True) -> np.ndarray:
    """
    Standard clinical 3x4 12-lead ECG paper layout at 100 Hz (10s = 1000 samples):
      Col 1 (0.0-2.5s,   0:250)  : I (0), II (1), III (2)
      Col 2 (2.5-5.0s, 250:500)  : aVR (3), aVL (4), aVF (5)
      Col 3 (5.0-7.5s, 500:750)  : V1 (6), V2 (7), V3 (8)
      Col 4 (7.5-10.0s, 750:1000): V4 (9), V5 (10), V6 (11)
      Rhythm strip (0.0-10.0s)   : Lead II (1) across full 10s if include_rhythm_ii=True.
    Returns float32 mask of shape (12, length).
    """
    q = length // 4
    mask = np.zeros((12, length), dtype=np.float32)
    mask[0:3, 0:q] = 1.0
    mask[3:6, q:2 * q] = 1.0
    mask[6:9, 2 * q:3 * q] = 1.0
    mask[9:12, 3 * q:length] = 1.0
    if include_rhythm_ii:
        mask[1, :] = 1.0
    return mask


def compute_train_norm_stats(X_train_ncl: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit per-lead mean and std strictly on training folds (1..8) AFTER per-record per-lead
    median baseline centering (which removes rare ~19mV rail-offset outliers without
    distorting QRS millivolt amplitude).
    X_train_ncl: shape (N, 12, 1000) float32
    """
    med = np.median(X_train_ncl, axis=-1, keepdims=True)
    X_centered = X_train_ncl - med
    # Clip extreme sensor saturation spikes (>15 mV) only when computing global std
    X_safe = np.clip(X_centered, -15.0, 15.0)
    lead_mean = X_safe.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
    lead_std = X_safe.std(axis=(0, 2), dtype=np.float64).astype(np.float32)
    lead_std = np.maximum(lead_std, 1e-4)
    return lead_mean, lead_std


def preprocess_ecg_numpy(
    X_ncl: np.ndarray,
    lead_mean: np.ndarray,
    lead_std: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Baseline-center each lead using ONLY valid (mask == 1) samples, then standardize
    with train-fold global per-lead mean/std (preserving absolute QRS mV voltage!),
    clip extreme outliers to [-CLIP_Z, CLIP_Z], and zero unobserved samples.
    X_ncl: (N, 12, L) float32
    mask : None or (12, L) or (N, 12, L) float32 in {0, 1}
    """
    mean_b = lead_mean.reshape(1, 12, 1)
    std_b = lead_std.reshape(1, 12, 1)

    if mask is None:
        med = np.median(X_ncl, axis=-1, keepdims=True)
        out = (X_ncl - med - mean_b) / std_b
        return np.clip(out, -CLIP_Z, CLIP_Z).astype(np.float32)

    if mask.ndim == 2:
        # Shared canonical mask across all N samples -> fast vectorized per-lead median over valid indices
        out = np.zeros_like(X_ncl, dtype=np.float32)
        for ch in range(12):
            valid_idx = mask[ch] > 0.5
            if np.any(valid_idx):
                seg = X_ncl[:, ch, :][:, valid_idx]
                med = np.median(seg, axis=-1, keepdims=True)
                norm_seg = np.clip((seg - med - lead_mean[ch]) / lead_std[ch], -CLIP_Z, CLIP_Z)
                out[:, ch, valid_idx] = norm_seg
        return out
    else:
        # Per-sample mask (N, 12, L)
        out = np.zeros_like(X_ncl, dtype=np.float32)
        for i in range(X_ncl.shape[0]):
            for ch in range(12):
                valid_idx = mask[i, ch] > 0.5
                if np.any(valid_idx):
                    seg = X_ncl[i, ch, valid_idx]
                    med = np.median(seg)
                    out[i, ch, valid_idx] = np.clip(
                        (seg - med - lead_mean[ch]) / lead_std[ch], -CLIP_Z, CLIP_Z
                    )
        return out


# ==============================================================================
# Shared Building Blocks
# ==============================================================================

class DropPath(nn.Module):
    """Stochastic Depth per sample."""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep_prob)
        return x.div(keep_prob) * rand


class SEBlock1d(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D feature maps."""
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 16)
        self.fc1 = nn.Conv1d(channels, mid, kernel_size=1)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv1d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=-1, keepdim=True)
        s = torch.sigmoid(self.fc2(self.act(self.fc1(s))))
        return x * s


class AdaptiveConcatPool1d(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([F.adaptive_max_pool1d(x, 1), F.adaptive_avg_pool1d(x, 1)], dim=1).squeeze(-1)


# ==============================================================================
# Architecture A: Multi-Scale Stem SE-xResNet1d50
# ==============================================================================

class MultiScaleStem1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 64):
        super().__init__()
        c_branch = out_channels // 4
        c_last = out_channels - 3 * c_branch
        self.b1 = nn.Conv1d(in_channels, c_branch, kernel_size=3, stride=2, padding=1, bias=False)
        self.b2 = nn.Conv1d(in_channels, c_branch, kernel_size=7, stride=2, padding=3, bias=False)
        self.b3 = nn.Conv1d(in_channels, c_branch, kernel_size=15, stride=2, padding=7, bias=False)
        self.b4 = nn.Conv1d(in_channels, c_last, kernel_size=25, stride=2, padding=12, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.SiLU(inplace=True),
        )
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        x = self.act(self.bn1(x))
        x = self.conv2(x)
        return self.pool(x)


class SEXResBlock1d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        mid_ch: int,
        out_ch: int,
        stride: int = 1,
        kernel_size: int = 5,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, mid_ch, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(mid_ch)
        self.conv2 = nn.Conv1d(
            mid_ch, mid_ch, kernel_size=kernel_size, stride=stride,
            padding=kernel_size // 2, bias=False
        )
        self.bn2 = nn.BatchNorm1d(mid_ch)
        self.conv3 = nn.Conv1d(mid_ch, out_ch, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(out_ch)
        nn.init.zeros_(self.bn3.weight)  # xResNet zero-init last BN for smooth residual training
        self.se = SEBlock1d(out_ch, reduction=8)
        self.act = nn.SiLU(inplace=True)
        self.drop_path = DropPath(drop_path)

        id_layers: List[nn.Module] = []
        if stride != 1:
            id_layers.append(nn.AvgPool1d(kernel_size=2, stride=2, ceil_mode=True))
        if in_ch != out_ch:
            id_layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False))
            id_layers.append(nn.BatchNorm1d(out_ch))
        self.shortcut = nn.Sequential(*id_layers) if id_layers else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.act(self.bn2(self.conv2(h)))
        h = self.se(self.bn3(self.conv3(h)))
        return self.act(self.shortcut(x) + self.drop_path(h))


class SEXResNet1d(nn.Module):
    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        layers: Tuple[int, ...] = (3, 4, 6, 3),
        widths: Tuple[int, ...] = (64, 96, 128, 192),
        expansion: int = 2,
        drop_path_rate: float = 0.15,
        head_drop: float = 0.4,
    ):
        super().__init__()
        self.stem = MultiScaleStem1d(in_channels, 64)
        total_blocks = sum(layers)
        dp_rates = [drop_path_rate * i / max(total_blocks - 1, 1) for i in range(total_blocks)]

        stages = []
        in_ch = 64
        blk_idx = 0
        kernels = (5, 5, 7, 7)
        for s_idx, (n_blk, w, ks) in enumerate(zip(layers, widths, kernels)):
            out_ch = w * expansion
            blocks = []
            for b in range(n_blk):
                stride = 2 if (s_idx > 0 and b == 0) else 1
                blocks.append(
                    SEXResBlock1d(
                        in_ch=in_ch if b == 0 else out_ch,
                        mid_ch=w,
                        out_ch=out_ch,
                        stride=stride,
                        kernel_size=ks,
                        drop_path=dp_rates[blk_idx],
                    )
                )
                blk_idx += 1
            stages.append(nn.Sequential(*blocks))
            in_ch = out_ch

        self.stages = nn.Sequential(*stages)
        self.pool = AdaptiveConcatPool1d()
        self.head = nn.Sequential(
            nn.BatchNorm1d(in_ch * 2),
            nn.Dropout(head_drop),
            nn.Linear(in_ch * 2, 256),
            nn.SiLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(head_drop * 0.6),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        feat = self.pool(x)
        return self.head(feat)


# ==============================================================================
# Architecture B: Deep Multi-Scale SE-InceptionTime (SE-Inception1d)
# ==============================================================================

class SEInceptionBlock1d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        nb_filters: int = 48,
        bottleneck_size: int = 48,
        kernel_sizes: Tuple[int, ...] = (5, 11, 21, 41),
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.bottleneck = nn.Conv1d(in_ch, bottleneck_size, kernel_size=1, bias=False)
        self.branches = nn.ModuleList([
            nn.Conv1d(bottleneck_size, nb_filters, kernel_size=k, padding=k // 2, bias=False)
            for k in kernel_sizes
        ])
        self.pool_branch = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_ch, nb_filters, kernel_size=1, bias=False),
        )
        out_ch = nb_filters * (len(kernel_sizes) + 1)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()
        self.se = SEBlock1d(out_ch, reduction=8)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self.bottleneck(x)
        feats = [conv(b) for conv in self.branches] + [self.pool_branch(x)]
        out = torch.cat(feats, dim=1)
        out = self.se(self.act(self.bn(out)))
        return self.drop_path(out)


class SEInception1d(nn.Module):
    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        nb_filters: int = 40,
        bottleneck_size: int = 40,
        kernel_sizes: Tuple[int, ...] = (5, 11, 21, 41),
        num_stages: int = 3,
        blocks_per_stage: int = 3,
        drop_path_rate: float = 0.12,
        head_drop: float = 0.4,
    ):
        super().__init__()
        out_ch = nb_filters * (len(kernel_sizes) + 1)  # 40 * 5 = 200
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        self.stages = nn.ModuleList()
        self.shortcuts = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        total_blocks = num_stages * blocks_per_stage
        dp_rates = [drop_path_rate * i / max(total_blocks - 1, 1) for i in range(total_blocks)]
        blk_idx = 0
        cur_ch = 64

        for s in range(num_stages):
            stage_blocks = nn.ModuleList()
            stage_in = cur_ch
            for b in range(blocks_per_stage):
                stage_blocks.append(
                    SEInceptionBlock1d(
                        in_ch=cur_ch,
                        nb_filters=nb_filters,
                        bottleneck_size=bottleneck_size,
                        kernel_sizes=kernel_sizes,
                        drop_path=dp_rates[blk_idx],
                    )
                )
                cur_ch = out_ch
                blk_idx += 1
            self.stages.append(stage_blocks)
            self.shortcuts.append(
                nn.Sequential(
                    nn.Conv1d(stage_in, out_ch, kernel_size=1, bias=False),
                    nn.BatchNorm1d(out_ch),
                )
            )
            if s < num_stages - 1:
                self.downsamples.append(nn.MaxPool1d(kernel_size=2, stride=2))
            else:
                self.downsamples.append(nn.Identity())

        self.act = nn.GELU()
        self.pool = AdaptiveConcatPool1d()
        self.head = nn.Sequential(
            nn.BatchNorm1d(out_ch * 2),
            nn.Dropout(head_drop),
            nn.Linear(out_ch * 2, 256),
            nn.GELU(),
            nn.BatchNorm1d(256),
            nn.Dropout(head_drop * 0.6),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for stage_blocks, shortcut, down in zip(self.stages, self.shortcuts, self.downsamples):
            res = x
            for blk in stage_blocks:
                x = blk(x)
            x = self.act(x + shortcut(res))
            x = down(x)
        return self.head(self.pool(x))


# ==============================================================================
# Architecture C: ConvNeXt1d + 2-Layer BiGRU + Multi-Head Additive Attention
# ==============================================================================

class LayerNorm1d(nn.Module):
    """Fused channel-first LayerNorm for (B, C, L) tensors."""
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.num_channels = num_channels
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            x.transpose(1, 2), (self.num_channels,), self.weight, self.bias, self.eps
        ).transpose(1, 2)


class ConvNeXtBlock1d(nn.Module):
    def __init__(
        self,
        dim: int,
        kernel_size: int = 15,
        mlp_ratio: int = 3,
        drop_path: float = 0.0,
        layer_scale_init: float = 1e-4,
    ):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = LayerNorm1d(dim)
        self.pwconv1 = nn.Conv1d(dim, dim * mlp_ratio, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv1d(dim * mlp_ratio, dim, kernel_size=1)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(1, dim, 1))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pwconv2(self.act(self.pwconv1(h)))
        return x + self.drop_path(self.gamma * h)


class MultiHeadAdditiveAttentionPool(nn.Module):
    """4-head additive temporal attention over BiGRU sequence outputs (B, T, D)."""
    def __init__(self, dim: int, num_heads: int = 4, hidden_dim: int = 128):
        super().__init__()
        self.num_heads = num_heads
        self.attn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_heads),
        )
        self.proj = nn.Linear(dim * num_heads, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        scores = self.attn(x)  # (B, T, H)
        weights = F.softmax(scores, dim=1)  # (B, T, H)
        # Weighted sum per head -> (B, H, D)
        pooled = torch.einsum("bth,btd->bhd", weights, x)
        pooled = pooled.reshape(x.shape[0], -1)
        return self.proj(pooled)


class ConvNeXt1dBiGRUAttn(nn.Module):
    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        dims: Tuple[int, ...] = (96, 160, 256),
        depths: Tuple[int, ...] = (2, 3, 3),
        gru_hidden: int = 160,
        drop_path_rate: float = 0.15,
        head_drop: float = 0.4,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, dims[0], kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(dims[0]),
            nn.GELU(),
            nn.Conv1d(dims[0], dims[0], kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(dims[0]),
            nn.GELU(),
            nn.Conv1d(dims[0], dims[0], kernel_size=4, stride=2, padding=1),
            LayerNorm1d(dims[0]),
        )
        total_blocks = sum(depths)
        dp_rates = [drop_path_rate * i / max(total_blocks - 1, 1) for i in range(total_blocks)]

        stages = []
        blk_idx = 0
        for s_idx, (dim, depth) in enumerate(zip(dims, depths)):
            if s_idx > 0:
                down_stride = 2 if s_idx == 1 else 1
                down_ks = 4 if down_stride == 2 else 3
                stages.append(
                    nn.Sequential(
                        LayerNorm1d(dims[s_idx - 1]),
                        nn.Conv1d(dims[s_idx - 1], dim, kernel_size=down_ks, stride=down_stride, padding=1),
                    )
                )
            blocks = [
                ConvNeXtBlock1d(dim=dim, kernel_size=15, mlp_ratio=3, drop_path=dp_rates[blk_idx + b])
                for b in range(depth)
            ]
            blk_idx += depth
            stages.append(nn.Sequential(*blocks))
        self.encoder = nn.Sequential(*stages)
        self.enc_norm = LayerNorm1d(dims[-1])

        self.bigru = nn.GRU(
            input_size=dims[-1],
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        gru_out_dim = gru_hidden * 2  # 320
        self.attn_pool = MultiHeadAdditiveAttentionPool(gru_out_dim, num_heads=4, hidden_dim=128)
        self.head = nn.Sequential(
            nn.LayerNorm(gru_out_dim * 3),
            nn.Dropout(head_drop),
            nn.Linear(gru_out_dim * 3, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(head_drop * 0.6),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.enc_norm(self.encoder(x))  # (B, C, T)
        seq = x.transpose(1, 2)             # (B, T, C)
        out, _ = self.bigru(seq)            # (B, T, 2*H)
        att = self.attn_pool(out)           # (B, 2*H)
        avg = out.mean(dim=1)               # (B, 2*H)
        mx = out.max(dim=1).values          # (B, 2*H)
        feat = torch.cat([att, avg, mx], dim=1)
        return self.head(feat)


# ==============================================================================
# Architecture D: Full-100Hz High-Resolution SE-InceptionTime (hr_inception1d)
# ==============================================================================

class HRSEInception1d(nn.Module):
    """
    Full-resolution 100 Hz SE-InceptionTime (Strodthoff-style zero-blur stem).
    For 12-ch full10s (L=250 crops): stride=1 everywhere (100 Hz all the way to ConcatPool!),
    preserving sharp 10-30ms QRS peaks (HYP), Q-waves (MI), and RSR' notches (CD).
    For 24-ch layout3x4 (L=1000): one mild pool(2) between stages (50 Hz) for efficiency.
    """
    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        nb_filters: int = 32,
        bottleneck_size: int = 32,
        kernel_sizes: Tuple[int, ...] = (5, 11, 21, 39),
        num_stages: int = 2,
        blocks_per_stage: int = 3,
        drop_path_rate: float = 0.15,
        head_drop: float = 0.5,
    ):
        super().__init__()
        out_ch = nb_filters * (len(kernel_sizes) + 1)  # 32 * 5 = 160
        self.downsample_mid = (in_channels == 24)
        self.stages = nn.ModuleList()
        self.shortcuts = nn.ModuleList()

        total_blocks = num_stages * blocks_per_stage
        dp_rates = [drop_path_rate * i / max(total_blocks - 1, 1) for i in range(total_blocks)]
        blk_idx = 0
        cur_ch = in_channels

        for s in range(num_stages):
            stage_blocks = nn.ModuleList()
            stage_in = cur_ch
            for _ in range(blocks_per_stage):
                stage_blocks.append(
                    SEInceptionBlock1d(
                        in_ch=cur_ch,
                        nb_filters=nb_filters,
                        bottleneck_size=bottleneck_size,
                        kernel_sizes=kernel_sizes,
                        drop_path=dp_rates[blk_idx],
                    )
                )
                cur_ch = out_ch
                blk_idx += 1
            self.stages.append(stage_blocks)
            self.shortcuts.append(
                nn.Sequential(
                    nn.Conv1d(stage_in, out_ch, kernel_size=1, bias=False),
                    nn.BatchNorm1d(out_ch),
                )
            )
        self.mid_pool = nn.MaxPool1d(2, stride=2) if self.downsample_mid else nn.Identity()
        self.act = nn.GELU()
        self.pool = AdaptiveConcatPool1d()
        self.head = nn.Sequential(
            nn.BatchNorm1d(out_ch * 2),
            nn.Dropout(head_drop),
            nn.Linear(out_ch * 2, 192),
            nn.GELU(),
            nn.BatchNorm1d(192),
            nn.Dropout(head_drop * 0.5),
            nn.Linear(192, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for s_idx, (stage_blocks, shortcut) in enumerate(zip(self.stages, self.shortcuts)):
            res = x
            for blk in stage_blocks:
                x = blk(x)
            x = self.act(x + shortcut(res))
            if s_idx == 0:
                x = self.mid_pool(x)
        return self.head(self.pool(x))


# ==============================================================================
# Architecture E: Full-100Hz-Stem SE-xResNet1d101 (hr_xresnet1d101)
# ==============================================================================

class HRSEXResNet1d101(nn.Module):
    """
    Strodthoff xResNet1d101 upgraded with full-100Hz stride=1 initial stem convolutions
    (no early MaxPool blur -> Stage 1 operates at 50 Hz!), SE attention, SiLU, and DropPath.
    """
    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        layers: Tuple[int, ...] = (3, 4, 23, 3),
        widths: Tuple[int, ...] = (64, 64, 64, 64),
        expansion: int = 4,
        drop_path_rate: float = 0.20,
        head_drop: float = 0.5,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 32, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
        )
        total_blocks = sum(layers)
        dp_rates = [drop_path_rate * i / max(total_blocks - 1, 1) for i in range(total_blocks)]

        stages = []
        in_ch = 64
        blk_idx = 0
        for s_idx, (n_blk, w) in enumerate(zip(layers, widths)):
            out_ch = w * expansion
            blocks = []
            for b in range(n_blk):
                stride = 2 if (s_idx > 0 and b == 0) else 1
                blocks.append(
                    SEXResBlock1d(
                        in_ch=in_ch if b == 0 else out_ch,
                        mid_ch=w,
                        out_ch=out_ch,
                        stride=stride,
                        kernel_size=5,
                        drop_path=dp_rates[blk_idx],
                    )
                )
                blk_idx += 1
            stages.append(nn.Sequential(*blocks))
            in_ch = out_ch

        self.stages = nn.Sequential(*stages)
        self.pool = AdaptiveConcatPool1d()
        self.head = nn.Sequential(
            nn.BatchNorm1d(in_ch * 2),
            nn.Dropout(head_drop),
            nn.Linear(in_ch * 2, 256),
            nn.SiLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(head_drop * 0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        return self.head(self.pool(x))


# ==============================================================================
# Architecture F: High-Res 100Hz Multi-Scale SE-ResNet + BiGRU + Attention
# ==============================================================================

class HRSEResNetBiGRU(nn.Module):
    """
    Full-100Hz stride=1 multi-scale stem -> gentle SE-ResNet (100Hz -> 50Hz -> 25Hz)
    -> 2-layer BiGRU + 4-head Additive Temporal Attention + ConcatPool.
    Trained on 5.0s crops in full10s mode (bridging 2.5s morphology and 10s rhythm).
    """
    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        gru_hidden: int = 144,
        drop_path_rate: float = 0.18,
        head_drop: float = 0.5,
    ):
        super().__init__()
        self.b1 = nn.Conv1d(in_channels, 24, kernel_size=3, stride=1, padding=1, bias=False)
        self.b2 = nn.Conv1d(in_channels, 24, kernel_size=7, stride=1, padding=3, bias=False)
        self.b3 = nn.Conv1d(in_channels, 24, kernel_size=15, stride=1, padding=7, bias=False)
        self.stem_bn = nn.BatchNorm1d(72)
        self.act = nn.SiLU(inplace=True)

        # Stage 1 (100 Hz -> 50 Hz): 72 -> 128
        self.stage1 = nn.Sequential(
            SEXResBlock1d(72, 64, 128, stride=2, kernel_size=5, drop_path=drop_path_rate * 0.2),
            SEXResBlock1d(128, 64, 128, stride=1, kernel_size=5, drop_path=drop_path_rate * 0.35),
        )
        # Stage 2 (50 Hz -> 25 Hz): 128 -> 192
        self.stage2 = nn.Sequential(
            SEXResBlock1d(128, 96, 192, stride=2, kernel_size=5, drop_path=drop_path_rate * 0.5),
            SEXResBlock1d(192, 96, 192, stride=1, kernel_size=7, drop_path=drop_path_rate * 0.65),
        )
        # Stage 3 (25 Hz -> 12.5 Hz): 192 -> 256
        self.stage3 = nn.Sequential(
            SEXResBlock1d(192, 128, 256, stride=2, kernel_size=7, drop_path=drop_path_rate * 0.8),
            SEXResBlock1d(256, 128, 256, stride=1, kernel_size=7, drop_path=drop_path_rate),
        )

        self.bigru = nn.GRU(
            input_size=256,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.25,
        )
        gdim = gru_hidden * 2
        self.attn_pool = MultiHeadAdditiveAttentionPool(gdim, num_heads=4, hidden_dim=128)
        self.head = nn.Sequential(
            nn.LayerNorm(gdim * 3),
            nn.Dropout(head_drop),
            nn.Linear(gdim * 3, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(head_drop * 0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.stem_bn(torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)))
        x = self.stage3(self.stage2(self.stage1(x)))
        seq = x.transpose(1, 2)
        out, _ = self.bigru(seq)
        feat = torch.cat([self.attn_pool(out), out.mean(dim=1), out.max(dim=1).values], dim=1)
        return self.head(feat)


def build_model(arch: str, in_channels: int, num_classes: int = 5) -> nn.Module:
    if arch == "se_xresnet1d":
        return SEXResNet1d(in_channels=in_channels, num_classes=num_classes)
    elif arch == "se_inception1d":
        return SEInception1d(in_channels=in_channels, num_classes=num_classes)
    elif arch == "convnext1d_bigru_attn":
        return ConvNeXt1dBiGRUAttn(in_channels=in_channels, num_classes=num_classes)
    elif arch == "hr_inception1d":
        return HRSEInception1d(in_channels=in_channels, num_classes=num_classes)
    elif arch == "hr_xresnet1d101":
        return HRSEXResNet1d101(in_channels=in_channels, num_classes=num_classes)
    elif arch == "hr_seresnet_bigru":
        return HRSEResNetBiGRU(in_channels=in_channels, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch}")


# ==============================================================================
# Model EMA
# ==============================================================================

class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1.0 - d)
            else:
                v.copy_(src)


# ==============================================================================
# Fast GPU-Side ECG Augmentations (Full 10s & Layout-Aware 3x4 Curriculum)
# ==============================================================================

@torch.no_grad()
def shift_time_batch(x: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """Shift each sample along the last dimension with zero padding (no wrap discontinuity)."""
    B, C, L = x.shape
    out = torch.zeros_like(x)
    # Fast vectorized gather with bounds masking
    idx = torch.arange(L, device=x.device).view(1, 1, L) - shifts.view(B, 1, 1)
    valid = (idx >= 0) & (idx < L)
    idx_clamped = idx.clamp(0, L - 1).expand(B, C, L)
    gathered = torch.gather(x, dim=-1, index=idx_clamped)
    out = gathered * valid.to(x.dtype)
    return out


@torch.no_grad()
def augment_full10s_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    crop_len: int,
    mixup_prob: float = 0.5,
    mixup_alpha: float = 0.4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    GPU-accelerated augmentation for Suite 1 (full10s, 12-channel).
    x: (B, 12, 1000) float32 on GPU
    y: (B, 5) float32 on GPU
    """
    B, C, L = x.shape
    device = x.device

    # 1. Random temporal crop (if crop_len < L) or gentle shift (if crop_len == L)
    if crop_len < L:
        starts = torch.randint(0, L - crop_len + 1, (B,), device=device)
        idx = starts.view(B, 1, 1) + torch.arange(crop_len, device=device).view(1, 1, crop_len)
        x = torch.gather(x, dim=-1, index=idx.expand(B, C, crop_len))
    else:
        if random.random() < 0.6:
            shifts = torch.randint(-30, 31, (B,), device=device)
            x = shift_time_batch(x, shifts)

    L_cur = x.shape[-1]

    # 2. Gentle global & per-lead amplitude scaling (preserves voltage criteria for HYP)
    g_scale = 1.0 + (torch.rand(B, 1, 1, device=device) * 0.24 - 0.12)  # [0.88, 1.12]
    l_scale = 1.0 + (torch.rand(B, C, 1, device=device) * 0.10 - 0.05)  # [0.95, 1.05]
    x = x * (g_scale * l_scale)

    # 3. Low-frequency baseline wander (0.05 - 0.45 Hz)
    if random.random() < 0.7:
        t = torch.linspace(0.0, L_cur / 100.0, L_cur, device=device).view(1, 1, L_cur)
        freq = 0.05 + torch.rand(B, C, 1, device=device) * 0.40
        phase = torch.rand(B, C, 1, device=device) * (2.0 * math.pi)
        amp = torch.rand(B, C, 1, device=device) * 0.14
        x = x + amp * torch.sin(2.0 * math.pi * freq * t + phase)

    # 4. Mild Gaussian sensor noise
    sigma = torch.rand(B, 1, 1, device=device) * 0.05
    x = x + torch.randn_like(x) * sigma

    # 5. Random contiguous time masking (SpecAugment-1D, 1-2 short spans)
    if random.random() < 0.5:
        for _ in range(2):
            m_len = random.randint(15, max(20, L_cur // 12))
            m_start = torch.randint(0, L_cur - m_len + 1, (B, 1, 1), device=device)
            pos = torch.arange(L_cur, device=device).view(1, 1, L_cur)
            drop = (pos >= m_start) & (pos < m_start + m_len)
            x = x.masked_fill(drop, 0.0)

    # 6. Mild random single-lead dropout (p=0.15)
    if random.random() < 0.15:
        drop_ch = torch.randint(0, C, (B,), device=device)
        batch_idx = torch.arange(B, device=device)
        x[batch_idx, drop_ch, :] = 0.0

    # 7. Mixup-1D / CutMix-1D (half Mixup, half CutMix-1D when triggered)
    if random.random() < mixup_prob:
        perm = torch.randperm(B, device=device)
        if random.random() < 0.5:
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            lam = max(lam, 1.0 - lam)
            x = lam * x + (1.0 - lam) * x[perm]
            y = lam * y + (1.0 - lam) * y[perm]
        else:
            # CutMix-1D: paste a contiguous segment from x[perm] into x
            lam = float(np.random.beta(1.0, 1.0))
            cut_len = max(10, int(round(L_cur * (1.0 - lam))))
            cut_start = random.randint(0, max(0, L_cur - cut_len))
            x = x.clone()
            x[:, :, cut_start:cut_start + cut_len] = x[perm, :, cut_start:cut_start + cut_len]
            actual_lam = 1.0 - float(cut_len) / float(L_cur)
            y = actual_lam * y + (1.0 - actual_lam) * y[perm]

    return x, y


@torch.no_grad()
def build_random_3x4_masks_gpu(B: int, L: int, device: torch.device) -> torch.Tensor:
    """
    Generate realistic jittered 3x4 + Lead II rhythm strip binary masks on GPU.
    - 60% of batch: 3x4 paper layout with boundary jitter +/- 20 samples (0.2s),
      90% with full Lead II rhythm strip, 10% without rhythm strip (pure 2.5s x 12).
    - 40% of batch: full 10s all-ones masks.
    Returns mask of shape (B, 12, L) float32 in {0.0, 1.0}.
    """
    mask = torch.zeros((B, 12, L), dtype=torch.float32, device=device)
    is_3x4 = torch.rand(B, device=device) < 0.60
    pos = torch.arange(L, device=device).view(1, L)

    # Full 10s samples
    mask[~is_3x4] = 1.0

    # 3x4 samples with jittered boundaries
    n34 = int(is_3x4.sum().item())
    if n34 > 0:
        idx34 = torch.nonzero(is_3x4, as_tuple=False).squeeze(-1)
        b1 = 250 + torch.randint(-20, 21, (n34, 1), device=device)
        b2 = 500 + torch.randint(-20, 21, (n34, 1), device=device)
        b3 = 750 + torch.randint(-20, 21, (n34, 1), device=device)

        c1 = (pos < b1).float().unsqueeze(1)                    # (n34, 1, L)
        c2 = ((pos >= b1) & (pos < b2)).float().unsqueeze(1)
        c3 = ((pos >= b2) & (pos < b3)).float().unsqueeze(1)
        c4 = (pos >= b3).float().unsqueeze(1)

        m34 = torch.zeros((n34, 12, L), dtype=torch.float32, device=device)
        m34[:, 0:3, :] = c1
        m34[:, 3:6, :] = c2
        m34[:, 6:9, :] = c3
        m34[:, 9:12, :] = c4

        # Lead II rhythm strip present in 90% of 3x4 paper layouts
        has_rhythm = torch.rand(n34, device=device) < 0.90
        m34[has_rhythm, 1, :] = 1.0

        # Mild edge cropping (0-12 samples on start/end) simulating paper scan borders
        left_crop = torch.randint(0, 12, (n34, 1), device=device)
        right_crop = L - torch.randint(0, 12, (n34, 1), device=device)
        border_ok = ((pos >= left_crop) & (pos < right_crop)).float().unsqueeze(1)
        m34 = m34 * border_ok

        mask[idx34] = m34

    return mask


@torch.no_grad()
def augment_layout3x4_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    mixup_prob: float = 0.5,
    mixup_alpha: float = 0.4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    GPU-accelerated augmentation for Suite 2 (layout3x4, 24-channel = [12 signal, 12 binary mask]).
    Applies Mixup BEFORE layout masking so validity masks remain strictly binary {0, 1}!
    """
    B, C, L = x.shape
    device = x.device

    # 1. Gentle temporal shift (whole 10s ECG before masking)
    if random.random() < 0.6:
        shifts = torch.randint(-25, 26, (B,), device=device)
        x = shift_time_batch(x, shifts)

    # 2. Mixup-1D BEFORE applying layout mask (keeps mask strictly binary!)
    if random.random() < mixup_prob:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        lam = max(lam, 1.0 - lam)
        perm = torch.randperm(B, device=device)
        x = lam * x + (1.0 - lam) * x[perm]
        y = lam * y + (1.0 - lam) * y[perm]

    # 3. Amplitude scaling & per-lead digitization gain jitter
    g_scale = 1.0 + (torch.rand(B, 1, 1, device=device) * 0.24 - 0.12)
    l_scale = 1.0 + (torch.rand(B, C, 1, device=device) * 0.14 - 0.07)
    x = x * (g_scale * l_scale)

    # 4. Realistic paper-ECG digitization artifacts: baseline drift + small DC offset + noise
    if random.random() < 0.8:
        t = torch.linspace(0.0, L / 100.0, L, device=device).view(1, 1, L)
        freq = 0.05 + torch.rand(B, C, 1, device=device) * 0.50
        phase = torch.rand(B, C, 1, device=device) * (2.0 * math.pi)
        amp = torch.rand(B, C, 1, device=device) * 0.18
        dc_jitter = (torch.rand(B, C, 1, device=device) * 0.12 - 0.06)
        x = x + amp * torch.sin(2.0 * math.pi * freq * t + phase) + dc_jitter

    sigma = torch.rand(B, 1, 1, device=device) * 0.08
    x = x + torch.randn_like(x) * sigma

    # 5. Generate 60% 3x4 + 40% full10s binary validity masks
    mask = build_random_3x4_masks_gpu(B, L, device)

    # 6. Random time-segment dropout (occluded traces on paper ECGs: both signal & mask -> 0)
    if random.random() < 0.5:
        m_len = random.randint(15, 60)
        m_start = torch.randint(0, L - m_len + 1, (B, 1, 1), device=device)
        pos = torch.arange(L, device=device).view(1, 1, L)
        drop = (pos >= m_start) & (pos < m_start + m_len)
        mask = mask.masked_fill(drop, 0.0)

    # 7. Random lead dropout (p=0.18 drop 1 lead to simulate occluded/unreadable paper lead)
    if random.random() < 0.18:
        drop_ch = torch.randint(0, C, (B,), device=device)
        batch_idx = torch.arange(B, device=device)
        mask[batch_idx, drop_ch, :] = 0.0

    # Zero unobserved signal regions cleanly and concatenate [signal, mask] -> (B, 24, L)
    x = (x * mask).clamp(-CLIP_Z, CLIP_Z)
    x24 = torch.cat([x, mask], dim=1)
    return x24, y


# ==============================================================================
# Inference with Multi-Crop / Shift-Scale TTA
# ==============================================================================

@torch.no_grad()
def predict_logits(
    model: nn.Module,
    X_np: np.ndarray,
    suite: str,
    eval_mode: str,
    mask_np: Optional[np.ndarray],
    device: torch.device,
    batch_size: int = 256,
    use_tta: bool = True,
    crop_len: Optional[int] = None,
) -> np.ndarray:
    """
    Run inference on X_np (N, 12, 1000) float32 normalized signals.
    suite    : 'full10s' (12-ch) or 'layout3x4' (24-ch)
    eval_mode: 'full10s' or 'masked3x4'
    mask_np  : (12, 1000) float32 canonical mask (for masked3x4) or None (all ones for full10s)
    crop_len : Fixed crop length for high-res sliding-window models (250 or 500) or None.
    """
    model.eval()
    N, C, L = X_np.shape
    if mask_np is None:
        base_mask = np.ones((12, L), dtype=np.float32)
    else:
        base_mask = mask_np.astype(np.float32)
    base_mask_t = torch.from_numpy(base_mask).to(device).unsqueeze(0)  # (1, 12, L)

    all_logits = []
    for start in range(0, N, batch_size):
        xb = torch.from_numpy(X_np[start:start + batch_size]).to(device, non_blocking=True)
        B = xb.shape[0]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if suite == "full10s":
                if eval_mode == "full10s" and crop_len is not None and crop_len < L:
                    # Sliding-window crops matching training receptive field & AdaptiveMaxPool stats
                    if use_tta:
                        n_crops = 11 if crop_len == 250 else 5
                    else:
                        n_crops = 4 if crop_len == 250 else 2
                    starts = np.linspace(0, L - crop_len, n_crops, dtype=int)
                    logit_sum = 0.0
                    for s0 in starts:
                        logit_sum = logit_sum + model(xb[:, :, s0:s0 + crop_len]).float()
                    logits = logit_sum / float(len(starts))
                elif eval_mode == "full10s" and use_tta:
                    # 7-crop multi-scale TTA (full 10s weighted 2x + 3x 7.5s + 3x 5.0s)
                    crops = [
                        (xb, 2.0),
                        (xb[:, :, 0:750], 1.0),
                        (xb[:, :, 125:875], 1.0),
                        (xb[:, :, 250:1000], 1.0),
                        (xb[:, :, 0:500], 1.0),
                        (xb[:, :, 250:750], 1.0),
                        (xb[:, :, 500:1000], 1.0),
                    ]
                    logit_sum = 0.0
                    w_sum = 0.0
                    for x_crop, w in crops:
                        logit_sum = logit_sum + w * model(x_crop).float()
                        w_sum += w
                    logits = logit_sum / w_sum
                else:
                    # Direct full-10s pass (for masked3x4 or no-TTA)
                    logits = model(xb).float()
            else:
                # suite == "layout3x4" (24 channels: [12 signal, 12 mask])
                mb = base_mask_t.expand(B, -1, -1)
                if use_tta:
                    # 5-view shift + gentle scale TTA (shifting signal AND mask identically)
                    shifts_minus = torch.full((B,), -15, device=device, dtype=torch.long)
                    shifts_plus = torch.full((B,), 15, device=device, dtype=torch.long)
                    views = [
                        (torch.cat([xb, mb], dim=1), 2.0),
                        (torch.cat([shift_time_batch(xb, shifts_minus), shift_time_batch(mb, shifts_minus)], dim=1), 1.0),
                        (torch.cat([shift_time_batch(xb, shifts_plus), shift_time_batch(mb, shifts_plus)], dim=1), 1.0),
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

    return np.concatenate(all_logits, axis=0)


# ==============================================================================
# Metrics, Calibration, Ensemble Weight Optimization & Patient-Level Bootstrap
# ==============================================================================

def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def fit_per_class_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> np.ndarray:
    """Fit per-class scalar temperature T_c > 0 minimizing binary cross-entropy on Fold 9."""
    temps = np.ones(val_y.shape[1], dtype=np.float64)
    for c in range(val_y.shape[1]):
        z = val_logits[:, c].astype(np.float64)
        y = val_y[:, c].astype(np.float64)

        def nll(log_t: np.ndarray) -> float:
            t = np.exp(log_t[0])
            zt = z / t
            # Stable BCE with logits
            loss = np.maximum(zt, 0) - zt * y + np.log1p(np.exp(-np.abs(zt)))
            return float(np.mean(loss))

        res = minimize(nll, x0=[0.0], bounds=[(-1.5, 2.0)], method="L-BFGS-B")
        temps[c] = float(np.exp(res.x[0]))
    return temps.astype(np.float32)


def fit_f1_thresholds(val_probs: np.ndarray, val_y: np.ndarray) -> np.ndarray:
    """Find per-class F1-maximizing probability thresholds strictly on Fold 9."""
    ths = np.full(val_y.shape[1], 0.5, dtype=np.float32)
    grid = np.linspace(0.05, 0.90, 86)
    for c in range(val_y.shape[1]):
        best_f1 = -1.0
        best_th = 0.5
        yc = val_y[:, c]
        pc = val_probs[:, c]
        for th in grid:
            f1 = f1_score(yc, (pc >= th).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_th = float(th)
        ths[c] = best_th
    return ths


def optimize_ensemble_weights_fold9(
    val_logits_list: List[np.ndarray],
    val_y: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """
    Optimize convex ensemble weights strictly on Fold 9 Macro AUROC via Dirichlet random search
    + Nelder-Mead refinement (with mild regularization toward equal weights to avoid Fold 9 overfit).
    """
    M = len(val_logits_list)
    if M == 1:
        return np.array([1.0], dtype=np.float64)

    stack = np.stack(val_logits_list, axis=0)  # (M, N, 5)
    # Standardize each model's logit scale on Fold 9 before blending? Raw logits are already BCE-calibrated;
    # evaluate equal weights first.
    eq_w = np.ones(M, dtype=np.float64) / M

    def eval_w(w: np.ndarray) -> float:
        w = np.maximum(w, 0.0)
        if w.sum() <= 0:
            return 0.0
        w = w / w.sum()
        blend = np.tensordot(w, stack, axes=(0, 0))
        return float(roc_auc_score(val_y, blend, average="macro"))

    best_w = eq_w.copy()
    best_auc = eval_w(best_w)

    rng = np.random.default_rng(seed)
    # Search simplex with mild concentration around equal weights + broad exploration
    for alpha in (1.0, 3.0, 8.0):
        cands = rng.dirichlet(np.full(M, alpha), size=400)
        for w in cands:
            auc = eval_w(w)
            if auc > best_auc + 1e-6:
                best_auc = auc
                best_w = w.copy()

    # Keep only if meaningfully better than equal weights (>0.0002), otherwise blend 50/50 with equal
    eq_auc = eval_w(eq_w)
    if best_auc - eq_auc < 0.0002:
        best_w = eq_w
    else:
        # Mild shrinkage toward equal weights for Fold 10 generalization
        shrunk = 0.7 * best_w + 0.3 * eq_w
        if eval_w(shrunk) >= best_auc - 0.00015:
            best_w = shrunk / shrunk.sum()

    return best_w.astype(np.float64)


def compute_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray,
) -> Dict[str, float]:
    per_auroc = roc_auc_score(y_true, probs, average=None)
    per_auprc = average_precision_score(y_true, probs, average=None)
    preds = (probs >= thresholds.reshape(1, -1)).astype(int)
    per_f1 = [float(f1_score(y_true[:, c], preds[:, c], zero_division=0)) for c in range(y_true.shape[1])]

    res = {
        "macro_auroc": float(np.mean(per_auroc)),
        "macro_auprc": float(np.mean(per_auprc)),
        "macro_f1": float(np.mean(per_f1)),
    }
    for c, cname in enumerate(CLASSES):
        res[f"auroc_{cname}"] = float(per_auroc[c])
        res[f"auprc_{cname}"] = float(per_auprc[c])
        res[f"f1_{cname}"] = float(per_f1[c])
    return res


def patient_bootstrap_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray,
    patient_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 2026,
) -> Dict[str, Tuple[float, float]]:
    """1,000x patient-clustered bootstrap 95% CIs on Fold 10."""
    rng = np.random.default_rng(seed)
    unique_pids = np.unique(patient_ids)
    # Map each unique patient to row indices
    pid_to_rows: Dict[float, np.ndarray] = {}
    for idx, pid in enumerate(patient_ids):
        pid_to_rows.setdefault(pid, []).append(idx)
    pid_arrays = [np.array(pid_to_rows[pid], dtype=np.int64) for pid in unique_pids]
    n_patients = len(pid_arrays)

    keys = ["macro_auroc", "macro_auprc", "macro_f1"] + [f"auroc_{c}" for c in CLASSES]
    samples = {k: np.empty(n_boot, dtype=np.float64) for k in keys}
    preds_all = (probs >= thresholds.reshape(1, -1)).astype(int)

    for b in range(n_boot):
        chosen = rng.integers(0, n_patients, size=n_patients)
        rows = np.concatenate([pid_arrays[i] for i in chosen])
        yt = y_true[rows]
        pr = probs[rows]
        pd_bin = preds_all[rows]

        aucs = roc_auc_score(yt, pr, average=None)
        auprcs = average_precision_score(yt, pr, average=None)
        f1s = [f1_score(yt[:, c], pd_bin[:, c], zero_division=0) for c in range(5)]

        samples["macro_auroc"][b] = float(np.mean(aucs))
        samples["macro_auprc"][b] = float(np.mean(auprcs))
        samples["macro_f1"][b] = float(np.mean(f1s))
        for c, cname in enumerate(CLASSES):
            samples[f"auroc_{cname}"][b] = float(aucs[c])

    cis: Dict[str, Tuple[float, float]] = {}
    for k, arr in samples.items():
        lo, hi = np.percentile(arr, [2.5, 97.5])
        cis[k] = (float(lo), float(hi))
    return cis


# ==============================================================================
# Single Model Training Loop (Preloaded Tensors + GPU Augmentations + EMA)
# ==============================================================================

def train_single_model(
    suite: str,
    arch: str,
    seed: int,
    X_train_t: torch.Tensor,
    y_train_t: torch.Tensor,
    X_val_full: np.ndarray,
    X_val_3x4: np.ndarray,
    y_val: np.ndarray,
    mask_3x4: np.ndarray,
    lead_mean: np.ndarray,
    lead_std: np.ndarray,
    epochs: int,
    batch_size: int,
    device: torch.device,
    ckpt_path: Path,
) -> Dict:
    set_seed(seed)
    in_channels = 12 if suite == "full10s" else 24
    model = build_model(arch, in_channels=in_channels, num_classes=len(CLASSES)).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    lr = 1.5e-3 if arch not in ("convnext1d_bigru_attn", "hr_seresnet_bigru") else 1.2e-3
    wd = 5e-2 if arch in HR_CROP_LEN else 2e-2
    fixed_crop = HR_CROP_LEN.get(arch) if suite == "full10s" else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    warmup_epochs = min(4, max(1, epochs // 10))
    total_steps = epochs * ((len(X_train_t) + batch_size - 1) // batch_size)
    warmup_steps = warmup_epochs * ((len(X_train_t) + batch_size - 1) // batch_size)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=0.995)
    criterion = nn.BCEWithLogitsLoss()

    N_train = X_train_t.shape[0]
    best_score = -1.0
    best_epoch = 0
    best_is_ema = False
    best_state = None
    best_val_full_auc = 0.0
    best_val_3x4_auc = 0.0

    t0 = time.time()
    print(f"\n{'='*78}")
    print(
        f"Training [{suite}] {arch} (seed={seed}) | in_ch={in_channels} | "
        f"params={n_params/1e6:.2f}M | epochs={epochs} | wd={wd} | crop={fixed_crop}"
    )
    print(f"{'='*78}", flush=True)

    step = 0
    patience = 12 if arch in HR_CROP_LEN else 15
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N_train)
        running_loss = 0.0
        n_batches = 0
        # Turn off Mixup/CutMix in final 4 low-LR cosine epochs to sharpen decision boundaries
        cur_mixup = 0.6 if (arch in HR_CROP_LEN and epoch <= max(1, epochs - 4)) else (0.5 if epoch <= max(1, epochs - 5) else 0.0)

        for start in range(0, N_train, batch_size):
            idx = perm[start:start + batch_size]
            xb = X_train_t[idx].to(device, non_blocking=True)
            yb = y_train_t[idx].to(device, non_blocking=True)

            if suite == "full10s":
                if fixed_crop is not None:
                    crop_len = fixed_crop
                else:
                    r = random.random()
                    crop_len = 1000 if r < 0.50 else (750 if r < 0.75 else 500)
                xb, yb = augment_full10s_batch(xb, yb, crop_len=crop_len, mixup_prob=cur_mixup, mixup_alpha=0.4)
            else:
                xb, yb = augment_layout3x4_batch(xb, yb, mixup_prob=cur_mixup, mixup_alpha=0.4)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            ema.update(model)

            running_loss += float(loss.item())
            n_batches += 1
            step += 1

        avg_loss = running_loss / max(1, n_batches)

        # Evaluate on Fold 9 (fast view during training; full TTA after training)
        should_eval = (epoch >= 8) or (epoch % 3 == 0) or (epoch == epochs)
        if should_eval:
            raw_full_logits = predict_logits(
                model, X_val_full, suite=suite, eval_mode="full10s",
                mask_np=None, device=device, batch_size=256, use_tta=False, crop_len=fixed_crop
            )
            ema_full_logits = predict_logits(
                ema.ema, X_val_full, suite=suite, eval_mode="full10s",
                mask_np=None, device=device, batch_size=256, use_tta=False, crop_len=fixed_crop
            )
            raw_full_auc = float(roc_auc_score(y_val, raw_full_logits, average="macro"))
            ema_full_auc = float(roc_auc_score(y_val, ema_full_logits, average="macro"))

            if suite == "full10s":
                if ema_full_auc >= raw_full_auc:
                    score, is_ema = ema_full_auc, True
                else:
                    score, is_ema = raw_full_auc, False
                val_3x4_auc = 0.0
            else:
                # For layout3x4, select by 0.65 * Val(3x4) + 0.35 * Val(full10s) on Fold 9!
                raw_3x4_logits = predict_logits(
                    model, X_val_3x4, suite=suite, eval_mode="masked3x4",
                    mask_np=mask_3x4, device=device, batch_size=256, use_tta=False
                )
                ema_3x4_logits = predict_logits(
                    ema.ema, X_val_3x4, suite=suite, eval_mode="masked3x4",
                    mask_np=mask_3x4, device=device, batch_size=256, use_tta=False
                )
                raw_3x4_auc = float(roc_auc_score(y_val, raw_3x4_logits, average="macro"))
                ema_3x4_auc = float(roc_auc_score(y_val, ema_3x4_logits, average="macro"))
                raw_score = 0.65 * raw_3x4_auc + 0.35 * raw_full_auc
                ema_score = 0.65 * ema_3x4_auc + 0.35 * ema_full_auc
                if ema_score >= raw_score:
                    score, is_ema = ema_score, True
                    val_3x4_auc = ema_3x4_auc
                    ema_full_auc_sel = ema_full_auc
                else:
                    score, is_ema = raw_score, False
                    val_3x4_auc = raw_3x4_auc
                    ema_full_auc_sel = raw_full_auc

            improved = score > best_score
            if improved:
                best_score = score
                best_epoch = epoch
                best_is_ema = is_ema
                best_val_full_auc = ema_full_auc if is_ema else raw_full_auc
                best_val_3x4_auc = val_3x4_auc
                src_m = ema.ema if is_ema else model
                best_state = {k: v.detach().cpu().clone() for k, v in src_m.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            if epoch % 5 == 0 or improved or epoch == epochs:
                elapsed = time.time() - t0
                if suite == "full10s":
                    print(
                        f"  Ep {epoch:02d}/{epochs} | loss={avg_loss:.4f} | "
                        f"Val9 raw={raw_full_auc:.5f} ema={ema_full_auc:.5f} | "
                        f"best={best_score:.5f} (ep {best_epoch}{'*' if improved else ''}) | {elapsed:.1f}s",
                        flush=True,
                    )
                else:
                    print(
                        f"  Ep {epoch:02d}/{epochs} | loss={avg_loss:.4f} | "
                        f"Val9 full={best_val_full_auc if improved else (ema_full_auc if is_ema else raw_full_auc):.5f} "
                        f"3x4={val_3x4_auc:.5f} | comb={score:.5f} best={best_score:.5f} "
                        f"(ep {best_epoch}{'*' if improved else ''}) | {elapsed:.1f}s",
                        flush=True,
                    )

            if epoch >= 25 and no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (no improvement for {patience} epochs).", flush=True)
                break

    elapsed = time.time() - t0
    assert best_state is not None
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite": suite,
        "arch": arch,
        "seed": seed,
        "in_channels": in_channels,
        "num_classes": len(CLASSES),
        "classes": CLASSES,
        "lead_names": LEAD_NAMES,
        "lead_mean": lead_mean,
        "lead_std": lead_std,
        "clip_z": CLIP_Z,
        "best_epoch": best_epoch,
        "best_is_ema": best_is_ema,
        "best_val9_score": best_score,
        "best_val9_full_auc": best_val_full_auc,
        "best_val9_3x4_auc": best_val_3x4_auc,
        "train_seconds": elapsed,
        "state_dict": best_state,
    }
    torch.save(payload, ckpt_path)
    print(f"  Saved checkpoint -> {ckpt_path} ({elapsed:.1f}s)", flush=True)
    return payload


# ==============================================================================
# Evaluation & Reporting Pipeline
# ==============================================================================

def evaluate_and_save_predictions(
    name: str,
    suite: str,
    eval_mode: str,
    val_logits: np.ndarray,
    test_logits: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    test_pids: np.ndarray,
    out_dir: Path,
    n_boot: int = 1000,
) -> Dict:
    """
    Fit temperature scaling & F1 thresholds strictly on Fold 9, evaluate on Fold 9 and Fold 10,
    compute 1,000x patient-level bootstrap 95% CIs on Fold 10, and save .npz predictions.
    """
    temps = fit_per_class_temperature(val_logits, y_val)
    val_probs = sigmoid_np(val_logits / temps.reshape(1, -1))
    test_probs = sigmoid_np(test_logits / temps.reshape(1, -1))
    thresholds = fit_f1_thresholds(val_probs, y_val)

    val_metrics = compute_metrics(y_val, val_probs, thresholds)
    test_metrics = compute_metrics(y_test, test_probs, thresholds)
    test_cis = patient_bootstrap_ci(y_test, test_probs, thresholds, test_pids, n_boot=n_boot)

    # Save Fold 9 & Fold 10 logits + calibrated probs
    npz_path = out_dir / f"preds_{name}_{eval_mode}.npz"
    np.savez_compressed(
        npz_path,
        val_logits=val_logits.astype(np.float32),
        val_probs=val_probs.astype(np.float32),
        test_logits=test_logits.astype(np.float32),
        test_probs=test_probs.astype(np.float32),
        temperatures=temps.astype(np.float32),
        thresholds=thresholds.astype(np.float32),
        y_val=y_val.astype(np.int8),
        y_test=y_test.astype(np.int8),
        classes=np.array(CLASSES),
    )

    row = {
        "model": name,
        "suite": suite,
        "eval_mode": eval_mode,
        "val9_macro_auroc": val_metrics["macro_auroc"],
        "test10_macro_auroc": test_metrics["macro_auroc"],
        "test10_macro_auroc_ci_lo": test_cis["macro_auroc"][0],
        "test10_macro_auroc_ci_hi": test_cis["macro_auroc"][1],
        "test10_macro_auprc": test_metrics["macro_auprc"],
        "test10_macro_auprc_ci_lo": test_cis["macro_auprc"][0],
        "test10_macro_auprc_ci_hi": test_cis["macro_auprc"][1],
        "test10_macro_f1": test_metrics["macro_f1"],
        "test10_macro_f1_ci_lo": test_cis["macro_f1"][0],
        "test10_macro_f1_ci_hi": test_cis["macro_f1"][1],
    }
    for c in CLASSES:
        row[f"test10_auroc_{c}"] = test_metrics[f"auroc_{c}"]
        row[f"test10_auroc_{c}_ci_lo"] = test_cis[f"auroc_{c}"][0]
        row[f"test10_auroc_{c}_ci_hi"] = test_cis[f"auroc_{c}"][1]
    row["npz_path"] = str(npz_path)

    print(
        f"  [{name:34s} | {eval_mode:9s}] "
        f"Val9={row['val9_macro_auroc']:.4f} | "
        f"Test10 AUROC={row['test10_macro_auroc']:.4f} "
        f"({row['test10_macro_auroc_ci_lo']:.4f}-{row['test10_macro_auroc_ci_hi']:.4f}) | "
        f"AUPRC={row['test10_macro_auprc']:.4f} | F1={row['test10_macro_f1']:.4f} | "
        f"NORM={row['test10_auroc_NORM']:.4f} MI={row['test10_auroc_MI']:.4f} "
        f"STTC={row['test10_auroc_STTC']:.4f} CD={row['test10_auroc_CD']:.4f} "
        f"HYP={row['test10_auroc_HYP']:.4f}",
        flush=True,
    )
    return row


# ==============================================================================
# Main Driver
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="MTIC SOTA PTB-XL ECG Classifier Training & Benchmarking")
    parser.add_argument("--suites", nargs="+", default=["full10s", "layout3x4"], choices=["full10s", "layout3x4"])
    parser.add_argument("--archs", nargs="+", default=ARCHS, choices=ARCHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1337])
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--skip_existing", action="store_true", help="Skip training if checkpoint already exists")
    args = parser.parse_args()

    t_global = time.time()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # 1. Load & verify PTB-XL dataset + official fold splits
    print("Loading PTB-XL 100Hz signals and metadata...", flush=True)
    X_raw = np.load(X_PATH)  # (21388, 1000, 12) float32
    df = pd.read_parquet(META_PATH)
    assert len(X_raw) == len(df) == 21388

    tr_mask = df["strat_fold"].isin(range(1, 9)).values
    va_mask = (df["strat_fold"] == 9).values
    te_mask = (df["strat_fold"] == 10).values

    # Verify zero patient_id leakage across splits
    tr_pids = set(df.loc[tr_mask, "patient_id"].values)
    va_pids = set(df.loc[va_mask, "patient_id"].values)
    te_pids = set(df.loc[te_mask, "patient_id"].values)
    assert len(tr_pids & va_pids) == 0 and len(tr_pids & te_pids) == 0 and len(va_pids & te_pids) == 0
    print(f"Splits verified (0 patient overlap): Train={tr_mask.sum()}, Val9={va_mask.sum()}, Test10={te_mask.sum()}")

    # Transpose to (N, 12, 1000) contiguous float32
    X_ncl = np.ascontiguousarray(np.transpose(X_raw, (0, 2, 1)), dtype=np.float32)
    del X_raw
    Y_all = df[CLASSES].values.astype(np.float32)

    X_tr_raw = X_ncl[tr_mask]
    X_va_raw = X_ncl[va_mask]
    X_te_raw = X_ncl[te_mask]
    del X_ncl

    y_tr = Y_all[tr_mask]
    y_va = Y_all[va_mask]
    y_te = Y_all[te_mask]
    test_pids = df.loc[te_mask, "patient_id"].values

    # 2. Fit normalization stats STRICTLY on train folds 1..8
    lead_mean, lead_std = compute_train_norm_stats(X_tr_raw)
    np.savez(
        MODEL_DIR / "norm_stats_folds1_8.npz",
        lead_mean=lead_mean,
        lead_std=lead_std,
        clip_z=np.float32(CLIP_Z),
        classes=np.array(CLASSES),
        lead_names=np.array(LEAD_NAMES),
    )
    print("Train folds 1..8 norm stats saved ->", MODEL_DIR / "norm_stats_folds1_8.npz")
    print("  lead_mean:", np.round(lead_mean, 5))
    print("  lead_std :", np.round(lead_std, 5))

    # Canonical 3x4 + Lead II rhythm mask
    mask_3x4 = make_canonical_3x4_mask(length=1000, include_rhythm_ii=True)

    # Preprocess Full 10s & Canonical 3x4 Masked versions (using strictly valid-sample median + train norm stats)
    print("Preprocessing train/val/test tensors (full10s & masked3x4)...", flush=True)
    X_tr_full = preprocess_ecg_numpy(X_tr_raw, lead_mean, lead_std, mask=None)
    X_va_full = preprocess_ecg_numpy(X_va_raw, lead_mean, lead_std, mask=None)
    X_te_full = preprocess_ecg_numpy(X_te_raw, lead_mean, lead_std, mask=None)

    X_va_3x4 = preprocess_ecg_numpy(X_va_raw, lead_mean, lead_std, mask=mask_3x4)
    X_te_3x4 = preprocess_ecg_numpy(X_te_raw, lead_mean, lead_std, mask=mask_3x4)
    del X_tr_raw, X_va_raw, X_te_raw

    # Keep train tensor in pinned CPU RAM for ultra-fast H2D transfers
    X_tr_tensor = torch.from_numpy(X_tr_full).pin_memory()
    y_tr_tensor = torch.from_numpy(y_tr).pin_memory()

    # 3. Train & evaluate all suites, architectures, seeds
    benchmark_rows: List[Dict] = []
    ensemble_meta: Dict = {
        "classes": CLASSES,
        "lead_names": LEAD_NAMES,
        "splits": {"train_folds": [1, 2, 3, 4, 5, 6, 7, 8], "val_fold": 9, "test_fold": 10},
        "lead_mean": lead_mean.tolist(),
        "lead_std": lead_std.tolist(),
        "suites": {},
    }

    for suite in args.suites:
        in_channels = 12 if suite == "full10s" else 24
        suite_val_full_logits: Dict[str, np.ndarray] = {}
        suite_test_full_logits: Dict[str, np.ndarray] = {}
        suite_val_3x4_logits: Dict[str, np.ndarray] = {}
        suite_test_3x4_logits: Dict[str, np.ndarray] = {}

        arch_best_seed_score: Dict[str, float] = {}
        arch_best_ckpt_path: Dict[str, Path] = {}

        for arch in args.archs:
            arch_val_full_list = []
            arch_test_full_list = []
            arch_val_3x4_list = []
            arch_test_3x4_list = []

            for seed in args.seeds:
                ckpt_path = MODEL_DIR / f"{suite}_{arch}_s{seed}.pt"
                if args.skip_existing and ckpt_path.exists():
                    print(f"\n[Skip existing] Loading {ckpt_path}", flush=True)
                    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                else:
                    payload = train_single_model(
                        suite=suite,
                        arch=arch,
                        seed=seed,
                        X_train_t=X_tr_tensor,
                        y_train_t=y_tr_tensor,
                        X_val_full=X_va_full,
                        X_val_3x4=X_va_3x4,
                        y_val=y_va,
                        mask_3x4=mask_3x4,
                        lead_mean=lead_mean,
                        lead_std=lead_std,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        device=device,
                        ckpt_path=ckpt_path,
                    )

                # Load best checkpoint and run TTA inference on Fold 9 & Fold 10 (both full10s & masked3x4)
                model = build_model(arch, in_channels=in_channels, num_classes=len(CLASSES)).to(device)
                model.load_state_dict(payload["state_dict"])
                model.eval()
                eval_crop = HR_CROP_LEN.get(arch) if suite == "full10s" else None

                v_full = predict_logits(model, X_va_full, suite=suite, eval_mode="full10s", mask_np=None, device=device, use_tta=True, crop_len=eval_crop)
                t_full = predict_logits(model, X_te_full, suite=suite, eval_mode="full10s", mask_np=None, device=device, use_tta=True, crop_len=eval_crop)
                v_3x4 = predict_logits(model, X_va_3x4, suite=suite, eval_mode="masked3x4", mask_np=mask_3x4, device=device, use_tta=True, crop_len=None)
                t_3x4 = predict_logits(model, X_te_3x4, suite=suite, eval_mode="masked3x4", mask_np=mask_3x4, device=device, use_tta=True, crop_len=None)

                key = f"{suite}_{arch}_s{seed}"
                suite_val_full_logits[key] = v_full
                suite_test_full_logits[key] = t_full
                suite_val_3x4_logits[key] = v_3x4
                suite_test_3x4_logits[key] = t_3x4

                arch_val_full_list.append(v_full)
                arch_test_full_list.append(t_full)
                arch_val_3x4_list.append(v_3x4)
                arch_test_3x4_list.append(t_3x4)

                # Track best single-seed checkpoint for canonical alias {suite}_{arch}.pt
                val_sel_score = (
                    float(roc_auc_score(y_va, v_full, average="macro"))
                    if suite == "full10s"
                    else 0.65 * float(roc_auc_score(y_va, v_3x4, average="macro")) + 0.35 * float(roc_auc_score(y_va, v_full, average="macro"))
                )
                if val_sel_score > arch_best_seed_score.get(arch, -1.0):
                    arch_best_seed_score[arch] = val_sel_score
                    arch_best_ckpt_path[arch] = ckpt_path
                    canonical_ckpt = MODEL_DIR / f"{suite}_{arch}.pt"
                    torch.save(payload, canonical_ckpt)

                # Evaluate individual seed model
                benchmark_rows.append(
                    evaluate_and_save_predictions(key, suite, "full10s", v_full, t_full, y_va, y_te, test_pids, RESULTS_DIR, n_boot=args.n_boot)
                )
                benchmark_rows.append(
                    evaluate_and_save_predictions(key, suite, "masked3x4", v_3x4, t_3x4, y_va, y_te, test_pids, RESULTS_DIR, n_boot=args.n_boot)
                )

                del model
                torch.cuda.empty_cache()

            # Per-architecture multi-seed average (if >1 seed)
            if len(args.seeds) > 1:
                arch_key = f"{suite}_{arch}_mean"
                v_full_m = np.mean(arch_val_full_list, axis=0)
                t_full_m = np.mean(arch_test_full_list, axis=0)
                v_3x4_m = np.mean(arch_val_3x4_list, axis=0)
                t_3x4_m = np.mean(arch_test_3x4_list, axis=0)
                benchmark_rows.append(
                    evaluate_and_save_predictions(arch_key, suite, "full10s", v_full_m, t_full_m, y_va, y_te, test_pids, RESULTS_DIR, n_boot=args.n_boot)
                )
                benchmark_rows.append(
                    evaluate_and_save_predictions(arch_key, suite, "masked3x4", v_3x4_m, t_3x4_m, y_va, y_te, test_pids, RESULTS_DIR, n_boot=args.n_boot)
                )

        # Build Suite-level Diverse Ensemble (equal weights & Fold-9-optimized weights)
        member_keys = list(suite_val_full_logits.keys())
        print(f"\n--- Building [{suite}] Ensemble over {len(member_keys)} models: {member_keys} ---", flush=True)

        # Equal-weight ensemble
        v_full_eq = np.mean([suite_val_full_logits[k] for k in member_keys], axis=0)
        t_full_eq = np.mean([suite_test_full_logits[k] for k in member_keys], axis=0)
        v_3x4_eq = np.mean([suite_val_3x4_logits[k] for k in member_keys], axis=0)
        t_3x4_eq = np.mean([suite_test_3x4_logits[k] for k in member_keys], axis=0)

        benchmark_rows.append(
            evaluate_and_save_predictions(f"{suite}_ensemble_equal", suite, "full10s", v_full_eq, t_full_eq, y_va, y_te, test_pids, RESULTS_DIR, n_boot=args.n_boot)
        )
        benchmark_rows.append(
            evaluate_and_save_predictions(f"{suite}_ensemble_equal", suite, "masked3x4", v_3x4_eq, t_3x4_eq, y_va, y_te, test_pids, RESULTS_DIR, n_boot=args.n_boot)
        )

        # Fold-9-optimized weighted ensemble
        w_full = optimize_ensemble_weights_fold9([suite_val_full_logits[k] for k in member_keys], y_va, seed=42)
        w_3x4 = optimize_ensemble_weights_fold9([suite_val_3x4_logits[k] for k in member_keys], y_va, seed=1337)
        print(f"  [{suite}] Fold-9 opt weights (full10s)  :", dict(zip(member_keys, np.round(w_full, 4))))
        print(f"  [{suite}] Fold-9 opt weights (masked3x4):", dict(zip(member_keys, np.round(w_3x4, 4))))

        v_full_opt = sum(w * suite_val_full_logits[k] for w, k in zip(w_full, member_keys))
        t_full_opt = sum(w * suite_test_full_logits[k] for w, k in zip(w_full, member_keys))
        v_3x4_opt = sum(w * suite_val_3x4_logits[k] for w, k in zip(w_3x4, member_keys))
        t_3x4_opt = sum(w * suite_test_3x4_logits[k] for w, k in zip(w_3x4, member_keys))

        benchmark_rows.append(
            evaluate_and_save_predictions(f"{suite}_ensemble_opt", suite, "full10s", v_full_opt, t_full_opt, y_va, y_te, test_pids, RESULTS_DIR, n_boot=args.n_boot)
        )
        benchmark_rows.append(
            evaluate_and_save_predictions(f"{suite}_ensemble_opt", suite, "masked3x4", v_3x4_opt, t_3x4_opt, y_va, y_te, test_pids, RESULTS_DIR, n_boot=args.n_boot)
        )

        ensemble_meta["suites"][suite] = {
            "in_channels": in_channels,
            "members": member_keys,
            "canonical_best_checkpoints": {a: str(MODEL_DIR / f"{suite}_{a}.pt") for a in args.archs},
            "weights_full10s": {k: float(w) for k, w in zip(member_keys, w_full)},
            "weights_masked3x4": {k: float(w) for k, w in zip(member_keys, w_3x4)},
        }

    # 4. Save Comprehensive Benchmark CSV & JSON
    bench_df = pd.DataFrame(benchmark_rows)
    csv_path = RESULTS_DIR / "benchmark_ptbxl_sota.csv"
    json_path = RESULTS_DIR / "benchmark_ptbxl_sota.json"
    bench_df.to_csv(csv_path, index=False)

    ensemble_meta["total_wall_seconds"] = round(time.time() - t_global, 1)
    ensemble_meta["results"] = benchmark_rows
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(ensemble_meta, f, indent=2)

    print(f"\n{'='*78}")
    print(f"ALL EXPERIMENTS COMPLETE in {(time.time() - t_global)/60:.2f} min!")
    print(f"CSV  -> {csv_path}")
    print(f"JSON -> {json_path}")
    print(f"{'='*78}")


if __name__ == "__main__":
    main()
