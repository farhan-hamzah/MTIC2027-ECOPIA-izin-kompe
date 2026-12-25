# MTIC 2027 — ECOPIA: End-to-End Paper-ECG Digitization, Layout-Aware SOTA Classification, Uncertainty Quantification & Explainable AI

Experiment repository for **MTIC 2027** (End-to-End Paper-ECG Image → 12-Lead Digitization → Layout-Aware SOTA Multi-Label Classification → Clinical UQ & XAI).

All datasets, code, and pretrained weights strictly comply with [`access.md`](./access.md):
- **100% public data & public-data weights only** (PTB-XL 1.0.3 official folds 1–8 train / 9 calibration / 10 test; `Open-ECG-Digitizer` pretrained strictly on synthetic CODE-15% with **0% overlap** with PTB-XL Fold 9 & Fold 10).
- Zero private/internal datasets or unauthorized pretrained checkpoints.

---

## Repository Structure

```text
.
├── access.md                          # Strict public-data & allowed-asset compliance rules
├── handover_links.txt                 # Public source links (code, weights, datasets)
└── experiments/
    ├── 01_train_sota_ptbxl.py         # 6-arch SOTA 1D ECG ensemble (Full-10s & 24-ch Layout-Aware 3x4)
    ├── 02_render_paper_ecgs.py        # 3x4 + Lead II paper ECG renderer (Clean & Degraded Mobile Photo)
    ├── 03_digitize_paper_ecgs.py      # GPU batch digitization wrapper for Open-ECG-Digitizer
    ├── 04_mtic_end2end_inference.py   # End-to-end diagnostic benchmark (Naive vs Layout-Aware)
    ├── 05_mtic_uq_experiments.py      # E2E Digitized ClassCover, Selective Abstention (AURC) & Calibration
    ├── 06_mtic_xai_experiments.py     # Integrated Gradients / Grad-CAM Faithfulness & Paper-ECG Overlays
    ├── 07_fetch_chapman_s3.py         # Selective parallel AWS S3 fetch (Chapman-Shaoxing & Ningbo, China)
    ├── 08_chapman_external_end2end.py # Zero-shot cross-country E2E benchmark & UQ audit
    ├── 09_digitization_aware_finetune.py # Option 1: Folds 1–8 real+sim digitization-aware fine-tuning
    ├── 10_chapman_local_adaptation.py # Option 2: Disjoint 200→800 China local calibration & few-shot adaptation
    ├── 11_direct_image_baseline.py    # Option 3: Public ImageNet-1K Direct 2D image-only baselines
    ├── models/
    │   └── norm_stats_folds1_8.npz    # Per-lead normalization statistics fitted strictly on Folds 1–8
    └── results/
        ├── sota_digital/              # PTB-XL Fold 10 digital SOTA benchmark tables & predictions
        ├── digitization/              # Digitization SNR / Pearson r metrics (4,804 images)
        ├── end2end/                   # End-to-end Clean Scan & Degraded Mobile Photo benchmark
        ├── uq/                        # ClassCover, Selective Abstention, Calibration tables & 300 DPI figures
        ├── xai/                       # Faithfulness metrics, Lead-Importance matrix & 6 Paper-ECG Case Cards
        ├── external_chapman/          # Zero-shot cross-country validation tables & 300 DPI figures (China)
        ├── optimization_ft/           # Option 1 & Option 2 tables, predictions & 300 DPI figures
        └── direct_image_baseline/     # Option 3 Direct 2D vs E2E tables, predictions & 300 DPI figure
```

---

## Key Verified Experiment Results (PTB-XL Official Fold 10, 5 Superclasses)

### 1. Digital SOTA & 3×4 Layout Recovery (100% Public PTB-XL Folds 1–8 Only)
| Model / Pipeline | Input | Test10 Macro AUROC (95% CI) | Macro AUPRC | Macro F1 | MI AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dual-Suite 12-Model Ensemble | Digital Full 10s | **0.9362** (0.9299–0.9425) | **0.8429** | 0.7642 | 0.9399 |
| Naive Digital SOTA (`full10s`, 12-ch) | Digital Masked 3×4 | 0.8803 *(−0.0550 drop)* | — | — | 0.8507 |
| **Proposed Layout-Aware (`layout3x4`, 24-ch)** | Digital Masked 3×4 | **0.9361** (0.9299–0.9424) | 0.8401 | 0.7603 | **0.9410** |

### 2. End-to-End Paper-ECG Pipeline (`Open-ECG-Digitizer` → Classifier)
- **GPU Digitization (4,804/4,804 images, 100% success, 1.06 s/img on RTX 4060):**
  - Fold 9 Clean (2,146): Pearson **r = 0.9799**, SNR **15.15 dB**, Lead Recovery **99.59%**
  - Fold 10 Clean (2,158): Pearson **r = 0.9795**, SNR **15.16 dB**, Lead Recovery **99.49%**
  - Fold 10 Degraded Mobile Photos (500): Pearson **r = 0.9613**, SNR **12.07 dB**, Lead Recovery **99.70%**
- **End-to-End Classification:**
  - **Fold 10 Clean Scans (N=2,158):** Naive `0.8714` → **Proposed Layout-Aware `0.9314` (+0.0600 AUROC, p < 0.001; MI +0.0951)**
  - **Fold 10 Degraded Mobile Photos (N=500):** Naive `0.8501` → **Proposed Layout-Aware `0.9198` (+0.0697 AUROC, p < 0.001; MI +0.1274)**, statistically indistinguishable from matched 10s digital oracle (`0.9264`, p = 0.063).

### 3. Application-Driven UQ & XAI
- **End-to-End Digitized ClassCover (Target 90% per class):** Restores HYP coverage from `32.1%` (Fixed) / `69.8%` (Pooled) to **`90.1%`** on Clean Scans; **ClassCover-PAC (δ=0.05)** exceeds 90% across **all 5 classes (`91.3%–92.5%`)**.
- **Quality-Gate Selective Abstention (`u_app_score`):** Cuts Hamming-Error AURC by **−53.4%** (Clean) and **−47.1%** (Mobile Photos); detects Degraded Mobile Photos with **AUROC `0.9983`** (`u_dig_valid`) and auto-escalates `3.75×` more degraded photos for retake/referral.
- **XAI Faithfulness (N=250 Fold 10 Digitized True Positives):** Ensemble Integrated Gradients **Deletion AUC `0.3756`** (−37.1% vs Random `0.5972`, p = 1.36×10⁻⁴¹); 1D Grad-CAM **Insertion AUC `0.7428`**, IG **`0.7184`** (+21.0% vs Random, p = 4.22×10⁻³⁹). Lead attribution recovers clinical Sokolow-Lyon LVH leads (`V5 20.7%, V6 17.8%, V1 13.4%`) directly from digitized paper ECGs.

### 4. Cross-Country Zero-Shot External Validation (Germany PTB-XL → China Chapman-Shaoxing & Ningbo, CC BY 4.0)
Stratified external cohort of **1,000 12-lead ECGs** (NORM 324, MI 123 [100% of all MI in the 45,152-record database], STTC 394, CD 281, HYP 226) fetched selectively from public AWS S3 (`ecg-arrhythmia/1.0.0`), zero overlap with PTB-XL or CODE-15%, evaluated **100% zero-shot** with frozen PTB-XL Folds 1–8 models and Fold-9 calibration:
- **GPU Digitization (1,300/1,300, 100% success):**
  - Clean Paper Scans (N=1,000): Pearson **r = 0.9751**, SNR **14.30 dB**, Lead Recovery **98.80%**
  - Degraded Mobile Photos (N=300): Pearson **r = 0.9492**, SNR **11.17 dB**, Lead Recovery **98.69%**
- **Zero-Shot End-to-End Classification:**
  | Condition | Pipeline | Macro AUROC (95% CI) | Macro AUPRC | Macro F1 | MI AUROC | HYP AUROC |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
  | Digital 10s Oracle (N=1,000) | Dual-Suite 12-Model | **0.8871** (0.8755–0.8985) | 0.7400 | 0.6638 | 0.912 | 0.952 |
  | Clean Paper Scans (N=1,000) | Naive E2E (`full10s`, 12-ch) | 0.8148 (0.7992–0.8296) | 0.6375 | 0.5882 | 0.807 | 0.913 |
  | **Clean Paper Scans (N=1,000)** | **Proposed Layout-Aware (`layout3x4`, 24-ch)** | **0.8810** *(eq: `0.8823`)* | **0.7324** | **0.6572** | **0.908** | **0.940** |
  | Degraded Mobile Photos (N=300) | Naive E2E (`full10s`, 12-ch) | 0.8080 (0.7794–0.8365) | 0.6476 | 0.5940 | 0.779 | 0.911 |
  | **Degraded Mobile Photos (N=300)** | **Proposed Layout-Aware (`layout3x4`, 24-ch)** | **0.8736** (0.8508–0.8956) | **0.7370** | **0.6497** | **0.893** | **0.941** |
  - Paired bootstrap (2,000×): **Clean +0.0661 AUROC** (`[+0.0584, +0.0743]`, p < 0.001) | **Mobile Photo +0.0656 AUROC** (`[+0.0490, +0.0811]`, p < 0.001; vs Digital 10s Oracle gap `−0.0079`, p = 0.085, *statistically indistinguishable*).
- **Zero-Shot Cross-Country UQ (Frozen PTB-XL Fold-9 Thresholds):**
  - **ClassCover-PAC (δ=0.05):** **Macro Coverage `90.1%`** (Clean, |Γ|=2.46) / **`87.7%`** (Mobile Photo, |Γ|=2.48) vs Fixed `70.4%`/`66.2%` and Pooled `85.1%`/`83.4%`.
  - **Quality-Gate Abstention (`u_app_score`):** Cuts Hamming-Error AURC by **−14.9%** (Clean: AUROC `0.8810 → 0.9016` at 80% coverage) and **−14.0%** (Mobile Photo: `0.8736 → 0.8952`).
  - **Physical Photo Quality Gate (`u_dig_valid`):** **AUROC `0.9957`** (Clean vs Degraded), auto-flagging **`34.3%` Mobile Photos vs `9.2%` Clean Scans** (`3.73×` automatic retake/referral escalation).

### 5. Option 1 — Digitization-Aware Fine-Tuning (PTB-XL Folds 1–8 Real + Calibrated Artifacts)
Rendered **6,000 unique PTB-XL Folds 1–8 paper ECGs** (3,000 Clean + 3,000 Degraded Mobile Photos, stored outside Git) and digitized a stratified **1,600-image subset** (`800 Clean: 100% success, r=0.9800, SNR=15.10 dB, lead_rec=99.62%`; `800 Degraded: 100% success, r=0.9627, SNR=12.18 dB, lead_rec=99.85%`). Fine-tuned all 6 `layout3x4` architectures with hybrid minibatches (35% real digitized + 65% calibrated artifact simulation); selected checkpoints & ensemble weights strictly on **PTB-XL Fold 9 Digitized Clean (`0.9355 → 0.9371`, α=1.0)**.

| Benchmark | Pre-FT `layout3x4_opt` | **Dig-Aware FT (`opt`)** | Δ AUROC (p-value) | Macro AUPRC | Macro ECE | PAC-90 (`\|Γ\|`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PTB-XL F10 Clean (N=2,158) | 0.9314 | **0.9325** (0.9258–0.9389) | +0.0011 (p=0.057; **+0.0611 vs Naive, p<0.001**) | 0.8283 → **0.8314** | 0.0301 → **0.0279** | 91.6% (**2.09**) |
| PTB-XL F10 Mobile Photo (N=500) | 0.9198 | **0.9221** (0.9074–0.9364) | +0.0023 (p=0.069; vs Oracle `−0.0044`, p=0.119) | 0.8045 → **0.8083** | 0.0518 → **0.0490** | **91.5%** (**2.14**) |
| Chapman Clean* (N=1,000) | 0.8810 | **0.8825** *(eq: `0.8829`)* | **+0.0015 (p=0.050)** | 0.7324 → 0.7317 | 0.1214 → **0.1143** | 89.9% (**2.44**) |
| Chapman Mobile Photo* (N=300) | 0.8736 | **0.8753** *(eq: `0.8758`)* | +0.0017 (p=0.355) | 0.7370 → **0.7387** | 0.1417 → **0.1272** | 87.5% (**2.42**) |

- **Digital Fold 10 retention (zero-forgetting check):** Masked 3×4 AUROC `0.9343` (Full 10s `0.9336`). *(`*` = 100% zero-shot cross-country.)*

### 6. Option 2 — Local Hospital Recalibration & Few-Shot Adaptation (Chapman-Shaoxing, 200 → 800, 5 Repeats)
Strictly disjoint hospital onboarding (`N_adapt = 200` Clean digitized ECGs → held-out `N_test = 800` Clean & `~240` Degraded Mobile Photos, 0% overlap, 5 stratified repeats, using Option 1 `ft_dig_layout3x4` backbone):

| Condition | Adaptation Tier | Macro AUROC (Mean±SD) | Macro F1 (Mean±SD) | Macro ECE | CC-90 Macro (Min) | PAC-90 Macro (Min, `\|Γ\|`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Clean (N=800) | Tier 0: Zero-Shot (0 ECG) | 0.8817±0.0017 | 0.6453±0.0030 | 0.1135 | 87.2% (77.0%) | 89.8% (79.9%, 2.43) |
| Clean (N=800) | **Tier 1: Local Calib (`<1s` CPU)** | 0.8817±0.0017 | **0.7040±0.0042** | **0.0802** | **90.4% (86.5%)** | **95.3% (92.2%, 2.90)** |
| Clean (N=800) | **Tier 2A: Resid. Probe (`~5s` CPU)** | **0.8930±0.0031** | **0.7256±0.0047** | **0.0780** | **90.1% (86.1%)** | **95.7% (91.8%, 2.90)** |
| Clean (N=800) | Tier 2B: GPU Head FT (200 ECG) | 0.8838±0.0019 | 0.6953±0.0148 | **0.0775** | 89.8% (85.3%) | 95.0% (91.1%, 2.77) |
| Photo (~240) | Tier 0: Zero-Shot (0 ECG) | 0.8771±0.0047 | 0.6474±0.0063 | 0.1266 | 84.9% (72.7%) | 87.2% (73.5%, 2.40) |
| Photo (~240) | **Tier 1: Local Calib (`<1s` CPU)** | 0.8771±0.0047 | **0.6980±0.0157** | **0.0942** | **88.6% (82.1%)** | **95.4% (92.8%, 2.87)** |
| Photo (~240) | **Tier 2A: Resid. Probe (`~5s` CPU)** | **0.8880±0.0085** | **0.7226±0.0163** | **0.0941** | **88.9% (82.2%)** | **95.7% (92.3%, 2.89)** |
| Photo (~240) | Tier 2B: GPU Head FT (200 ECG) | 0.8783±0.0048 | 0.6901±0.0166 | 0.0979 | 87.4% (80.5%) | 94.5% (90.8%, 2.74) |

- With just 200 local hospital paper ECGs and **no GPU retraining**, Tier 2A raises China Clean AUROC to **`0.8930`** (surpassing even the 10s Digital Oracle `0.8871`), boosts Macro F1 by **+8.03%**, cuts ECE by **−31.3%**, and lifts Min-Class ClassCover-PAC coverage from **`79.9% → 91.8%`–`92.2%`** (>90% across all 5 superclasses).

### 7. Option 3 — Head-to-Head vs Direct 2D Image-Only Baselines (Public ImageNet-1K, No Digitization)
Trained strictly on the 6,000 rendered PTB-XL Folds 1–8 paper ECGs using public `torchvision` ImageNet-1K weights ONLY (never `aimed --init ecg` or `cinc_of5`): `convnext_tiny_384` (matching `aimed_physionet2024` family), `convnext_tiny_512x640`, `resnet50_512x640`, and equal-weight `direct2d_ensemble` (selected on Fold 9 Clean).

| Benchmark | `convnext_tiny_384` (2D) | `direct2d_ensemble` (3-m) | **Proposed E2E (Opt1)** | Δ vs `convnext_tiny_384` | Δ vs `direct2d_ensemble` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PTB-XL F10 Clean (N=2,158) | 0.9179 (F1 0.7361) | 0.9253 (F1 0.7475) | **0.9325 (F1 0.7523)** | **+0.0146** (p < 0.001) | **+0.0072** (p = 0.002) |
| PTB-XL F10 Photo (N=500) | 0.9056 (F1 0.7030) | 0.9132 (F1 0.7205) | **0.9221 (F1 0.7265)** | **+0.0164** (p < 0.001) | **+0.0088** (p = 0.035) |
| Chapman Clean* (N=1,000) | 0.8519 (F1 0.6363) | 0.8675 (F1 0.6454) | **0.8825 (F1 0.6480)** | **+0.0306** (p < 0.001) | **+0.0150** (p < 0.001) |
| Chapman Photo* (N=300) | 0.8522 (F1 0.6398) | 0.8563 (F1 0.6432) | **0.8753 (F1 0.6477)** | **+0.0230** (p = 0.004) | **+0.0189** (p = 0.004) |

- All **8/8 paired bootstrap tests (2,000×)** significantly favor the proposed 2-stage digitization + layout-aware 1D pipeline, with the largest advantage on **cross-country zero-shot generalization** (`+3.06%` vs `convnext_tiny_384` on China Clean; `+5%` on conduction disturbance `CD` vs `direct2d_ensemble`).

---

## Reproducing Large Artifacts (Excluded from Git)
1. Download PTB-XL 1.0.3 signals (`X_100hz_float32.npy`, `metadata_clean.parquet`) and allowed `Open-ECG-Digitizer` weights listed in [`handover_links.txt`](./handover_links.txt).
2. Run:
   - `experiments/01_train_sota_ptbxl.py`
   - `experiments/02_render_paper_ecgs.py`
   - `experiments/03_digitize_paper_ecgs.py`
   - `experiments/04_mtic_end2end_inference.py`
   - `experiments/05_mtic_uq_experiments.py`
   - `experiments/06_mtic_xai_experiments.py`
   - *(Optional External Validation)* `experiments/07_fetch_chapman_s3.py` → `experiments/08_chapman_external_end2end.py`
   - *(Optimization & SOTA Comparisons)* `experiments/09_digitization_aware_finetune.py` → `experiments/10_chapman_local_adaptation.py` → `experiments/11_direct_image_baseline.py`
