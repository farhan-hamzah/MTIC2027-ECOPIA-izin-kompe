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
    ├── models/
    │   └── norm_stats_folds1_8.npz    # Per-lead normalization statistics fitted strictly on Folds 1–8
    └── results/
        ├── sota_digital/              # PTB-XL Fold 10 digital SOTA benchmark tables & predictions
        ├── digitization/              # Digitization SNR / Pearson r metrics (4,804 images)
        ├── end2end/                   # End-to-end Clean Scan & Degraded Mobile Photo benchmark
        ├── uq/                        # ClassCover, Selective Abstention, Calibration tables & 300 DPI figures
        └── xai/                       # Faithfulness metrics, Lead-Importance matrix & 6 Paper-ECG Case Cards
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
