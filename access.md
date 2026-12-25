# Data and model access, MTIC KTI

## Rules

- Use only public data.
- Use only weights trained on public data.
- Never use Rifqi's internal data, or anything trained, tuned or computed on it.
- Never use weights trained on another group's private data.
- Pretrained weights are allowed when all their training data is public.
- Anything not listed under Allowed: ask Rifqi first.
- The handover zip contains no internal data.

## Allowed

Code
- [Open-ECG-Digitizer](https://github.com/Ahus-AIM/Open-ECG-Digitizer)
- [ECG-Digitiser](https://github.com/felixkrones/ECG-Digitiser)
- [ecg_ptbxl_benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking)
- [aimed_physionet2024](https://github.com/fmenegui/aimed_physionet2024), code only

Weights (training data)
- Open-ECG-Digitizer segmentation model (synthetic images from CODE-15%)
- Open-ECG-Digitizer lead name model (synthetic lead text)
- ECG-Digitiser M1 and M3 (synthetic images from PTB-XL)
- [PTB-XL benchmark](https://datacloud.hhi.fraunhofer.de/s/gLkjQL94d7FXBbS) models and predictions (PTB-XL)
- [yunussgultekiin/ptbxl-ecg-cardiac-condition-detection](https://huggingface.co/yunussgultekiin/ptbxl-ecg-cardiac-condition-detection) (PTB-XL)
- [Steenslid/ecg-ptbxl-classification](https://huggingface.co/Steenslid/ecg-ptbxl-classification) (PTB-XL)

## Not allowed

- Rifqi's internal datasets
- Any weight, checkpoint, threshold, prediction, result or file from Rifqi that is not listed under Allowed
- [fmenegui/cinc_of5](https://huggingface.co/fmenegui/cinc_of5) and `pretrained_cinc_of5` (pretrained on private InCor hospital data)
- `python download_weights.py` and `train.py --init ecg` in aimed_physionet2024
- ECGFounder (pretrained on private hospital data)

## Image ECG datasets with classification labels

Render from public signals (images, digitization labels and classification labels)
- [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) + [ECG-Image-Kit](https://github.com/alphanumericslab/ecg-image-kit). CC BY 4.0 data. Five superclasses. Keep the PTB-XL folds.
- [Chapman-Shaoxing and Ningbo](https://physionet.org/content/ecg-arrhythmia/1.0.0/) + ECG-Image-Kit. CC BY 4.0. Rhythm and diagnosis codes.
- [CODE-15%](https://zenodo.org/records/4916206) + ECG-Image-Kit. CC BY 4.0. Six abnormalities. Not for testing Open-ECG-Digitizer, which was trained on it.

Ready-made images
- [ECG-Image-Database](https://www.kaggle.com/datasets/physionet/ecg-image-database). Real scans and photos, paired signals. CC BY-ND 4.0. 36 GB. Class labels only by joining its PTB-XL records (977) to PTB-XL.
- [PM-ECG-ID](https://zenodo.org/records/13617673). Images from 100 PTB-XL records, paired signals, labels from PTB-XL. GPL-3.0 or later. 34 GB.
- [Cardiac patient ECG images](https://data.mendeley.com/datasets/gwbz3fsgp8/2). 929 images: MI 240, abnormal heartbeat 233, history of MI 172, normal 284. CC BY 4.0. No digitization labels.
- [ECGBench](https://huggingface.co/datasets/PULSE-ECG/ECGBench). Test images with answers from PTB-XL, CODE-15%, CPSC and G12EC. License not stated.

## Test split

Check that no test record was used to train the digitizer or the classifier. ECG-Digitiser was trained on PTB-XL renders.
