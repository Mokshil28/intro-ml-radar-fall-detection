# Radar-Based Fall Detection Using Statistical Feature Extraction, Autoencoders, and Classical Machine Learning Algorithms

**Author:** Mokshil Shah  
**Course:** Introduction to Machine Learning — Final Course Project | Fall 2026  
**GitHub:** https://github.com/Mokshil28/intro-ml-radar-fall-detection  
**Submitted report:** [`report/Radar_Fall_Detection_Final_Report.pdf`](report/Radar_Fall_Detection_Final_Report.pdf)  
**Full radar window dataset (Google Drive):** https://drive.google.com/drive/folders/1IlxskQoVABPyScMHNb15S48vUEv_SL1z?usp=drive_link

## Project summary

This repository supports the submitted final report. The task is **supervised binary classification** of simulated mmWave radar windows as **fall** vs **non-fall**.

Pipeline:
1. Extract **27 statistical features** from angle / Doppler / range heatmaps (11,168 windows)
2. Train an **autoencoder** (`27 → 16 → 8 → 16 → 27`) and keep the **8-D** bottleneck codes
3. Train **logistic regression** and **KNN** on both feature sets
4. Compare using accuracy, balanced accuracy, fall F1, and confusion matrices

Best result in the report: **logistic regression + statistical features** (99.78% test accuracy, 98.87% fall F1) on **simulated** data only.

## Data

### In this GitHub repo
| File | Contents |
|------|----------|
| `data/features.csv` | 11,168 windows × 27 statistical features + labels/splits |
| `data/ae_latents.csv` | 8-D autoencoder codes for the same windows |
| `report/Radar_Fall_Detection_Final_Report.pdf` | Submitted project report |
| `report/figures/` | Figures used in the report |

These tables are enough to reproduce the autoencoder and classifier results.

### Full window heatmaps (Google Drive)
The original angle / Doppler / range `.npy` window pack is too large for GitHub (~16 GB on disk; compressed archive ~2.1 GB).

**Download folder:** https://drive.google.com/drive/folders/1IlxskQoVABPyScMHNb15S48vUEv_SL1z?usp=drive_link

Archive name: `fall_nonfall_binary_10fps_windows.tar.zst`

Extract:
```bash
brew install zstd
zstd -d -c fall_nonfall_binary_10fps_windows.tar.zst | tar -xf -
```

Then rebuild features if needed:
```bash
python src/extract_features.py --data-root /path/to/fall_nonfall_binary_10fps
```

## Setup

```bash
cd "/Volumes/data/final course project"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce experiments

```bash
source .venv/bin/activate
# Optional: rebuild features from the Drive/local heatmap pack
# python src/extract_features.py --data-root /path/to/fall_nonfall_binary_10fps
python src/train_autoencoder.py --max-iter 800
python src/train_models.py
```

## Layout

```
src/       feature extraction, autoencoder, classifiers
data/      features.csv, ae_latents.csv
models/    trained autoencoder
results/   metrics JSON/CSV
report/    submitted PDF + figures
notebooks/ EDA / AE / eval walkthroughs
```
