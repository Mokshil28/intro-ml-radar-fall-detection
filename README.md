# Radar-Based Fall Detection Using Statistical Feature Extraction, Autoencoders, and Classical Machine Learning Algorithms

**Author:** Mokshil Shah  
**Course:** Introduction to Machine Learning — Final Course Project | Fall 2026  
**GitHub:** https://github.com/Mokshil28/intro-ml-radar-fall-detection  
**Submitted report:** [`report/Radar_Fall_Detection_Final_Report.pdf`](report/Radar_Fall_Detection_Final_Report.pdf)

## Project summary

This repository supports the submitted final report. The task is **supervised binary classification** of simulated mmWave radar windows as **fall** vs **non-fall**.

Pipeline:
1. Extract **27 statistical features** from angle / Doppler / range heatmaps (11,168 windows)
2. Train an **autoencoder** (`27 → 16 → 8 → 16 → 27`) and keep the **8-D** bottleneck codes
3. Train **logistic regression** and **KNN** on both feature sets
4. Compare using accuracy, balanced accuracy, fall F1, and confusion matrices

Best result in the report: **logistic regression + statistical features** (99.78% test accuracy, 98.87% fall F1) on **simulated** data only.

## Shared data (not the 16 GB raw heatmaps)

| File | Contents |
|------|----------|
| `data/features.csv` | 11,168 windows × 27 statistical features + labels/splits |
| `data/ae_latents.csv` | 8-D autoencoder codes for the same windows |
| `report/Radar_Fall_Detection_Final_Report.pdf` | Submitted project report |
| `report/figures/` | Figures used in the report |

Raw source (local only): `/Volumes/data/fall down/radar_data/fall_nonfall_binary_10fps/`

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
# Rebuild features only if you have the local 16 GB pack:
# python src/extract_features.py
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
