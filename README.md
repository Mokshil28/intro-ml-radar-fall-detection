# Radar Fall Detection with Classical ML + Autoencoder

**Author:** Mokshil Shah
**GitHub:** https://github.com/Mokshil28/intro-ml-radar-fall-detection




Course final project: classify **fall vs non-fall** from simulated mmWave radar heatmap **windows** using handcrafted features, a small MLP autoencoder, Logistic Regression, and K-Nearest Neighbors.

## Why the shared repo is small

The raw binary heatmap pack (`fall_nonfall_binary_10fps`) is about **16 GB** on disk. This repository **does not** include those `.npy` files.

What *is* shared (and is enough to reproduce the ML results):

- `data/features.csv` — **11,168** windows × **27** handcrafted features + labels/splits
- `data/ae_latents.csv` — **8-D** autoencoder bottleneck codes for the same windows
- training/eval code, figures, and the project report

## Dataset definition

| Level | Count | Meaning |
|-------|------:|---------|
| Clips | 2,744 | Full fall / non-fall sequences (balanced 1,372 / 1,372) |
| Windows | 11,168 | Fixed-length time slices (`window=128`, `stride=128`) used as ML samples |

Source (local, read-only):

`/Volumes/data/fall down/radar_data/fall_nonfall_binary_10fps/`

## Setup

```bash
cd "/Volumes/data/final course project"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce

If you already have `data/features.csv` (shipped in this repo):

```bash
source .venv/bin/activate
python src/train_autoencoder.py
python src/train_models.py
python src/copy_sample_figures.py   # needs local raw NPY pack
```

To rebuild features from the local 16 GB pack:

```bash
python src/extract_features.py \
  --data-root "/Volumes/data/fall down/radar_data/fall_nonfall_binary_10fps"
```

## Models

1. **Handcrafted 27-D features** (9 stats × angle/doppler/range)
2. **MLP autoencoder** `27 → 16 → 8 → 16 → 27` (MSE reconstruction)
3. **Logistic Regression** (`class_weight=balanced`) and **KNN** (`k=15`) on both representations

## Project layout

```
src/           extraction, AE, classifiers
data/          features.csv, ae_latents.csv
models/        autoencoder.joblib
results/       metrics JSON/CSV
report/        figures + Final_Project_Report
notebooks/     EDA / AE / train walkthroughs
```

## License / data note

Raw radar corpora remain on the authoring machine. Redistribute only derived feature tables unless you host the raw pack separately (Drive/Zenodo).
