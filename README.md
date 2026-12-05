# Radar-Based Fall Detection Using Statistical Feature Extraction, Autoencoders, and Classical Machine Learning Algorithms

**Author:** Mokshil Shah  
**Course:** Introduction to Machine Learning — Final Course Project | Fall 2026  
**University:** UNC Charlotte, College of Computing and Informatics  

**Report:** [`report/Radar_Fall_Detection_Final_Report.pdf`](report/Radar_Fall_Detection_Final_Report.pdf)  
**Code:** https://github.com/Mokshil28/intro-ml-radar-fall-detection  
**Full radar window dataset:** https://drive.google.com/drive/folders/1IlxskQoVABPyScMHNb15S48vUEv_SL1z?usp=drive_link

---

## What this project is

This project asks a focused question from the Intro to ML syllabus:

**Can simulated mmWave radar windows tell a fall apart from everyday motion using classical ML?**

Radar is useful here because it can monitor motion without a camera. The hard part is that ordinary actions (sitting quickly, bending, lying down) can look similar to falls in radar. This repo implements the full experiment described in the submitted report: feature extraction, an autoencoder, two classifiers, and a careful comparison under class imbalance.

---

## What I did

1. **Defined the task** as supervised binary classification: each fixed-length radar window is labeled **fall (1)** or **non-fall (0)** using angle, Doppler, and range heatmaps.

2. **Used the simulated pack** `fall_nonfall_binary_10fps`:
   - 2,744 clips (1,372 fall + 1,372 non-fall)
   - sliced into **11,168** non-overlapping windows (width 128, stride 128)
   - each window is one training/eval sample

3. **Explored the data**
   - showed example fall vs non-fall heatmaps
   - documented **window-level imbalance** (test set ≈ 90.38% non-fall), even though clips are balanced
   - plotted feature distributions and correlations

4. **Built 27 statistical features** per window  
   Nine summary stats × three modalities (angle / Doppler / range), including mean, std, high-intensity fraction, temporal difference, and bin centroid. Features were standardized using training-set statistics. Splits stay **clip-grouped** to reduce leakage.

5. **Trained an autoencoder** with architecture `27 → 16 → 8 → 16 → 27` (MSE reconstruction) and exported the **8-D** bottleneck codes (about 70% fewer features).

6. **Trained two classifiers** on both representations:
   - **Logistic regression** with balanced class weights
   - **KNN** (k=15, distance weighting)

7. **Evaluated properly for imbalance** using accuracy, balanced accuracy, fall precision/recall/F1, ROC-AUC, and confusion matrices — not accuracy alone. Included a majority-class baseline that gets ~90% accuracy while detecting **zero** falls.

---

## Main results (from the report)

| Setup | What happened |
|------|----------------|
| Statistical features + **logistic regression** | **Best overall**: 99.78% test accuracy, 98.87% fall F1 |
| Statistical features + KNN | Strong, slightly more errors than LR |
| Autoencoder 8-D + KNN | Still competitive after compression |
| Autoencoder 8-D + logistic regression | Much worse (many false positives) |
| Always predict non-fall | ~90% accuracy, but useless for fall detection |

**Takeaway:** on this **simulated** dataset, the original 27 statistical features with logistic regression worked best. Compressing features with an autoencoder did not improve classification; it hurt the linear model more than KNN. These numbers are **not** a claim about physical radar in a real home.

---

## Repo contents

| Path | Role |
|------|------|
| `data/features.csv` | 11,168 × 27 statistical features + labels/splits |
| `data/ae_latents.csv` | 8-D autoencoder codes |
| `src/` | Feature extraction, autoencoder, LR/KNN training |
| `models/` | Saved autoencoder |
| `results/` | Metrics tables/JSON |
| `report/` | Submitted PDF + figures |
| `notebooks/` | Short walkthroughs |

The raw `.npy` heatmap windows are on Google Drive (too large for GitHub):  
https://drive.google.com/drive/folders/1IlxskQoVABPyScMHNb15S48vUEv_SL1z?usp=drive_link

---

## How to reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Classifiers/AE from the shared CSVs:
python src/train_autoencoder.py --max-iter 800
python src/train_models.py

# Optional: rebuild features after downloading the Drive archive
# python src/extract_features.py --data-root /path/to/fall_nonfall_binary_10fps
```

Extract the Drive archive:
```bash
brew install zstd
zstd -d -c fall_nonfall_binary_10fps_windows.tar.zst | tar -xf -
```
