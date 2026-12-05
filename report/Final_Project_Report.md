# Radar-Based Fall Detection Using Handcrafted Features, Autoencoders, and Classical Classifiers

**Mokshil Shah**  
College of Computing and Informatics  
University of North Carolina at Charlotte  

*Intro to Machine Learning — Final Course Project*

**Source code:** https://github.com/Mokshil28/intro-ml-radar-fall-detection

---

## 1. Introduction

Falls are a major cause of injury for older adults, and automatic fall detection can support faster assistance while preserving privacy when cameras are undesirable. Millimeter-wave (mmWave) radar measures motion through angle, Doppler, and range heatmaps without capturing identifiable imagery (Jin et al.). This project studies a **supervised binary classification** problem: decide whether a short radar time window corresponds to a **fall** or **non-fall** activity.

The full research pipeline behind this dataset includes mesh reconstruction and deep vision transformers; that stack is outside the scope of an introductory machine learning course. Here we deliberately use syllabus methods—feature engineering, **logistic regression**, **k-nearest neighbors (KNN)**, and a small **autoencoder**—on a large simulated radar window corpus.

### 1.1 Problem statement

Given a fixed-length radar window with three modalities (angle, Doppler, range), predict a binary label \(y \in \{0,1\}\) where \(1\) denotes fall. We compare (A) 27 handcrafted summary features and (B) an 8-dimensional autoencoder latent code as input representations for classical classifiers.

### 1.2 Why this is interesting

Simulated radar windows provide enough samples for careful train/test evaluation while remaining connected to a real sensing problem. The window-level class imbalance also forces metrics beyond raw accuracy, which is an important practical lesson.

---

## 2. Data

### 2.1 Dataset

We use the packaged simulated binary corpus `fall_nonfall_binary_10fps` derived from fall and non-fall radar heatmap sequences. Clips are balanced (1,372 fall + 1,372 non-fall), but each clip is sliced into non-overlapping windows of width 128 time columns with stride 128. The resulting **11,168 windows** are the machine-learning samples:

| Split | Fall | Non-fall | Total |
|------:|-----:|---------:|------:|
| Train | 1,206 | 6,450 | 7,656 |
| Val | 414 | 791 | 1,205 |
| Test | 222 | 2,085 | 2,307 |
| **All** | **1,842** | **9,326** | **11,168** |

Each window stores three float32 maps: angle `(128,128)`, Doppler `(256,128)`, and range `(100,128)`. The raw pack is approximately **16 GB**; for sharing we distribute only the derived feature tables (a few megabytes), which still satisfy the course requirement of ≥10,000 samples and ≥5 features.

### 2.2 Exploratory analysis

Window counts are heavily skewed toward non-fall because many non-fall clips are longer and therefore yield more stride-128 windows. Selected Doppler and range statistics differ between classes (see figures in `report/figures/`). Feature correlations show related temporal/spatial energy measures within each modality.

### 2.3 Preprocessing

For each modality map \(X\), we min-max normalize to \([0,1]\) and compute nine descriptive statistics used in prior radar domain audits: `raw_min`, `raw_span`, `mean`, `std`, `high_fraction`, `low_fraction`, `temporal_diff`, `spatial_diff`, and `bin_centroid`. Concatenating three modalities yields a **27-dimensional** feature vector per window. Features are standardized with a `StandardScaler` fit on the training portion only. Labels use the existing clip-grouped train/val/test splits to reduce leakage from windows of the same clip.

---

## 3. Methods

### 3.1 Logistic regression

Logistic regression models \(P(y=1\mid x)=\sigma(w^\top x+b)\). We use scikit-learn’s implementation with L2 regularization and `class_weight='balanced'` to counteract the non-fall majority (Hosmer et al.; Pedregosa et al.). This method connects directly to probability and linear classification topics from the course.

### 3.2 K-nearest neighbors

KNN predicts by majority vote among the \(k\) nearest training examples in Euclidean feature space after standardization (Cover and Hart). We use \(k=15\) with distance weighting. KNN is non-parametric and serves as a strong baseline when class manifolds are locally smooth.

### 3.3 Autoencoder

An autoencoder is a neural network trained to reconstruct its input through a bottleneck (Hinton and Salakhutdinov; Goodfellow et al.). Our MLP architecture is:

\[
27 \rightarrow 16 \rightarrow 8 \rightarrow 16 \rightarrow 27
\]

with ReLU hidden activations and MSE reconstruction loss, trained only on the train split (early stopping on an internal validation fraction). The **8-D bottleneck** provides a learned nonlinear compression of the handcrafted features. We then classify with logistic regression and KNN on these latents and compare against the original 27-D features.

**Rationale:** logistic regression and KNN satisfy the “at least two algorithms” requirement with clear syllabus alignment; the autoencoder adds an ANN/DNN component for representation learning without requiring a full vision transformer.

---

## 4. Results

### 4.1 Experimental setup

- Fit classifiers on **train+val** windows; evaluate once on the held-out **test** split (2,307 windows).
- Metrics: accuracy, balanced accuracy, fall-class precision/recall/F1, ROC-AUC, and confusion matrices.
- Majority-class baseline on test: always predict non-fall → accuracy ≈ **90.4%** but balanced accuracy **0.5** and fall F1 **0**.

### 4.2 Quantitative results

| Representation | Model | Accuracy | Balanced Acc. | Fall F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Handcrafted 27-D | Logistic Regression | 0.998 | 0.991 | 0.989 | 0.999 |
| Handcrafted 27-D | KNN | 0.989 | 0.970 | 0.944 | 0.994 |
| AE latent 8-D | Logistic Regression | 0.883 | 0.895 | 0.599 | 0.951 |
| AE latent 8-D | KNN | 0.986 | 0.960 | 0.928 | 0.986 |
| — | Majority baseline | 0.904 | 0.500 | 0.000 | — |

Autoencoder reconstruction MSE ≈ **0.086** (train) / **0.108** (val) on standardized features.

### 4.3 Observations

1. On this **simulated** corpus, handcrafted radar summaries are highly separable: logistic regression nearly saturates test metrics. That matches prior sim-only deep models reporting very high in-domain accuracy, but it does **not** imply the same numbers on real radar.
2. KNN is slightly weaker than logistic regression on 27-D features but still far above the majority baseline on fall F1.
3. The 8-D autoencoder preserves enough structure for KNN (fall F1 ≈ 0.93) but hurts linear logistic regression (fall precision drops; many false positives). Compression is useful, yet the linear decision boundary is more fragile in the bottleneck space.
4. Because non-fall dominates the test windows, **balanced accuracy and fall F1** are the right headline metrics; raw accuracy can look strong even for useless predictors.

### 4.4 Potential improvements

Collect/evaluate on real radar trials; try undersampling or focal losses; learn the autoencoder from downsampled heatmaps instead of summary stats; tune \(k\) and regularization with nested validation; report clip-level aggregation of window scores.

---

## 5. Conclusions

We built a complete introductory ML pipeline for radar fall detection on **11,168** labeled windows with **27** handcrafted features, an MLP autoencoder, logistic regression, and KNN. Handcrafted features with logistic regression performed best on the simulated test split, while AE latents remained competitive with KNN. The main lessons are the importance of leakage-aware splits, imbalance-aware metrics, and the gap between strong simulated results and harder real-world transfer.

---

## 6. References

Cover, Thomas, and Peter Hart. “Nearest Neighbor Pattern Classification.” *IEEE Transactions on Information Theory*, vol. 13, no. 1, 1967, pp. 21–27.

Goodfellow, Ian, et al. *Deep Learning*. MIT Press, 2016.

Hinton, G. E., and R. R. Salakhutdinov. “Reducing the Dimensionality of Data with Neural Networks.” *Science*, vol. 313, no. 5786, 2006, pp. 504–507.

Hosmer, David W., et al. *Applied Logistic Regression*. 3rd ed., Wiley, 2013.

Jin, Feng, et al. “mmFall: Fall Detection Using 4-D mmWave Radar and a Hybrid Variational RNN AutoEncoder.” *IEEE Transactions on Automation Science and Engineering*, vol. 19, no. 2, 2022, pp. 1245–1257.

Pedregosa, Fabian, et al. “Scikit-learn: Machine Learning in Python.” *Journal of Machine Learning Research*, vol. 12, 2011, pp. 2825–2830.

---

## 7. Acknowledgement

I used Cursor (AI coding assistant) to help scaffold the project repository, write feature-extraction and training scripts, generate figures, and draft this report. I reviewed and edited the code, ran all experiments locally on the simulated radar feature tables, and verified numerical results in `results/metrics.json`. Online documentation for NumPy, pandas, Matplotlib, and scikit-learn was consulted for API details. No external proprietary fall labels beyond the local simulated corpus were used.
