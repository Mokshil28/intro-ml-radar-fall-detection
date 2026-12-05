"""Train Logistic Regression and KNN on handcrafted features and AE latents."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

META_COLS = ["window_id", "clip_id", "split", "label", "y", "filename"]


def evaluate(y_true, y_pred, y_prob=None):
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_fall": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_fall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_fall": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_prob is not None:
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            out["roc_auc"] = None
    return out


def plot_confusion(cm, title, path: Path):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["non_fall", "fall"],
        yticklabels=["non_fall", "fall"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_roc(y_true, y_prob, title, path: Path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.plot(fpr, tpr, label=f"AUC={roc_auc_score(y_true, y_prob):.3f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_suite(name, X_train, y_train, X_test, y_test, out_dir: Path, fig_dir: Path):
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=20260803,
        ),
        "knn": KNeighborsClassifier(n_neighbors=15, weights="distance"),
    }

    results = {}
    for model_name, model in models.items():
        model.fit(Xtr, y_train)
        pred = model.predict(Xte)
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(Xte)[:, 1]
        else:
            prob = None
        metrics = evaluate(y_test, pred, prob)
        results[model_name] = metrics
        tag = f"{name}_{model_name}"
        plot_confusion(
            np.array(metrics["confusion_matrix"]),
            f"{name} / {model_name}",
            fig_dir / f"cm_{tag}.png",
        )
        if prob is not None:
            plot_roc(y_test, prob, f"{name} / {model_name}", fig_dir / f"roc_{tag}.png")
        print(tag, json.dumps({k: metrics[k] for k in metrics if k != "confusion_matrix"}))
    (out_dir / f"metrics_{name}.json").write_text(json.dumps(results, indent=2))
    return results


def make_eda_plots(feat_df: pd.DataFrame, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    # Class balance by split
    counts = feat_df.groupby(["split", "label"]).size().reset_index(name="n")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    sns.barplot(data=counts, x="split", y="n", hue="label", ax=ax)
    ax.set_title("Window counts by split and class")
    ax.set_ylabel("Number of windows")
    fig.tight_layout()
    fig.savefig(fig_dir / "class_balance_by_split.png", dpi=160)
    plt.close(fig)

    feature_cols = [c for c in feat_df.columns if c not in META_COLS]
    # Correlation heatmap (sample of features for readability: mean/std/temporal per modality)
    focus = [
        c
        for c in feature_cols
        if any(k in c for k in ("_mean", "_std", "_temporal_diff", "_bin_centroid", "_high_fraction"))
    ]
    corr = feat_df[focus].corr()
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(corr, cmap="vlag", center=0, ax=ax, square=True)
    ax.set_title("Feature correlation (selected stats)")
    fig.tight_layout()
    fig.savefig(fig_dir / "feature_correlation.png", dpi=160)
    plt.close(fig)

    # Distribution comparison for a few key features
    key = ["doppler_std", "doppler_temporal_diff", "range_bin_centroid", "angle_mean"]
    key = [k for k in key if k in feature_cols]
    melt = feat_df.melt(id_vars=["label"], value_vars=key, var_name="feature", value_name="value")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=melt, x="feature", y="value", hue="label", ax=ax)
    ax.set_title("Selected feature distributions by class")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(fig_dir / "feature_boxplots.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()
    root = args.project_root
    fig_dir = root / "report" / "figures"
    res_dir = root / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    feat = pd.read_csv(root / "data" / "features.csv")
    lat = pd.read_csv(root / "data" / "ae_latents.csv")
    make_eda_plots(feat, fig_dir)

    feature_cols = [c for c in feat.columns if c not in META_COLS]
    latent_cols = [c for c in lat.columns if c.startswith("z")]

    train = feat["split"] == "train"
    test = feat["split"] == "test"
    # Use train+val for final fit to match common classical-ML practice while
    # respecting the held-out test split from the binary pack.
    fit = feat["split"].isin(["train", "val"])

    y_fit = feat.loc[fit, "y"].to_numpy()
    y_test = feat.loc[test, "y"].to_numpy()

    all_metrics = {}
    all_metrics["handcrafted_27d"] = run_suite(
        "handcrafted_27d",
        feat.loc[fit, feature_cols].to_numpy(),
        y_fit,
        feat.loc[test, feature_cols].to_numpy(),
        y_test,
        res_dir,
        fig_dir,
    )
    all_metrics["ae_latent_8d"] = run_suite(
        "ae_latent_8d",
        lat.loc[fit, latent_cols].to_numpy(),
        y_fit,
        lat.loc[test, latent_cols].to_numpy(),
        y_test,
        res_dir,
        fig_dir,
    )

    # Majority baseline on test
    maj = int(np.bincount(y_fit).argmax())
    maj_pred = np.full_like(y_test, maj)
    all_metrics["majority_baseline"] = evaluate(y_test, maj_pred)
    (res_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2))

    # Summary table CSV
    rows = []
    for rep, models in all_metrics.items():
        if rep == "majority_baseline":
            rows.append({"representation": rep, "model": "majority", **{
                k: models[k] for k in models if k != "confusion_matrix"
            }})
            continue
        for model_name, m in models.items():
            rows.append(
                {
                    "representation": rep,
                    "model": model_name,
                    **{k: m[k] for k in m if k != "confusion_matrix"},
                }
            )
    pd.DataFrame(rows).to_csv(res_dir / "metrics_table.csv", index=False)
    print("Wrote", res_dir / "metrics.json")


if __name__ == "__main__":
    main()
