"""Train a small MLP autoencoder on handcrafted features; export 8-D latents."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import joblib

META_COLS = ["window_id", "clip_id", "split", "label", "y", "filename"]


def load_features(path: Path):
    df = pd.read_csv(path)
    feature_cols = [c for c in df.columns if c not in META_COLS]
    return df, feature_cols


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--bottleneck", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--max-iter", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20260803)
    args = parser.parse_args()

    root = args.project_root
    df, feature_cols = load_features(root / "data" / "features.csv")
    X = df[feature_cols].to_numpy(dtype=np.float64)
    train_mask = df["split"].to_numpy() == "train"
    val_mask = df["split"].to_numpy() == "val"

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_mask])
    X_all = scaler.transform(X)
    X_val = X_all[val_mask]

    # Encoder-decoder via MLPRegressor reconstructing inputs.
    # Hidden layers: 27 -> 16 -> 8 -> 16 -> 27 approximated by stacked MLP
    # with hidden=(16, bottleneck, 16) and output dim = n_features.
    ae = MLPRegressor(
        hidden_layer_sizes=(args.hidden, args.bottleneck, args.hidden),
        activation="relu",
        solver="adam",
        max_iter=args.max_iter,
        random_state=args.seed,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        learning_rate_init=1e-3,
    )
    ae.fit(X_train, X_train)

    # Extract bottleneck activations with a forward pass through the network.
    # sklearn MLPRegressor stores coefs_/intercepts_ for each layer.
    def forward_to_bottleneck(X_scaled: np.ndarray) -> np.ndarray:
        # layers: input->h1(16)->bottleneck(8)->h2(16)->out
        h = X_scaled
        # layer 0: -> hidden
        h = np.maximum(0.0, h @ ae.coefs_[0] + ae.intercepts_[0])
        # layer 1: -> bottleneck
        h = np.maximum(0.0, h @ ae.coefs_[1] + ae.intercepts_[1])
        return h

    latents = forward_to_bottleneck(X_all)
    recon = ae.predict(X_all)
    mse_all = np.mean((X_all - recon) ** 2, axis=1)
    mse_train = float(np.mean((X_train - ae.predict(X_train)) ** 2))
    mse_val = float(np.mean((X_val - ae.predict(X_val)) ** 2))

    latent_cols = [f"z{i}" for i in range(args.bottleneck)]
    out = df[META_COLS].copy()
    for i, c in enumerate(latent_cols):
        out[c] = latents[:, i]
    out["recon_mse"] = mse_all
    out_path = root / "data" / "ae_latents.csv"
    out.to_csv(out_path, index=False)

    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"scaler": scaler, "ae": ae, "feature_cols": feature_cols, "latent_cols": latent_cols},
        models_dir / "autoencoder.joblib",
    )

    metrics = {
        "architecture": f"{len(feature_cols)} -> {args.hidden} -> {args.bottleneck} -> {args.hidden} -> {len(feature_cols)}",
        "n_features": len(feature_cols),
        "bottleneck": args.bottleneck,
        "train_recon_mse": mse_train,
        "val_recon_mse": mse_val,
        "n_iter": int(getattr(ae, "n_iter_", args.max_iter)),
        "latent_path": str(out_path),
    }
    (root / "results" / "ae_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Wrote {out_path} shape={out.shape}")


if __name__ == "__main__":
    main()
