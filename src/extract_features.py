"""Extract 27-D handcrafted features from fall_nonfall_binary_10fps windows.

Reads angle/doppler/range NPY trees (read-only) and writes data/features.csv.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_KEYS = [
    "raw_min",
    "raw_span",
    "mean",
    "std",
    "high_fraction",
    "low_fraction",
    "temporal_diff",
    "spatial_diff",
    "bin_centroid",
]
MODALITIES = ("angle", "doppler", "range")
DEFAULT_DATA_ROOT = Path(
    "/Volumes/data/fall down/radar_data/fall_nonfall_binary_10fps"
)


def modality_features(array: np.ndarray) -> dict[str, float]:
    """Match hm_aug/audit_domain_gap.py::features."""
    x = np.asarray(array, dtype=np.float32)
    lo, hi = float(x.min()), float(x.max())
    u = (x - lo) / max(hi - lo, 1e-8)
    mass = float(u.sum()) + 1e-8
    return {
        "raw_min": lo,
        "raw_span": hi - lo,
        "mean": float(u.mean()),
        "std": float(u.std()),
        "high_fraction": float((u > 0.75).mean()),
        "low_fraction": float((u < 0.1).mean()),
        "temporal_diff": float(np.abs(np.diff(u, axis=1)).mean()),
        "spatial_diff": float(np.abs(np.diff(u, axis=0)).mean()),
        "bin_centroid": float(
            (u.sum(axis=1) * np.linspace(0.0, 1.0, u.shape[0])).sum() / mass
        ),
    }


def parse_clip_id(stem: str, label: str) -> str:
    """Derive a clip id from window filename stem."""
    # fall_..._w0000 / non_fall_..._w0000
    base = re.sub(r"_w\d+$", "", stem)
    prefix = f"{label}_"
    if base.startswith(prefix):
        base = base[len(prefix) :]
    return f"{label}:{base}"


def iter_windows(dataset_root: Path):
    for split in ("train", "val", "test"):
        for label in ("fall", "non_fall"):
            angle_dir = dataset_root / split / "angle" / label
            if not angle_dir.is_dir():
                continue
            for angle_path in sorted(angle_dir.glob("*.npy")):
                if angle_path.name.startswith("._"):
                    continue
                name = angle_path.name
                doppler_path = dataset_root / split / "doppler" / label / name
                range_path = dataset_root / split / "range" / label / name
                if not doppler_path.exists() or not range_path.exists():
                    continue
                yield split, label, angle_path, doppler_path, range_path


def extract_all(data_root: Path, project_root: Path) -> pd.DataFrame:
    dataset_root = data_root / "dataset"
    rows = []
    for split, label, a_path, d_path, r_path in iter_windows(dataset_root):
        feats = {}
        for mod, path in zip(MODALITIES, (a_path, d_path, r_path)):
            arr = np.load(path)
            mf = modality_features(arr)
            for k, v in mf.items():
                feats[f"{mod}_{k}"] = v
        stem = a_path.stem
        rows.append(
            {
                "window_id": stem,
                "clip_id": parse_clip_id(stem, label),
                "split": split,
                "label": label,
                "y": 1 if label == "fall" else 0,
                "filename": a_path.name,
                **feats,
            }
        )
    df = pd.DataFrame(rows)
    feature_cols = [f"{m}_{k}" for m in MODALITIES for k in FEATURE_KEYS]
    meta = ["window_id", "clip_id", "split", "label", "y", "filename"]
    return df[meta + feature_cols]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Path to fall_nonfall_binary_10fps",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()
    out_csv = args.project_root / "data" / "features.csv"
    schema_path = args.project_root / "data" / "feature_schema.json"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    print(f"Reading windows from {args.data_root / 'dataset'} ...")
    df = extract_all(args.data_root, args.project_root)
    df.to_csv(out_csv, index=False)

    feature_cols = [c for c in df.columns if c not in {
        "window_id", "clip_id", "split", "label", "y", "filename"
    }]
    schema = {
        "n_samples": int(len(df)),
        "n_features": len(feature_cols),
        "feature_columns": feature_cols,
        "label_mapping": {"non_fall": 0, "fall": 1},
        "splits": df["split"].value_counts().to_dict(),
        "class_counts": df["label"].value_counts().to_dict(),
        "source_data_root": str(args.data_root),
        "feature_recipe": (
            "Per modality (angle, doppler, range): raw_min, raw_span, mean, std, "
            "high_fraction, low_fraction, temporal_diff, spatial_diff, bin_centroid "
            "on min-max normalized map (same as hm_aug/audit_domain_gap.py)."
        ),
    }
    schema_path.write_text(json.dumps(schema, indent=2))
    print(f"Wrote {out_csv} with shape {df.shape}")
    print(json.dumps(schema["splits"], indent=2))
    print(json.dumps(schema["class_counts"], indent=2))


if __name__ == "__main__":
    main()
