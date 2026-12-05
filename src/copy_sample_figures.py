"""Copy a few example heatmap PNGs for the report (optional visual samples)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

DATA = Path("/Volumes/data/fall down/radar_data/fall_nonfall_binary_10fps/dataset")


def save_triplet(split, label, name, out_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for ax, mod in zip(axes, ("angle", "doppler", "range")):
        arr = np.load(DATA / split / mod / label / name)
        im = ax.imshow(arr, aspect="auto", origin="lower")
        ax.set_title(mod)
        ax.set_xlabel("time")
        ax.set_ylabel("bin")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"{label} | {name}")
    fig.tight_layout()
    out = out_dir / f"sample_{label}_{split}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "report" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    def first_real(globber):
        for p in sorted(globber):
            if not p.name.startswith('._'):
                return p.name
        raise FileNotFoundError(globber)
    fall = first_real((DATA / "train" / "angle" / "fall").glob("*.npy"))
    non = first_real((DATA / "train" / "angle" / "non_fall").glob("*.npy"))
    p1 = save_triplet("train", "fall", fall, out_dir)
    p2 = save_triplet("train", "non_fall", non, out_dir)
    print(p1)
    print(p2)


if __name__ == "__main__":
    main()
