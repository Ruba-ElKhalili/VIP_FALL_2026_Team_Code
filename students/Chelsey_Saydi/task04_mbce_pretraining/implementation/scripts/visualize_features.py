"""Frequency-domain feature visualization (Figure 2).

Reproduces the two analyses in the paper:

  (a) a UMAP projection of per-image spectral features, colored by dataset, to
      reveal dataset-specific clustering (Figure 2a);
  (b) a pair plot of the top-4 spectral components (via PCA of the FFT
      log-magnitude spectrum), colored by pathology class (Figure 2b).

UMAP and seaborn are optional: if ``umap-learn`` is missing the script falls
back to a 2-D PCA projection, and if ``seaborn`` is missing it uses a matplotlib
scatter-matrix. Both cases are reported in the console.

Example
-------
    python scripts/visualize_features.py \
        --data_dirs dataset/labeled/test/BUSBRA dataset/labeled/test/BUSI \
                    dataset/labeled/test/LEPset dataset/labeled/test/LIVERUSG \
        --out_dir visualizations --max_per_dataset 300
"""

import argparse
import os

import _bootstrap  # noqa: F401  (adds repo root to sys.path)
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA

from mbce.data.datasets import IMAGE_EXTENSIONS
from mbce.data.spectral import log_magnitude_spectrum, preprocess_grayscale

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def gather_samples(data_dirs, max_per_dataset):
    """Return (paths, dataset_labels, class_labels) across the given folders."""
    paths, datasets_, classes = [], [], []
    for d in data_dirs:
        if not os.path.isdir(d):
            print(f"Skipping missing dir: {d}")
            continue
        name = os.path.basename(d.rstrip("/"))
        collected = 0
        for base, _dirs, files in os.walk(d):
            for f in sorted(files):
                if not f.lower().endswith(IMAGE_EXTENSIONS):
                    continue
                cls = os.path.basename(base)
                if os.path.abspath(base) == os.path.abspath(d):
                    cls = "unknown"
                paths.append(os.path.join(base, f))
                datasets_.append(name)
                classes.append(cls.lower())
                collected += 1
                if collected >= max_per_dataset:
                    break
            if collected >= max_per_dataset:
                break
        print(f"  {name}: {collected} images")
    return paths, datasets_, classes


def spectral_feature(path, grid=32):
    """Downsampled flattened log-magnitude spectrum as a per-image feature."""
    gray = preprocess_grayscale(np.array(Image.open(path).convert("L")))
    spec = log_magnitude_spectrum(gray)
    # Average-pool the spectrum to a small grid for a compact descriptor.
    h = spec.shape[0] // grid
    pooled = spec[: h * grid, : h * grid].reshape(grid, h, grid, h).mean(axis=(1, 3))
    return pooled.flatten()


def scatter_by_group(coords, groups, title, out_path):
    plt.figure(figsize=(7, 6))
    for g in sorted(set(groups)):
        m = np.array(groups) == g
        plt.scatter(coords[m, 0], coords[m, 1], s=8, alpha=0.6, label=g)
    plt.title(title)
    plt.xlabel("dim 1"); plt.ylabel("dim 2")
    plt.legend(markerscale=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")


def pairplot_top_components(features, classes, out_path, n_components=4):
    comps = PCA(n_components=n_components).fit_transform(features)
    cols = [f"comp{i+1}" for i in range(n_components)]
    try:
        import pandas as pd
        import seaborn as sns
        df = pd.DataFrame(comps, columns=cols)
        df["class"] = classes
        sns.pairplot(df, hue="class", corner=True, plot_kws={"s": 12, "alpha": 0.6})
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved {out_path} (seaborn)")
    except Exception as exc:  # matplotlib fallback
        print(f"seaborn/pandas unavailable ({exc}); using matplotlib scatter-matrix.")
        uniq = sorted(set(classes))
        cmap = {c: plt.cm.tab10(i) for i, c in enumerate(uniq)}
        colors = [cmap[c] for c in classes]
        fig, axes = plt.subplots(n_components, n_components, figsize=(10, 10))
        for i in range(n_components):
            for j in range(n_components):
                ax = axes[i, j]
                if i == j:
                    ax.hist(comps[:, i], bins=30)
                else:
                    ax.scatter(comps[:, j], comps[:, i], s=6, alpha=0.5, c=colors)
                if i == n_components - 1:
                    ax.set_xlabel(cols[j], fontsize=8)
                if j == 0:
                    ax.set_ylabel(cols[i], fontsize=8)
        fig.suptitle("Top-4 spectral components by class")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved {out_path} (matplotlib)")


def parse_args():
    p = argparse.ArgumentParser(description="MBCE frequency-feature visualization")
    p.add_argument("--data_dirs", type=str, nargs="+", required=True,
                   help="dataset folders (each may contain class sub-folders)")
    p.add_argument("--out_dir", type=str, default="visualizations")
    p.add_argument("--max_per_dataset", type=int, default=300)
    p.add_argument("--grid", type=int, default=32,
                   help="spectrum pooling grid size for the feature descriptor")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("Gathering samples...")
    paths, datasets_, classes = gather_samples(args.data_dirs, args.max_per_dataset)
    if not paths:
        print("No images found. Check --data_dirs.")
        return

    print(f"Computing spectral features for {len(paths)} images...")
    features = np.stack([spectral_feature(p, args.grid) for p in paths])
    features = (features - features.mean(0)) / (features.std(0) + 1e-8)

    # (a) UMAP (or PCA fallback) colored by dataset.
    try:
        import umap
        coords = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(features)
        title = "UMAP of spectral features (by dataset)"
    except Exception as exc:
        print(f"umap-learn unavailable ({exc}); falling back to 2-D PCA.")
        coords = PCA(n_components=2).fit_transform(features)
        title = "PCA of spectral features (by dataset)"
    scatter_by_group(coords, datasets_, title,
                     os.path.join(args.out_dir, "spectral_umap_by_dataset.png"))

    # (b) Pair plot of the top-4 spectral components colored by class.
    pairplot_top_components(features, classes,
                            os.path.join(args.out_dir, "spectral_pairplot_by_class.png"))

    print("Done.")


if __name__ == "__main__":
    main()
