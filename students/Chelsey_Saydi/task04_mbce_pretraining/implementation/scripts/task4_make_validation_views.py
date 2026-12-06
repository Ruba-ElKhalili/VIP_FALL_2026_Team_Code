"""Task 4, section 8: frequency views for the labeled VALIDATION patients.

Uses the exact Task 3 decomposition (Hann window -> centered FFT -> radial
masks at 0.25 / 0.65 of the maximum radius -> inverse FFT -> min-max to
[0, 1]) on the 256x256 arrays Task 3 already saved, so nothing is
re-preprocessed. Only validation patients are processed: test patients stay
untouched. PC/NPC labels are not used anywhere in pretraining.

    python scripts/task4_make_validation_views.py --task3_dir /path/to/LEPset_Task3_outputs
"""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import pandas as pd

from mbce.data.datasets import resolve_task3_path


# ---- copied verbatim from the Task 3 notebook --------------------------------
def minmax01(a):
    a = np.asarray(a, dtype=np.float32); lo, hi = float(a.min()), float(a.max())
    return np.zeros_like(a) if hi == lo else (a-lo)/(hi-lo)

def make_masks(shape=(256,256)):
    h, w = shape; y, x = np.ogrid[:h,:w]
    radius = np.sqrt((y-h//2)**2 + (x-w//2)**2); maximum = radius.max()
    masks = {'low': radius <= .25*maximum,
             'mid': (radius > .25*maximum) & (radius <= .65*maximum),
             'high': radius > .65*maximum}
    assert np.all(np.stack(list(masks.values())).sum(axis=0) == 1)
    return masks
MASKS = make_masks()

def decompose_bands(image):
    window = np.outer(np.hanning(image.shape[0]), np.hanning(image.shape[1]))
    spectrum = np.fft.fftshift(np.fft.fft2(image*window))
    views = {name: minmax01(np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum*mask)))) for name, mask in MASKS.items()}
    return spectrum, views
# -----------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task3_dir", required=True)
    args = ap.parse_args()
    root = Path(args.task3_dir)
    out_root = root / "frequency_views_validation"

    manifest = pd.read_csv(root / "image_manifest.csv")
    val = manifest[manifest.split == "validation"]
    assert val.patient_key.notna().all()
    rows = []
    for r in val.to_dict("records"):
        image = np.load(resolve_task3_path(r["processed_path"], root))
        assert image.shape == (256, 256)
        _, views = decompose_bands(image)
        stem = Path(r["processed_path"]).stem          # e.g. 0_jpg
        for band, img in views.items():
            base = out_root / band / r["patient_key"] / stem   # e.g. low/PC/1/0_jpg
            base.parent.mkdir(parents=True, exist_ok=True)
            npy, png = base.with_suffix(".npy"), base.with_suffix(".png")
            np.save(npy, img.astype(np.float32))
            cv2.imwrite(str(png), np.rint(img * 255).astype(np.uint8))
            rows.append({"original_path": r["original_path"], "processed_path": r["processed_path"],
                         "patient_key": r["patient_key"], "band": band,
                         "frequency_view_path": str(npy), "frequency_view_png_path": str(png)})
    fm = pd.DataFrame(rows)
    assert fm.groupby("original_path").band.nunique().eq(3).all()
    fm.to_csv(root / "frequency_view_manifest_validation.csv", index=False)
    print(f"Validation patients: {val.patient_key.nunique()}  images: {len(val)}  "
          f"frequency views saved: {len(fm)}")


if __name__ == "__main__":
    main()
