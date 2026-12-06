"""Datasets and dataloaders for MBCE.

Two data regimes are provided:

* ``SSLUltrasoundDataset`` -- used for self-supervised adaptation. For every
  image it returns two augmented spatial views (used by the spatial InfoNCE
  term) together with the low/mid/high spectral sub-band views (used by SBCL).
  All spectral views are derived from the same preprocessed grayscale image.

* ``PreprocessTransform`` / ``get_supervised_dataloader`` -- used for the
  downstream classification (fine-tuning and evaluation). Images are run
  through the same spatial preprocessing pipeline for a fair comparison.
"""

import os

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
import torchvision.transforms as T

from mbce.data.spectral import (
    IMAGE_SIZE,
    decompose_bands,
    preprocess_grayscale,
    to_3ch_tensor,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _collect_images(root_dir):
    paths = []
    for base, _dirs, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(IMAGE_EXTENSIONS):
                paths.append(os.path.join(base, f))
    return sorted(paths)


def spatial_augment(size=IMAGE_SIZE):
    """Standard SSL augmentations (random crop, color jitter, blur, flip)."""
    return T.Compose([
        T.RandomResizedCrop(
            size, scale=(0.6, 1.0),
            interpolation=T.InterpolationMode.BICUBIC, antialias=True,
        ),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class SSLUltrasoundDataset(Dataset):
    """Returns (spatial_view_1, spatial_view_2, band_low, band_mid, band_high)."""

    def __init__(self, root_dir, size=IMAGE_SIZE):
        self.root_dir = root_dir
        self.size = size
        self.image_paths = _collect_images(root_dir)
        if len(self.image_paths) == 0:
            raise RuntimeError(f"No images found in {root_dir}")
        self.augment = spatial_augment(size)
        self.normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("L")
        gray = preprocess_grayscale(np.array(image), self.size)   # (H, W) in [0, 1]

        # Two augmented spatial views for the spatial InfoNCE objective.
        spatial = to_3ch_tensor(gray)                             # (3, H, W)
        view1 = self.augment(spatial.clone())
        view2 = self.augment(spatial.clone())

        # Three spectral sub-band views for SBCL (no spatial augmentation:
        # they must remain faithful frequency decompositions of the image).
        bands = decompose_bands(gray)
        band_low = self.normalize(to_3ch_tensor(bands["low"]))
        band_mid = self.normalize(to_3ch_tensor(bands["mid"]))
        band_high = self.normalize(to_3ch_tensor(bands["high"]))

        return view1, view2, band_low, band_mid, band_high


def get_ssl_dataloader(root_dir, batch_size=64, num_workers=4, size=IMAGE_SIZE):
    dataset = SSLUltrasoundDataset(root_dir, size=size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=True,
    )


class PreprocessTransform:
    """Transform that applies MBCE spatial preprocessing to a PIL image."""

    def __init__(self, size=IMAGE_SIZE):
        self.size = size
        self.normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __call__(self, pil_image):
        gray = preprocess_grayscale(np.array(pil_image.convert("L")), self.size)
        return self.normalize(to_3ch_tensor(gray))


def get_supervised_dataloader(data_dir, batch_size=64, num_workers=4,
                              shuffle=True, size=IMAGE_SIZE):
    """ImageFolder dataloader for fine-tuning / evaluation.

    Expects ``data_dir`` to contain one sub-folder per class.
    """
    dataset = datasets.ImageFolder(root=data_dir, transform=PreprocessTransform(size))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
    return loader, dataset


# ---------------------------------------------------------------------------
# Task 4: five-view loader for the outputs saved in Task 3
# ---------------------------------------------------------------------------
#
# Task 3 already did histogram equalization, Gaussian filtering, resizing to
# 256x256 and the FFT band decomposition, and saved everything as 8-bit PNGs.
# This loader therefore does NOT repeat any of that preprocessing. It only:
#
#   1. reads the saved PNGs (spatial image + low/mid/high views) of one image,
#      matched through the Task 3 manifests,
#   2. converts 8-bit values to float in [0, 1] (single division by 255),
#   3. repeats the grayscale channel three times,
#   4. makes two independent random spatial augmentations with the
#      repository's augmentation settings (frequency views are never
#      augmented; they are only resized to the model input size),
#   5. applies the normalization of the selected pretrained weights.

import torch
import pandas as pd
from pathlib import Path

TASK3_DIRNAME = "LEPset_Task3_outputs"
BAND_NAMES = ("low", "mid", "high")


def resolve_task3_path(path, task3_dir):
    """Map a path stored in a Task 3 manifest onto ``task3_dir``.

    The manifests store absolute paths from the machine that ran Task 3
    (e.g. a laptop); on Colab the same files live under Drive.
    """
    p = Path(path)
    if p.exists():
        return str(p)
    parts = p.parts
    if TASK3_DIRNAME in parts:
        rel = Path(*parts[parts.index(TASK3_DIRNAME) + 1:])
        return str(Path(task3_dir) / rel)
    return str(Path(task3_dir) / p)


def load_task3_records(task3_dir, subset="unlabeled"):
    """Return a list of dicts with the four saved PNG paths of each image.

    subset="unlabeled": eligible unlabeled images (pretraining set).
    subset="validation": labeled validation-patient images (labels unused),
    whose frequency views are made by scripts/task4_make_validation_views.py.
    """
    task3_dir = Path(task3_dir)
    images = pd.read_csv(task3_dir / "image_manifest.csv")
    if subset == "unlabeled":
        freq = pd.read_csv(task3_dir / "frequency_view_manifest.csv")
        keep = images[(~images.is_labeled.astype(bool))
                      & (images.eligible_for_pretraining.astype(str) == "True")]
    elif subset == "validation":
        freq = pd.read_csv(task3_dir / "frequency_view_manifest_validation.csv")
        keep = images[images.split == "validation"]
    else:
        raise ValueError(subset)

    wide = freq.pivot(index="original_path", columns="band",
                      values="frequency_view_png_path")
    missing = set(keep.original_path) - set(wide.index)
    if missing:
        raise RuntimeError(f"{len(missing)} {subset} images have no frequency views, "
                           f"e.g. {sorted(missing)[:3]}")
    extra = set(wide.index) - set(keep.original_path)
    if extra:
        raise RuntimeError(f"{len(extra)} frequency views belong to images outside "
                           f"the {subset} set (possible overlap), e.g. {sorted(extra)[:3]}")

    records = []
    for row in keep.sort_values("original_path").itertuples(index=False):
        rec = {"original_path": row.original_path,
               "patient_key": getattr(row, "patient_key", None),
               "spatial": resolve_task3_path(row.processed_png_path, task3_dir)}
        for band in BAND_NAMES:
            rec[band] = resolve_task3_path(wide.loc[row.original_path, band], task3_dir)
        records.append(rec)
    return records


def spatial_augment_unnormalized(size):
    """Repository SSL augmentations (see ``spatial_augment``) without Normalize.

    RandomResizedCrop also resizes the 256x256 saved image to ``size``.
    The GaussianBlur here is a random *augmentation* from the repository, not
    a repeat of Task 3's fixed sigma=0.5 speckle filter.
    """
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.6, 1.0),
                            interpolation=T.InterpolationMode.BICUBIC, antialias=True),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
    ])


def read_png_01(path):
    """8-bit PNG -> float tensor (3, H, W) in [0, 1]. Divides by 255 once."""
    arr = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    t = torch.from_numpy(arr).float().div_(255.0).unsqueeze(0)
    return t.repeat(3, 1, 1)


class Task3FiveViewDataset(Dataset):
    """Returns (spatial_view_1, spatial_view_2, band_low, band_mid, band_high).

    All five tensors come from the same original image and have shape
    (3, size, size), normalized with ``mean``/``std``.

    fixed_seed: if given, the random spatial augmentations of item ``i`` are
    drawn from seed ``fixed_seed + i``, so every epoch and every experiment
    sees exactly the same validation views.
    """

    def __init__(self, records, size, mean, std, fixed_seed=None):
        self.records = records
        self.size = size
        self.augment = spatial_augment_unnormalized(size)
        self.normalize = T.Normalize(list(mean), list(std))
        self.fixed_seed = fixed_seed

    def __len__(self):
        return len(self.records)

    def _resize(self, t):
        if t.shape[-1] == self.size:
            return t
        t = T.functional.resize(t, [self.size, self.size],
                                interpolation=T.InterpolationMode.BICUBIC, antialias=True)
        return t.clamp_(0.0, 1.0)

    def raw_views(self, idx):
        """The five views in [0, 1] before model normalization."""
        rec = self.records[idx]
        spatial = read_png_01(rec["spatial"])
        if self.fixed_seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.fixed_seed + idx)
                v1, v2 = self.augment(spatial), self.augment(spatial)
        else:
            v1, v2 = self.augment(spatial), self.augment(spatial)
        bands = [self._resize(read_png_01(rec[b])) for b in BAND_NAMES]
        return [v1.clamp(0, 1), v2.clamp(0, 1)] + bands

    def __getitem__(self, idx):
        return tuple(self.normalize(v) for v in self.raw_views(idx))


def get_task3_dataloader(task3_dir, subset, size, mean, std, batch_size=64,
                         num_workers=2, seed=42, train=True):
    records = load_task3_records(task3_dir, subset)
    dataset = Task3FiveViewDataset(records, size, mean, std,
                                   fixed_seed=None if train else seed)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,              # validation order is fixed
        drop_last=train,            # as in the original SSL loader
        num_workers=num_workers,
        generator=g,
        persistent_workers=num_workers > 0,
        pin_memory=torch.cuda.is_available(),
    )
