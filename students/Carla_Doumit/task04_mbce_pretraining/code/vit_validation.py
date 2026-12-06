import numpy as np
import torch
from mbce.data.vit_dataset import ViTLEPsetDataset
from mbce.data.spectral import decompose_bands


class ViTValidationDataset(ViTLEPsetDataset):
    def __init__(self, validation_files, seed=42):
        super().__init__(
            processed_dir="",
            image_ids=list(range(len(validation_files)))
        )
        self.validation_files = list(validation_files)
        self.seed = seed

    def __getitem__(self, idx):
        spatial = np.load(self.validation_files[idx])
        spatial_tensor = self.resize(spatial)

        # Reproducible, independent augmentations per image.
        # Isolate RNG changes from the training pipeline.
        views = []
        for view_number in range(2):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed + idx * 2 + view_number)
                views.append(self.augment(spatial_tensor.clone()))

        bands = decompose_bands(spatial)

        frequency_views = [
            self.normalize(self.resize(bands[name]))
            for name in ["low", "mid", "high"]
        ]

        return views[0], views[1], *frequency_views
