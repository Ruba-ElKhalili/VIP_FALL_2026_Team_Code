import os
import numpy as np
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms as T

from mbce.data.datasets import spatial_augment, IMAGENET_MEAN, IMAGENET_STD
from mbce.data.spectral import decompose_bands, to_3ch_tensor


class ViTLEPsetDataset(Dataset):
    def __init__(self, processed_dir, image_ids):
        self.processed_dir = processed_dir
        self.image_ids = list(image_ids)
        self.augment = spatial_augment(size=224)
        self.normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __len__(self):
        return len(self.image_ids)

    def resize(self, image):
        tensor = to_3ch_tensor(image)
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(224, 224),
            mode="bicubic",
            align_corners=False
        ).squeeze(0)
        return tensor.clamp(0, 1)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]

        spatial = np.load(
            os.path.join(self.processed_dir, f"{image_id}.npy")
        )

        # Use existing Task 3 preprocessing
        spatial_tensor = self.resize(spatial)

        # Two independent spatial augmentations
        view1 = self.augment(spatial_tensor.clone())
        view2 = self.augment(spatial_tensor.clone())

        # Original MBCE frequency decomposition
        bands = decompose_bands(spatial)

        frequency_views = []
        for band in ["low", "mid", "high"]:
            tensor = self.resize(bands[band])
            frequency_views.append(self.normalize(tensor))

        return view1, view2, *frequency_views
