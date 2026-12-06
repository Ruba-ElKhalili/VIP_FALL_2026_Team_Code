"""Grad-CAM visualization for the MBCE encoder (Figure 3).

Produces class-activation heatmaps over the last convolutional stage
(``layer4``) of the shared ResNet-50 encoder.

Example
-------
    python scripts/gradcam.py --checkpoint checkpoints/mbce_finetuned.pth \
        --image path/to/ultrasound.png --output gradcam_out.png
"""

import argparse
import os

import _bootstrap  # noqa: F401  (adds repo root to sys.path)
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from mbce.data.datasets import PreprocessTransform
from mbce.models.mbce import MBCE


class GradCAM:
    """Grad-CAM on a chosen convolutional target layer."""

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, x, class_idx=None):
        self.model.zero_grad()
        features = self.model.encoder(x)
        logits = self.model.classifier(features)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        logits[:, class_idx].sum().backward()

        # Weight each activation channel by its mean gradient (importance).
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx


def overlay(image_gray, cam, alpha=0.5):
    heat = cm.jet(cam)[..., :3]
    base = np.stack([image_gray] * 3, axis=-1)
    return np.clip((1 - alpha) * base + alpha * heat, 0, 1)


def build_classifier(feature_dim, num_classes):
    return torch.nn.Sequential(
        torch.nn.Linear(feature_dim, 512),
        torch.nn.ReLU(inplace=True),
        torch.nn.Linear(512, num_classes),
    )


def parse_args():
    p = argparse.ArgumentParser(description="MBCE Grad-CAM visualization")
    p.add_argument("--checkpoint", type=str, default="checkpoints/mbce_finetuned.pth")
    p.add_argument("--image", type=str, required=True)
    p.add_argument("--num_classes", type=int, default=3)
    p.add_argument("--class_idx", type=int, default=None,
                   help="target class (defaults to the predicted class)")
    p.add_argument("--output", type=str, default="gradcam_out.png")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MBCE(pretrained=False).to(device)
    num_classes = args.num_classes
    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        num_classes = ckpt.get("num_classes", num_classes)
        model.classifier = build_classifier(model.feature_dim, num_classes).to(device)
        model.load_state_dict(ckpt["model_state"])
    else:
        print(f"WARNING: checkpoint {args.checkpoint} not found; using untrained head.")
        model.classifier = build_classifier(model.feature_dim, num_classes).to(device)
    model.eval()

    transform = PreprocessTransform()
    pil = Image.open(args.image).convert("L")
    x = transform(pil).unsqueeze(0).to(device)
    gray = np.array(pil.resize((x.shape[-1], x.shape[-2]))) / 255.0

    cam_engine = GradCAM(model, model.encoder.layer4)
    cam, class_idx = cam_engine(x, args.class_idx)
    result = overlay(gray, cam)

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(gray, cmap="gray"); axes[0].set_title("Input"); axes[0].axis("off")
    axes[1].imshow(cam, cmap="jet"); axes[1].set_title("Grad-CAM"); axes[1].axis("off")
    axes[2].imshow(result); axes[2].set_title(f"Overlay (class {class_idx})"); axes[2].axis("off")
    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved Grad-CAM visualization to {args.output} (predicted class {class_idx})")


if __name__ == "__main__":
    main()
