from pathlib import Path
"""ViT-B/16 MBCE self-supervised training."""

import os
import json
import random
import time
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader


import sys
REPO_PATH = "/content/Multi-Band-Contrastive-Encoder"
if REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

from mbce.data.vit_dataset import ViTLEPsetDataset
from mbce.data.vit_validation import ViTValidationDataset
from mbce.models.vit_mbce import ViTMBCE
from mbce.losses.contrastive import MBCELoss


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_optimizer(model, config):
    encoder_params = [
        p for name, p in model.named_parameters()
        if p.requires_grad and name.startswith("encoder.")
    ]
    head_params = [
        p for name, p in model.named_parameters()
        if p.requires_grad and not name.startswith("encoder.")
    ]
    return torch.optim.Adam([
        {"params": encoder_params,
         "lr": config["encoder_learning_rate"]},
        {"params": head_params,
         "lr": config["mbce_learning_rate"]}
    ])


def make_dataloaders(task3_path, batch_size=2):
    metadata = pd.read_csv(
        os.path.join(task3_path, "conservative_unlabeled.csv")
    )

    image_ids = sorted({
        os.path.splitext(os.path.basename(path))[0]
        for path in metadata["original_path"]
    })

    train_dataset = ViTLEPsetDataset(
        os.path.join(task3_path, "processed", "unlabeled"),
        image_ids
    )

    splits = pd.read_csv(
        os.path.join(task3_path, "patient_split_assignments.csv")
    )

    validation_files = []

    for _, row in splits[splits["Split"] == "Validation"].iterrows():
        folder = os.path.join(
            task3_path, "processed", "labeled",
            row["Class"], str(row["Patient"])
        )

        for filename in sorted(os.listdir(folder)):
            if filename.endswith(".npy"):
                validation_files.append(
                    os.path.join(folder, filename)
                )

    val_dataset = ViTValidationDataset(
        validation_files, seed=42
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        drop_last=False
    )

    return train_loader, val_loader


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train(train)
    criterion.train(train)

    total_loss = 0.0
    total_spectral = 0.0
    total_infonce = 0.0
    batch_count = 0

    for views in loader:
        views = [view.to(device) for view in views]

        with torch.set_grad_enabled(train):
            outputs = model(*views)
            loss, parts = criterion(outputs)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite contrastive loss detected")

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )
                optimizer.step()

        total_loss += loss.item()
        total_spectral += parts["spectral"].item()
        total_infonce += parts["infonce"].item()
        batch_count += 1

    return {
        "total": total_loss / max(batch_count, 1),
        "spectral": total_spectral / max(batch_count, 1),
        "infonce": total_infonce / max(batch_count, 1)
    }


def save_checkpoint(
    path, model, optimizer, epoch, best_val_loss, history
):
    """Save everything needed to resume training."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "history": history,
    }

    # Save to a temporary file first to avoid corrupting
    # an existing checkpoint if writing fails.
    temporary_path = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def load_checkpoint(path, model, optimizer, device):
    """Restore model and optimizer to resume training."""
    checkpoint = torch.load(
        path, map_location=device, weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return (
        checkpoint["epoch"],
        checkpoint["best_val_loss"],
        checkpoint["history"],
    )


def main():
    base = Path("/content/drive/MyDrive/ViT_Task4_Carla")
    task3_path = "/content/drive/MyDrive/LEPset_Task3-Carla"

    with open(base / "training_config.json") as f:
        config = json.load(f)

    set_seed(config["seed"])

    # Prevent accidentally running full training on CPU
    if not torch.cuda.is_available():
        print("GPU unavailable. Training has NOT started.")
        return

    device = torch.device("cuda")
    checkpoint_dir = base / "checkpoints"
    result_dir = base / "results"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = make_dataloaders(
        task3_path, config["batch_size"]
    )

    model = ViTMBCE(pretrained=True).to(device)
    criterion = MBCELoss(
        lambda_weight=config["lambda_weight"],
        temperature=config["temperature"]
    ).to(device)

    optimizer = make_optimizer(model, config)

    history = []
    best_val_loss = float("inf")
    start_epoch = 1

    resume_path = checkpoint_dir / "vit_mbce_resume.pth"

    if resume_path.exists():
        last_epoch, best_val_loss, history = load_checkpoint(
            resume_path, model, optimizer, device
        )
        start_epoch = last_epoch + 1
        print("Resuming from epoch:", start_epoch)

    for epoch in range(start_epoch, config["epochs"] + 1):
        start_time = time.time()

        train_metrics = run_epoch(
            model, train_loader, criterion,
            optimizer, device, train=True
        )

        val_metrics = run_epoch(
            model, val_loader, criterion,
            optimizer, device, train=False
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["total"],
            "val_loss": val_metrics["total"],
            "train_spectral": train_metrics["spectral"],
            "val_spectral": val_metrics["spectral"],
            "train_infonce": train_metrics["infonce"],
            "val_infonce": val_metrics["infonce"],
            "seconds": time.time() - start_time
        })

        if val_metrics["total"] < best_val_loss:
            best_val_loss = val_metrics["total"]
            save_checkpoint(
                checkpoint_dir / "vit_mbce_best.pth",
                model, optimizer, epoch, best_val_loss, history
            )

        save_checkpoint(
            resume_path, model, optimizer,
            epoch, best_val_loss, history
        )

        pd.DataFrame(history).to_csv(
            result_dir / "training_history.csv", index=False
        )

        print(
            f"Epoch {epoch}/{config['epochs']} | "
            f"Train: {train_metrics['total']:.4f} | "
            f"Val: {val_metrics['total']:.4f} | "
            f"Time: {history[-1]['seconds']:.1f}s"
        )


if __name__ == "__main__":
    main()
