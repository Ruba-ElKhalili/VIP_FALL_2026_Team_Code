"""Self-supervised adaptation of MBCE (Section III-B).

Adapts a pretrained ResNet-50 encoder with the combined MBCE objective
(SBCL + InfoNCE). No supervised labels are used during this stage.

Example
-------
    python scripts/pretrain.py --data_dir dataset/unlabeled --epochs 300 \
        --batch_size 64 --lr 3e-4 --temperature 0.07 --lambda_weight 0.5
"""

import argparse
import os
import random
import time

import _bootstrap  # noqa: F401  (adds repo root to sys.path)
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from mbce.data.datasets import get_ssl_dataloader
from mbce.losses.contrastive import MBCELoss
from mbce.models.mbce import MBCE


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser(description="MBCE self-supervised adaptation")
    p.add_argument("--data_dir", type=str, default="dataset/unlabeled",
                   help="folder of unlabeled ultrasound images (searched recursively)")
    p.add_argument("--val_dir", type=str, default=None,
                   help="optional validation folder for early stopping")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--lambda_weight", type=float, default=0.5,
                   help="weight on SBCL in the combined objective")
    p.add_argument("--spectral_loss", type=str, default="sbcl",
                   choices=["sbcl", "rcl", "infonce"],
                   help="spectral objective ('rcl'/'infonce' reproduce Tables 3-5)")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=20,
                   help="early-stopping patience (epochs without improvement)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ckpt_dir", type=str, default="checkpoints")
    return p.parse_args()


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train(train)
    total, n_batches = 0.0, 0
    desc = "train" if train else "val"
    bar = tqdm(loader, desc=desc, leave=False)

    for view1, view2, band_low, band_mid, band_high in bar:
        view1, view2 = view1.to(device), view2.to(device)
        band_low = band_low.to(device)
        band_mid = band_mid.to(device)
        band_high = band_high.to(device)

        with torch.set_grad_enabled(train):
            outputs = model(view1, view2, band_low, band_mid, band_high)
            loss, parts = criterion(outputs)

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        total += loss.item()
        n_batches += 1
        bar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "sbcl": f"{parts['spectral'].item():.3f}",
            "nce": f"{parts['infonce'].item():.3f}",
        })

    return total / max(n_batches, 1)


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    os.makedirs(args.ckpt_dir, exist_ok=True)

    print("Loading data...")
    train_loader = get_ssl_dataloader(
        args.data_dir, batch_size=args.batch_size, num_workers=args.num_workers
    )
    val_loader = None
    if args.val_dir and os.path.isdir(args.val_dir):
        val_loader = get_ssl_dataloader(
            args.val_dir, batch_size=args.batch_size, num_workers=args.num_workers
        )
    print(f"Training batches: {len(train_loader)}")

    model = MBCE(pretrained=True).to(device)
    criterion = MBCELoss(
        lambda_weight=args.lambda_weight,
        temperature=args.temperature,
        spectral_loss=args.spectral_loss,
    ).to(device)
    optimizer = optim.Adam(
        list(model.parameters()) + list(criterion.parameters()), lr=args.lr
    )

    history = {"train": [], "val": []}
    best_loss = float("inf")
    epochs_no_improve = 0

    print("Starting self-supervised adaptation...\n")
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        history["train"].append(train_loss)

        if val_loader is not None:
            val_loss = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        else:
            val_loss = train_loss
        history["val"].append(val_loss)

        torch.save(model.state_dict(), os.path.join(args.ckpt_dir, f"mbce_epoch_{epoch}.pth"))

        improved = val_loss < best_loss
        if improved:
            best_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(args.ckpt_dir, "mbce_best.pth"))
        else:
            epochs_no_improve += 1

        print(
            f"Epoch [{epoch}/{args.epochs}] "
            f"train={train_loss:.4f} val={val_loss:.4f} "
            f"best={best_loss:.4f} time={time.time() - start:.1f}s"
            + ("  *saved*" if improved else "")
        )

        if epochs_no_improve >= args.patience:
            print(f"Early stopping: no improvement for {args.patience} epochs.")
            break

    plt.figure(figsize=(10, 6))
    plt.plot(history["train"], label="train")
    if val_loader is not None:
        plt.plot(history["val"], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Contrastive loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(args.ckpt_dir, "loss_curve.png"))
    plt.close()

    print("Self-supervised adaptation complete!")


if __name__ == "__main__":
    main()
