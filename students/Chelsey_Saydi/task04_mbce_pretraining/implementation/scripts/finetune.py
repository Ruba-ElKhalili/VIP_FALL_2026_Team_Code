"""Downstream classification with a frozen MBCE encoder (Section III-C).

Loads the self-supervised MBCE checkpoint, freezes the shared ResNet-50
encoder, and trains a lightweight linear classifier for image-level lesion
classification. Metrics are accuracy, precision, recall and F1.

Example
-------
    python scripts/finetune.py --data_dir dataset/labeled/train \
        --pretrained checkpoints/mbce_best.pth --num_classes 3 --epochs 30
"""

import argparse
import os

import _bootstrap  # noqa: F401  (adds repo root to sys.path)
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm

from mbce.data.datasets import get_supervised_dataloader
from mbce.models.mbce import MBCE


def parse_args():
    p = argparse.ArgumentParser(description="MBCE downstream fine-tuning")
    p.add_argument("--data_dir", type=str, default="dataset/labeled/train")
    p.add_argument("--pretrained", type=str, default="checkpoints/mbce_best.pth")
    p.add_argument("--num_classes", type=int, default=3)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--ckpt_dir", type=str, default="checkpoints")
    return p.parse_args()


def build_classifier(feature_dim, num_classes):
    return nn.Sequential(
        nn.Linear(feature_dim, 512),
        nn.ReLU(inplace=True),
        nn.Linear(512, num_classes),
    )


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    os.makedirs(args.ckpt_dir, exist_ok=True)

    train_loader, dataset = get_supervised_dataloader(
        args.data_dir, batch_size=args.batch_size, num_workers=args.num_workers
    )
    print(f"Loaded {len(dataset)} images ({len(dataset.classes)} classes) from {args.data_dir}")

    model = MBCE(pretrained=True).to(device)
    if os.path.exists(args.pretrained):
        state = torch.load(args.pretrained, map_location=device)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Loaded SSL weights from {args.pretrained} "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")
    else:
        print(f"WARNING: pretrained checkpoint {args.pretrained} not found; "
              f"training from ImageNet init only.")

    # Freeze the shared encoder; train only the linear classifier.
    for param in model.encoder.parameters():
        param.requires_grad = False
    model.classifier = build_classifier(model.feature_dim, args.num_classes).to(device)

    labels = np.array(dataset.targets)
    class_weights = compute_class_weight("balanced", classes=np.unique(labels), y=labels)
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.classifier.parameters(), lr=args.lr)

    best_acc = 0.0
    print("Starting downstream fine-tuning...")
    for epoch in range(1, args.epochs + 1):
        model.encoder.eval()      # keep frozen batchnorm stats fixed
        model.classifier.train()
        total_loss = 0.0
        all_preds, all_labels = [], []

        bar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for images, targets in bar:
            images, targets = images.to(device), targets.to(device)

            with torch.no_grad():
                features = model.encoder(images)
            logits = model.classifier(features)
            loss = criterion(logits, targets)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.classifier.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(targets.cpu().numpy())
            bar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg = "binary" if args.num_classes == 2 else "macro"
        acc = accuracy_score(all_labels, all_preds)
        prec = precision_score(all_labels, all_preds, average=avg, zero_division=0)
        rec = recall_score(all_labels, all_preds, average=avg, zero_division=0)
        f1 = f1_score(all_labels, all_preds, average=avg, zero_division=0)
        print(f"Epoch [{epoch}/{args.epochs}] loss={total_loss/len(train_loader):.4f} "
              f"acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(
                {"model_state": model.state_dict(),
                 "classes": dataset.classes,
                 "num_classes": args.num_classes},
                os.path.join(args.ckpt_dir, "mbce_finetuned.pth"),
            )
            print("  *saved best fine-tuned model*")

    print(f"Fine-tuning complete. Best accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
