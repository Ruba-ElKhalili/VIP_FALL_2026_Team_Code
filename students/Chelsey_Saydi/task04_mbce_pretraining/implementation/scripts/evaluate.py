"""Evaluate a fine-tuned MBCE model on held-out ultrasound test sets.

Computes accuracy, precision, recall and F1-score (image level) for each
provided test folder, including the cross-organ Liver-USG setting (Section
III-D, Tables 1-2).

Example
-------
    python scripts/evaluate.py --checkpoint checkpoints/mbce_finetuned.pth \
        --test_dirs dataset/labeled/test/BUSBRA dataset/labeled/test/BUSI
"""

import argparse
import os

import _bootstrap  # noqa: F401  (adds repo root to sys.path)
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from mbce.data.datasets import get_supervised_dataloader
from mbce.models.mbce import MBCE


def parse_args():
    p = argparse.ArgumentParser(description="MBCE downstream evaluation")
    p.add_argument("--checkpoint", type=str, default="checkpoints/mbce_finetuned.pth")
    p.add_argument("--test_dirs", type=str, nargs="+",
                   default=["dataset/labeled/test/BUSBRA",
                            "dataset/labeled/test/BUSI",
                            "dataset/labeled/test/LEPset",
                            "dataset/labeled/test/LIVERUSG"])
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, labels = [], []
    for images, targets in loader:
        images = images.to(device)
        features = model.encoder(images)
        logits = model.classifier(features)
        preds.extend(logits.argmax(1).cpu().numpy())
        labels.extend(targets.numpy())
    return preds, labels


def report(preds, labels, name):
    num_classes = len(set(labels))
    avg = "binary" if num_classes == 2 else "macro"
    print(f"\nResults for {name}:")
    print(f"  Accuracy : {accuracy_score(labels, preds):.4f}")
    print(f"  Precision: {precision_score(labels, preds, average=avg, zero_division=0):.4f}")
    print(f"  Recall   : {recall_score(labels, preds, average=avg, zero_division=0):.4f}")
    print(f"  F1-score : {f1_score(labels, preds, average=avg, zero_division=0):.4f}")
    print("=" * 40)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not os.path.exists(args.checkpoint):
        print(f"ERROR: checkpoint not found at {args.checkpoint}")
        return

    ckpt = torch.load(args.checkpoint, map_location=device)
    num_classes = ckpt.get("num_classes", 3)

    model = MBCE(pretrained=False).to(device)
    model.classifier = torch.nn.Sequential(
        torch.nn.Linear(model.feature_dim, 512),
        torch.nn.ReLU(inplace=True),
        torch.nn.Linear(512, num_classes),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    for test_dir in args.test_dirs:
        if not os.path.isdir(test_dir):
            print(f"Skipping missing test dir: {test_dir}")
            continue
        loader, _ = get_supervised_dataloader(
            test_dir, batch_size=args.batch_size,
            num_workers=args.num_workers, shuffle=False,
        )
        preds, labels = evaluate(model, loader, device)
        report(preds, labels, os.path.basename(test_dir.rstrip("/")))


if __name__ == "__main__":
    main()
