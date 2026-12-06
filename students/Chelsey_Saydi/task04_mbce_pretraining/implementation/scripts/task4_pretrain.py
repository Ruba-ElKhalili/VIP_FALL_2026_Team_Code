"""Task 4: MBCE self-supervised training with different image encoders.

Adapted from scripts/pretrain.py. Uses the Task 3 outputs (saved spatial
images, frequency views, patient splits), a selectable pretrained encoder,
partial or full encoder training, a real validation loss, and saves every
artifact listed in the Task 4 handout.

Examples
--------
    # partial training (default for the comparison)
    python scripts/task4_pretrain.py --encoder vit_b16 --task3_dir DRIVE/LEPset_Task3_outputs \
        --out_dir DRIVE/task4_runs --epochs 10

    # ResNet-50 full-encoder reference, original MBCE optimizer settings
    python scripts/task4_pretrain.py --encoder resnet50 --train_mode full --lr 3e-4 ...
"""

import argparse
import csv
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from mbce.data.datasets import get_task3_dataloader
from mbce.losses.contrastive import MBCELoss
from mbce.models.mbce import MBCE

REPO = Path(__file__).resolve().parents[1]
VIEW_NAMES = ["spatial view 1", "spatial view 2", "low band", "mid band", "high band"]


# ----------------------------------------------------------------------------- setup
def parse_args():
    p = argparse.ArgumentParser(description="Task 4 MBCE training")
    p.add_argument("--encoder", required=True,
                   choices=["resnet50", "vit_b16", "biomedclip", "medsiglip"])
    p.add_argument("--train_mode", default="partial", choices=["partial", "full"],
                   help="partial: final stage/2 blocks + final norm; full: whole encoder")
    p.add_argument("--task3_dir", required=True)
    p.add_argument("--out_dir", default="task4_runs")
    p.add_argument("--exp_name", default=None)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr_encoder", type=float, default=1e-5,
                   help="partial mode: LR for trainable pretrained encoder layers")
    p.add_argument("--lr_head", type=float, default=1e-4,
                   help="partial mode: LR for new MBCE layers")
    p.add_argument("--lr", type=float, default=3e-4,
                   help="full mode: single LR for everything (original MBCE)")
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--lambda_weight", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--amp", default="none", choices=["none", "bf16", "fp16"],
                   help="mixed precision on CUDA (bf16 recommended for MedSigLIP)")
    p.add_argument("--device", default="auto")
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--max_train_batches", type=int, default=None, help="smoke tests only")
    p.add_argument("--max_val_batches", type=int, default=None, help="smoke tests only")
    p.add_argument("--resume", default=None, help="path to a last.pt to continue from")
    p.add_argument("--check_only", action="store_true",
                   help="run the section 4/5/6/9 checks and stop before training")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return f"Apple {platform.machine()} GPU (MPS)"
    return f"CPU ({platform.processor() or platform.machine()})"


class PeakMemory:
    """Peak GPU memory in GiB. CUDA: allocator peak. MPS: max driver allocation seen."""

    def __init__(self, device):
        self.device, self.peak = device, 0.0

    def reset(self):
        self.peak = 0.0
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def sample(self):
        if self.device.type == "mps":
            self.peak = max(self.peak, torch.mps.driver_allocated_memory() / 2**30)

    def value(self):
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated(self.device) / 2**30
        return self.peak if self.device.type == "mps" else float("nan")


def git_info():
    def run(*cmd):
        try:
            return subprocess.check_output(cmd, cwd=REPO, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except Exception:  # noqa: BLE001
            return None
    return {"commit": run("git", "rev-parse", "HEAD"),
            "remote": run("git", "remote", "get-url", "origin"),
            "uncommitted_changes": bool(run("git", "status", "--porcelain"))}


def weights_revision(enc):
    rev = getattr(enc, "weights_revision", None)
    if rev or not enc.weights_id.startswith("hf-hub:"):
        return rev
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(enc.weights_id[len("hf-hub:"):]).sha
    except Exception:  # noqa: BLE001
        return None


# ----------------------------------------------------------------------------- model helpers
def count_params(module, trainable_only=False):
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


def trainable_module_report(model):
    """Exact names of modules that contain trainable parameters."""
    enc = model.encoder
    enc_names = [f"encoder.{n}" if n else "encoder (all layers)" for n in enc.trainable_module_names()]
    mbce_names = [n for n, m in model.named_children() if n != "encoder"
                  and any(p.requires_grad for p in m.parameters())]
    params = [n for n, p in model.named_parameters() if p.requires_grad]
    return enc_names, mbce_names, params


def frozen_batchnorms(model):
    return [(n, m) for n, m in model.encoder.named_modules()
            if isinstance(m, nn.modules.batchnorm._BatchNorm)
            and not any(p.requires_grad for p in m.parameters())]


def build_optimizer(model, criterion, args):
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    new_params = [p for n, p in model.named_parameters()
                  if p.requires_grad and not n.startswith("encoder.")]
    new_params += [p for p in criterion.parameters() if p.requires_grad]
    if args.train_mode == "full":
        groups = [{"params": enc_params + new_params, "lr": args.lr, "name": "all"}]
    else:
        groups = [{"params": enc_params, "lr": args.lr_encoder, "name": "encoder"},
                  {"params": new_params, "lr": args.lr_head, "name": "mbce_new_layers"}]
    return optim.Adam(groups)


def autocast_ctx(device, amp):
    if amp == "none" or device.type != "cuda":
        return torch.autocast(device_type="cpu", enabled=False)
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)


def forward_loss(model, criterion, batch, device, amp):
    batch = [x.to(device, non_blocking=True) for x in batch]
    with autocast_ctx(device, amp):
        out = model(*batch)
    out = {k: v.float() for k, v in out.items()}       # losses in float32
    loss, parts = criterion(out)
    return loss, parts["spectral"], parts["infonce"]


# ----------------------------------------------------------------------------- epochs
def run_epoch(model, loader, criterion, optimizer, scaler, device, args, mem, train):
    model.train(train)
    sums, n = np.zeros(3), 0
    limit = args.max_train_batches if train else args.max_val_batches
    bar = tqdm(loader, desc="train" if train else "val", leave=False, total=limit or len(loader))
    for i, batch in enumerate(bar):
        if limit is not None and i >= limit:
            break
        with torch.set_grad_enabled(train):
            loss, sbcl, nce = forward_loss(model, criterion, batch, device, args.amp)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for g in optimizer.param_groups for p in g["params"]], max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at batch {i}: {loss.item()}")
        sums += [loss.item(), sbcl.item(), nce.item()]
        n += 1
        mem.sample()
        bar.set_postfix(loss=f"{loss.item():.3f}", sbcl=f"{sbcl.item():.3f}", nce=f"{nce.item():.3f}")
    return dict(zip(["total", "sbcl", "infonce"], (sums / max(n, 1)).tolist()))


# ----------------------------------------------------------------------------- checks
def show_five_inputs(dataset, path, title):
    views = dataset.raw_views(0)
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))
    for ax, v, name in zip(axes, views, VIEW_NAMES):
        ax.imshow(v[0].numpy(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{name}\n{tuple(v.shape)}")
        ax.axis("off")
    fig.suptitle(title + "  (before model normalization)", fontsize=10, y=1.06)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def sanity_checks(model, criterion, args, loader, device, log):
    """Section 9 steps 1-3 plus the section 6 gradient/BatchNorm checks.

    The check update is undone afterwards, so training starts from the
    pretrained weights.
    """
    report = {}
    batch = next(iter(loader))
    report["batch_shapes"] = {n: list(x.shape) for n, x in zip(VIEW_NAMES, batch)}
    for n, x in zip(VIEW_NAMES, batch):
        log(f"  input batch {n:15s} shape {tuple(x.shape)}")
        assert x.dim() == 4 and x.shape[1] == 3 and x.shape[2] == x.shape[3] == model.encoder.input_size

    with torch.no_grad():
        model.eval()
        z = model.encoder(batch[0][:2].to(device))
    report["encoder_output_shape_for_2_images"] = list(z.shape)
    log(f"  encoder output for 2 images: {tuple(z.shape)}  (B, D) with D={model.encoder.feature_dim}")
    assert z.shape == (2, model.encoder.feature_dim)

    saved_model = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = build_optimizer(model, criterion, args)
    model.train()
    bns = frozen_batchnorms(model)
    report["frozen_batchnorm_layers"] = len(bns)
    report["frozen_batchnorms_in_eval_after_model_train"] = all(not m.training for _, m in bns)
    before = {n: m.running_mean.clone() for n, m in bns}

    loss, sbcl, nce = forward_loss(model, criterion, batch, device, args.amp)
    report["first_batch_loss"] = {"total": loss.item(), "sbcl": sbcl.item(), "infonce": nce.item()}
    report["first_batch_losses_finite"] = bool(all(torch.isfinite(t) for t in (loss, sbcl, nce)))
    log(f"  first batch: total={loss.item():.4f} sbcl={sbcl.item():.4f} infonce={nce.item():.4f}")
    opt.zero_grad(set_to_none=True)
    loss.backward()

    grads = {}
    for name, p in model.named_parameters():
        if name.startswith("encoder."):
            g = None if p.grad is None else p.grad.detach().norm().item()
            grads[name] = (p.requires_grad, g)
    trainable_with_grad = [n for n, (rg, g) in grads.items() if rg and g is not None and g > 0]
    trainable_without = [n for n, (rg, g) in grads.items() if rg and (g is None or g == 0)]
    frozen_with_grad = [n for n, (rg, g) in grads.items() if not rg and g is not None]
    report["encoder_trainable_tensors_with_gradient"] = len(trainable_with_grad)
    report["encoder_trainable_tensors_without_gradient"] = trainable_without
    report["encoder_frozen_tensors_with_gradient"] = frozen_with_grad
    per_module = {}
    for n in model.encoder.trainable_module_names() or [""]:
        n = n.split(" (")[0]
        prefix = f"encoder.{n}." if n else "encoder."
        norms = [g for k, (rg, g) in grads.items() if k.startswith(prefix) and g is not None]
        per_module[n or "encoder"] = float(np.sqrt(sum(g * g for g in norms))) if norms else None
    report["gradient_norm_per_trainable_encoder_module"] = per_module
    for k, v in per_module.items():
        log(f"  gradient norm reaching {k}: {v}")

    opt.step()
    report["frozen_bn_running_stats_unchanged"] = all(
        torch.equal(before[n], m.running_mean) for n, m in bns)
    changed = [k for k, v in model.state_dict().items()
               if k.startswith("encoder.") and v.dtype.is_floating_point
               and "running" not in k and not torch.equal(v, saved_model[k])]
    report["encoder_weight_tensors_changed_by_one_update"] = len(changed)

    model.load_state_dict(saved_model)           # undo the check update
    del opt
    ok = (report["first_batch_losses_finite"] and not trainable_without and not frozen_with_grad
          and report["frozen_batchnorms_in_eval_after_model_train"]
          and report["frozen_bn_running_stats_unchanged"] and len(trainable_with_grad) > 0)
    report["passed"] = bool(ok)
    return report


# ----------------------------------------------------------------------------- outputs
HIST_FIELDS = ["epoch", "train_total", "train_sbcl", "train_infonce",
               "val_total", "val_sbcl", "val_infonce", "epoch_time_s", "peak_gpu_mem_gib"]


def write_history(history, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HIST_FIELDS)
        w.writeheader()
        w.writerows(history)


def plot_history(history, path, title):
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key in zip(axes, ["total", "sbcl", "infonce"]):
        ax.plot(ep, [h[f"train_{key}"] for h in history], "o-", label="train")
        ax.plot(ep, [h[f"val_{key}"] for h in history], "s-", label="validation")
        ax.set_title({"total": "Total MBCE loss", "sbcl": "SBCL", "infonce": "InfoNCE"}[key])
        ax.set_xlabel("epoch")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(alpha=.3)
        ax.legend()
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_resume(path, model, criterion, optimizer, scaler, epoch, history, best, stale):
    torch.save({"model": model.state_dict(), "loss_module": criterion.state_dict(),
                "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "scheduler": None, "completed_epoch": epoch, "history": history,
                "best_val_total": best, "epochs_without_improvement": stale,
                "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                        "python": random.getstate()}}, path)


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    name = args.exp_name or f"{args.encoder}_{args.train_mode}{'_layer4' if args.encoder == 'resnet50' and args.train_mode == 'partial' else ''}_bs{args.batch_size}_seed{args.seed}"
    out = Path(args.out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "train_log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"=== {name} ===  device: {device_name(device)}")

    model = MBCE(encoder=args.encoder, train_mode=args.train_mode).to(device)
    enc = model.encoder
    criterion = MBCELoss(lambda_weight=args.lambda_weight, temperature=args.temperature).to(device)
    log(f"encoder {enc.name}: {enc.weights_id}  D={enc.feature_dim}  input={enc.input_size}  "
        f"mean={enc.mean} std={enc.std}")

    enc_names, mbce_names, param_names = trainable_module_report(model)
    total_p, train_p = count_params(model), count_params(model, True)
    enc_total, enc_train = count_params(enc), count_params(enc, True)
    log("trainable encoder modules: " + ", ".join(enc_names))
    log("trainable MBCE modules:    " + ", ".join(mbce_names))
    log("frozen encoder modules:    " + ", ".join(enc.frozen_module_names() or ["none"]))
    log(f"parameters: total {total_p:,} | trainable {train_p:,} "
        f"(encoder {enc_train:,} of {enc_total:,}; MBCE layers {train_p - enc_train:,})")
    (out / "trainable_modules.txt").write_text(
        "TRAINABLE ENCODER MODULES\n" + "\n".join(enc_names)
        + "\n\nFROZEN ENCODER MODULES\n" + "\n".join(enc.frozen_module_names() or ["none"])
        + "\n\nTRAINABLE MBCE MODULES\n" + "\n".join(mbce_names)
        + "\n\nTRAINABLE PARAMETER TENSORS\n" + "\n".join(param_names)
        + f"\n\ntotal parameters: {total_p}\ntrainable parameters: {train_p}\n"
          f"trainable encoder parameters: {enc_train}\n")

    loader_kw = dict(size=enc.input_size, mean=enc.mean, std=enc.std,
                     batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed)
    train_loader = get_task3_dataloader(args.task3_dir, "unlabeled", train=True, **loader_kw)
    val_loader = get_task3_dataloader(args.task3_dir, "validation", train=False, **loader_kw)
    log(f"unlabeled training images: {len(train_loader.dataset)} ({len(train_loader)} batches); "
        f"validation images: {len(val_loader.dataset)} ({len(val_loader)} batches, fixed views, seed {args.seed})")

    show_five_inputs(train_loader.dataset, out / "five_inputs.png",
                     f"{name}: five inputs from one unlabeled image")

    config = {
        "experiment": name, "encoder": enc.name, "pretrained_weights": enc.weights_id,
        "pretrained_weights_revision": weights_revision(enc),
        "feature_vector": enc.vector_source, "feature_dim": enc.feature_dim,
        "train_mode": args.train_mode, "input_size": enc.input_size,
        "frequency_decomposition_size": 256,
        "normalization": {"mean": list(enc.mean), "std": list(enc.std),
                          "pixel_scaling": "8-bit PNG / 255 once, grayscale repeated to 3 channels"},
        "batch_size": args.batch_size,
        "optimizer": "Adam", "grad_clip_norm": 1.0,
        "learning_rates": ({"all_parameters": args.lr} if args.train_mode == "full"
                           else {"trainable_encoder_layers": args.lr_encoder,
                                 "new_mbce_layers": args.lr_head}),
        "lambda": args.lambda_weight, "temperature": args.temperature, "seed": args.seed,
        "amp": args.amp, "epochs_requested": args.epochs,
        "trainable_encoder_modules": enc_names, "trainable_mbce_modules": mbce_names,
        "frozen_encoder_modules": enc.frozen_module_names(),
        "params_total": total_p, "params_trainable": train_p,
        "params_trainable_encoder": enc_train,
        "train_images": len(train_loader.dataset), "val_images": len(val_loader.dataset),
        "val_patients": len({r["patient_key"] for r in val_loader.dataset.records}),
        "device": device_name(device), "torch": torch.__version__, "repository": git_info(),
        "task3_dir": str(args.task3_dir),
        "smoke_test_limits": {"max_train_batches": args.max_train_batches,
                              "max_val_batches": args.max_val_batches},
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))

    log("running checks ...")
    checks = sanity_checks(model, criterion, args, train_loader, device, log)
    (out / "sanity_checks.json").write_text(json.dumps(checks, indent=2))
    log(f"checks passed: {checks['passed']}")
    if not checks["passed"]:
        raise SystemExit(f"checks failed, see {out / 'sanity_checks.json'}")
    if args.check_only:
        return

    set_seed(args.seed)
    optimizer = build_optimizer(model, criterion, args)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp == "fp16" and device.type == "cuda"))
    history, best, stale, start = [], float("inf"), 0, 1
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        criterion.load_state_dict(ck["loss_module"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        history, best, stale = ck["history"], ck["best_val_total"], ck["epochs_without_improvement"]
        start = ck["completed_epoch"] + 1
        torch.set_rng_state(ck["rng"]["torch"].cpu())
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])
        log(f"resumed from {args.resume} at epoch {start}")

    mem = PeakMemory(device)
    for epoch in range(start, args.epochs + 1):
        mem.reset()
        t0 = time.time()
        tr = run_epoch(model, train_loader, criterion, optimizer, scaler, device, args, mem, True)
        train_time = time.time() - t0
        va = run_epoch(model, val_loader, criterion, None, scaler, device, args, mem, False)
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in tr.items()},
               **{f"val_{k}": v for k, v in va.items()},
               "epoch_time_s": round(train_time, 1), "peak_gpu_mem_gib": round(mem.value(), 2)}
        history.append(row)
        improved = va["total"] < best
        if improved:
            best, stale = va["total"], 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_total": best,
                        "config": config}, out / "best.pt")
        else:
            stale += 1
        save_resume(out / "last.pt", model, criterion, optimizer, scaler, epoch, history, best, stale)
        write_history(history, out / "losses.csv")
        plot_history(history, out / "loss_curves.png", name)
        log(f"epoch {epoch}/{args.epochs}  train total={tr['total']:.4f} sbcl={tr['sbcl']:.4f} "
            f"nce={tr['infonce']:.4f} | val total={va['total']:.4f} sbcl={va['sbcl']:.4f} "
            f"nce={va['infonce']:.4f} | {train_time:.0f}s/epoch peak={row['peak_gpu_mem_gib']}GiB"
            + ("  *best (val)*" if improved else ""))
        if stale >= args.patience:
            log("early stopping")
            break

    summary = {
        "experiment": name, "encoder_and_weights": f"{enc.name}: {enc.weights_id}",
        "input_size": enc.input_size,
        "trainable_layers": "; ".join(enc_names) + " + MBCE cross-attention/bottleneck/projection",
        "trainable_params": train_p, "trainable_encoder_params": enc_train, "total_params": total_p,
        "batch_size": args.batch_size, "gpu": device_name(device),
        "peak_gpu_mem_gib": max((h["peak_gpu_mem_gib"] for h in history), default=None),
        "mean_epoch_time_s": round(float(np.mean([h["epoch_time_s"] for h in history])), 1) if history else None,
        "completed_epochs": len(history),
        "best_epoch_by_val": min(history, key=lambda h: h["val_total"])["epoch"] if history else None,
        "best_val_total": best,
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"done. outputs in {out}")


if __name__ == "__main__":
    main()
