"""Task 4, section 11: build the group comparison table from each run's run_summary.json.

    python scripts/task4_collect_comparison.py --runs_dir DRIVE/task4_runs [--extra other_runs ...]
Writes task4_comparison.csv in runs_dir. Do NOT pick the best encoder from pretraining loss.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

COLS = ["experiment", "encoder_and_weights", "input_size", "trainable_layers",
        "trainable_params", "trainable_encoder_params", "total_params", "batch_size",
        "gpu", "peak_gpu_mem_gib", "mean_epoch_time_s", "completed_epochs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    rows = []
    for d in [a.runs_dir, *a.extra]:
        for f in sorted(Path(d).glob("*/run_summary.json")):
            rows.append(json.loads(f.read_text()))
    df = pd.DataFrame(rows)[COLS]
    out = Path(a.runs_dir) / "task4_comparison.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
