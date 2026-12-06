"""Task 4, section 3: check the Task 3 outputs before training.

    python scripts/task4_check_task3_outputs.py --task3_dir /path/to/LEPset_Task3_outputs
Writes task4_task3_checks.json next to the manifests and exits non-zero on failure.
"""

import argparse
import hashlib
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from PIL import Image

from mbce.data.datasets import load_task3_records, resolve_task3_path, BAND_NAMES


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task3_dir", required=True)
    args = ap.parse_args()
    root = Path(args.task3_dir)
    report, ok = {}, True

    # 1. every eligible unlabeled image has low/mid/high views (raises otherwise)
    records = load_task3_records(root, "unlabeled")
    report["1_eligible_unlabeled_images_with_3_views"] = len(records)

    # 2. every saved PNG used for training loads as a 256x256 8-bit image
    bad = []
    for rec in records:
        for key in ("spatial",) + BAND_NAMES:
            try:
                im = Image.open(rec[key])
                if im.size != (256, 256) or im.mode != "L":
                    bad.append((rec[key], im.size, im.mode))
                np.asarray(im)
            except Exception as e:  # noqa: BLE001
                bad.append((rec[key], str(e)))
    report["2_png_files_checked"] = 4 * len(records)
    report["2_png_files_failed"] = bad[:20]
    ok &= not bad

    # 3. each labeled patient is in exactly one split
    images = pd.read_csv(root / "image_manifest.csv")
    lab = images[images.is_labeled.astype(bool)]
    n_splits = lab.groupby("patient_key").split.nunique()
    report["3_patients_in_more_than_one_split"] = int((n_splits > 1).sum())
    ok &= bool((n_splits == 1).all())

    # 4. image manifest agrees with the saved split file; fingerprint to compare across students
    assign = json.loads((root / "patient_split_assignments.json").read_text())
    mismatch = int((lab.patient_key.map(assign) != lab.split).sum())
    report["4_manifest_vs_saved_split_mismatches"] = mismatch
    report["4_split_file_sha256"] = sha256(root / "patient_split_assignments.csv")
    report["4_split_counts"] = (lab.groupby(["split", "class"]).patient_key.nunique()
                                .rename("patients").reset_index().to_dict("records"))
    ok &= mismatch == 0

    # 5. known overlap with validation/test patients was removed
    audit = pd.read_csv(root / "unlabeled_overlap_audit.csv")
    excluded = set(audit.loc[audit.eligible_for_pretraining.astype(str) != "True", "original_path"])
    used = {r["original_path"] for r in records}
    report["5_unlabeled_total"] = len(audit)
    report["5_excluded_identical_to_val_or_test"] = len(excluded)
    report["5_excluded_images_still_used"] = len(excluded & used)
    report["5_note"] = ("Unlabeled images are flat files with no patient IDs, so patient-level "
                        "overlap with validation/test patients cannot be fully checked. Only "
                        "exact duplicates (identical file or decoded pixels) were removed. The "
                        "unlabeled image count is not a patient count.")
    ok &= not (excluded & used)

    report["all_checks_passed"] = bool(ok)
    (root / "task4_task3_checks.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
