# Task 5 — Chelsey Saydi (MedSigLIP)

Encoder: image tower of `google/medsiglip-448` (448×448 input, mean/std 0.5, pooled output after `post_layernorm` and the frozen attention-pooling head, D = 1152).

## Files

- `Task5_MedSigLIP_Classification.ipynb`: runs B-LP, M-LP, B-FT and M-FT on Colab. Code only; outputs cleared.
- `all_test_metrics.csv`: patient-level test results of the completed runs (84 patients: 56 PC, 28 NPC). Values were copied from the run's `all_test_metrics.csv` in Drive (`MyDrive/MedSigLIP_Task5/`), rounded to 6 decimals.
- `../task04_mbce_pretraining/Task4_MedSigLIP_Pretraining.ipynb`: MBCE pretraining of MedSigLIP with `scripts/task4_pretrain.py` (produces the `best.pt` used by M-LP and M-FT).

## Settings

Taken from Carla's ViT-B/16 Task 5 notebook:

- Seed 42; 10 epochs for both protocols; Adam with no weight decay.
- Linear probe: batch 64, learning rate 1e-4.
- Fine-tuning: batch 8; learning rates 1e-5 (last two encoder layers + `post_layernorm`) and 1e-4 (new linear head).
- Augmentation: `RandomAffine(degrees=5, translate=(0.02, 0.02))` on fine-tuning training images only.
- Positive-class weight: NPC/PC training images (1274/1176).
- Selection: checkpoint with the best patient-level validation AUROC; threshold that maximises validation F1; test evaluated once.
- Uncertainty: 2,000 bootstrap resamples over test patients, plus a paired bootstrap for Δ.
- Precision: frozen MedSigLIP layers run in fp16 on the T4 (checked against float32, cosine > 0.999); trainable layers and head stay in float32. Same for all four runs.

B and M runs differ only in the starting encoder weights. The notebook checks this, and also checks that the MBCE checkpoint's frozen layers equal the original weights.

## Results

| Run | Threshold | TP | FP | TN | FN | Acc | Prec | Rec | F1 | AUROC | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B-LP | 0.498 | 42 | 16 | 12 | 14 | 0.643 | 0.724 | 0.750 | 0.737 | 0.739 | 0.872 |
| B-FT | 0.525 | 48 | 18 | 10 | 8 | 0.690 | 0.727 | 0.857 | 0.787 | 0.743 | 0.870 |
| M-LP | pending | | | | | | | | | | |
| M-FT | pending | | | | | | | | | | |

**Status:** the MedSigLIP MBCE pretraining (Task 4) has not completed yet because of Colab GPU limits, so M-LP and M-FT are pending. Once `best.pt` is in `MyDrive/MedSigLIP_Task4/`, re-running the notebook adds both runs and the Δ table without retraining the baselines.

Per-patient validation/test predictions, selected checkpoints and validation-AUROC curves stay in Drive (`MyDrive/MedSigLIP_Task5/<run>/`).
