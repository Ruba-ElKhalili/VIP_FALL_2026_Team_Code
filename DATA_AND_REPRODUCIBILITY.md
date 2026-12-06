# Dataset access and reproducibility

This is a **source-code archive**, not a packaged dataset or a fully runnable training environment.

The LEPset medical images and patient-level manifests are retained in authorized course Google Drive folders. Their omission prevents distributing large and potentially sensitive datasets in GitHub. Trained weights and resume checkpoints are likewise excluded.

Most notebooks were developed on Google Colab and contain absolute paths such as `/content/drive/MyDrive/...`. Before running on another account:
1. Obtain access to the correct dataset and saved weights from the instructor/team.
2. Replace local Drive paths with your own authorized paths.
3. Install the dependencies in the specific notebook or included requirements file. The different encoders do **not** share a single guaranteed environment.
4. Preserve the patient-level train/validation/test separation and use validation metrics for model selection.
5. Do not tune on the held-out test set or accidentally rerun expensive training.

The notebook code and explanatory cells were retained, but execution counts and generated cell outputs were cleared for version-control readability. Original output-rich notebooks are preserved in the Drive.

Known missing sources: separate Task 5 notebooks for Chelsey Saydi and Andrew Sleiman were not present in the student deliverable folders when collected on December 6, 2026. These are **not** claims that the experiments were never performed.
