# Ruba El Khalili — ResNet-50

- **Task 3:** LEPset data preparation, patient-level splits, and spatial/frequency preprocessing.
- **Task 4:** ResNet-50 MBCE pretraining and Colab preparation/resume notebooks, plus training settings.
- **Task 5:** ImageNet vs MBCE encoder classification via frozen linear probing (B-LP/M-LP) and last-layer fine-tuning (B-FT/M-FT), experiment settings and patient-level comparison tables.

The original checkpoints and results stay in [Ruba's course submission folder](https://drive.google.com/drive/folders/1ay-IE01TJ8NrZIewMlf_rvsMqVY0nfAx).

The notebooks are source-only versions for GitHub; their original outputs were left in Drive.

### Verified source dependencies

The Task 4 notebooks import MBCE from the original upstream code; their exact experimental upstream revision is pinned at [`../../dependencies/Multi-Band-Contrastive-Encoder`](../../dependencies/Multi-Band-Contrastive-Encoder). The Task 5 notebook loads Task 4's trained checkpoint and Task 3's saved arrays/patient splits from the course Drive, not another notebook's Python cells. Read [`CODE_DEPENDENCY_AUDIT.md`](../../CODE_DEPENDENCY_AUDIT.md) before attempting to rerun anything.

All 37 code/markdown cells in the live personal Task 5 notebook were verified to match the GitHub archive on December 6, 2026; output cells were intentionally removed on GitHub.
