# Code dependency audit — Ruba El Khalili (VIP Fall 2026)

Reviewed against the four stored GitHub notebooks, Ruba's **Student Deliverables** folders, and the live personal Task 5 notebook on **December 6, 2026**. This document identifies code dependencies and necessary local artifacts; it does not imply that the repository contains the large research dataset or trained model checkpoints.

## 1. Checked notebooks

| Experiment | GitHub notebook | External inputs or code |
|---|---|---|
| Task 3 | `students/Ruba_El_Khalili/task03_data_preparation/Task3_LEPset_Data_Preparation_Final.ipynb` | Loads the original authors' `mbce/data/spectral.py` from their GitHub `main` branch at runtime; reads the original LEPset image folders under the user's Drive |
| Task 4 — preparation/reference | `students/Ruba_El_Khalili/task04_mbce_pretraining/Task4_ResNet50_Preparation_Reference.ipynb` | Clones the original MBCE repository and imports `mbce.data.datasets`, `mbce.data.spectral`, `mbce.models.mbce`, `mbce.losses.contrastive`; consumes Task 3 preprocessed images, frequency arrays and split files from Drive |
| Task 4 — actual continuation | `students/Ruba_El_Khalili/task04_mbce_pretraining/Task4_ResNet50_Fast_Resume_Colab.ipynb` | Same upstream MBCE Python modules; consumes Task 3 saved outputs and saved Task 4 checkpoint/resume state |
| Task 5 | `students/Ruba_El_Khalili/task05_classification/Task5_LEPset_ResNet50_Classification_Colab.ipynb` | Imports Python/PyTorch/scikit-learn; loads the Task 4 **best model weights** and Task 3 patient-split assignments and spatial arrays from Drive; uses its own saved selected-classifier checkpoints for later plots |

There is **no direct `%run` / notebook-to-notebook import** in these stored versions. The critical relation is **notebook output → saved file → later notebook** plus **external upstream MBCE Python modules**. Another earlier or unshared notebook cannot be ruled out solely by auditing the four archived versions.

## 2. The upstream source code is preserved by reference

- Original authors' repository: `https://github.com/dsatyam09/Multi-Band-Contrastive-Encoder`
- Task 4 recorded source revision: **`2534bb106026d9d8273714c50d152bd34aadbe71`** (from `settings_fast_resume.json`).
- Pinned Git submodule here: [`dependencies/Multi-Band-Contrastive-Encoder`](dependencies/Multi-Band-Contrastive-Encoder).
- Original MBCE repo has not declared a repository license in its tree. For this reason it is **linked as a submodule rather than vendored/copied** into the team code. Please follow the original authors' applicable terms for using or redistributing it.
- Chelsey's MBCE files under `students/Chelsey_Saydi/` are **not an exact replacement** for the original upstream modules: `data/datasets.py`, `models/backbone.py` and `models/mbce.py` differ. Keep both versions distinct.

To get the exact source dependency when cloning locally:

```bash
git clone --recurse-submodules https://github.com/Ruba-ElKhalili/VIP_FALL_2026_Team_Code.git
cd VIP_FALL_2026_Team_Code
git submodule update --init --recursive
git -C dependencies/Multi-Band-Contrastive-Encoder rev-parse HEAD
# Expected: 2534bb106026d9d8273714c50d152bd34aadbe71
```

### Google Colab path caveat

The **unchanged** Task 4 notebooks assume the original code is available at `/content/Multi-Band-Contrastive-Encoder` and automatically clone it if missing. To avoid silently taking a newer `main` version, run this *before* Task 4's import cells in a fresh Colab session:

```python
import subprocess
from pathlib import Path
repo = Path('/content/Multi-Band-Contrastive-Encoder')
if not repo.exists():
    subprocess.run(['git', 'clone', 'https://github.com/dsatyam09/Multi-Band-Contrastive-Encoder.git', str(repo)], check=True)
subprocess.run(['git', '-C', str(repo), 'checkout', '2534bb106026d9d8273714c50d152bd34aadbe71'], check=True)
```

For **Task 3**, the notebook's original `raw.githubusercontent.com/.../main/mbce/data/spectral.py` URL is not pinned. To retrieve the same fixed version, use `https://raw.githubusercontent.com/dsatyam09/Multi-Band-Contrastive-Encoder/2534bb106026d9d8273714c50d152bd34aadbe71/mbce/data/spectral.py`. The original notebook code is otherwise preserved unchanged.

## 3. Essential inputs intentionally retained in Google Drive

| Resource | Why it is needed | Drive location |
|---|---|---|
| LEPset source images | First-stage dataset preparation | Personal `LEPset_Task3_ruba/LEPset` |
| Patient-level splits and Task 3 preprocessed spatial/frequency arrays | Task 4 loader; Task 5 supervised training | Personal `LEPset_Task3_ruba/Results`, `Preprocessed`, `Frequency_Views` |
| `Task4_ResNet50/resnet50_layer4_medical_mbce/best_model_state.pth` | Input MBCE-pretrained weights for Task 5 | Personal Drive; also saved under VIP Student Deliverables / Ruba / Task 4 |
| `batch_resume_checkpoint.pth` | Resuming the original expensive Task 4 training, not required to read notebook source | Personal Task 4 results, excluded from GitHub due to size |
| Original and MBCE `resnet50_*_encoder.pth` | Selected starting weights used in Task 5 | Personal/VIP Task 5 folders |
| Task 5 `B-LP`, `M-LP`, `B-FT`, `M-FT` experiment checkpoints and prediction CSVs | Running post-training plotting and reproducing reported metrics without retraining | Personal/VIP Task 5 experiment subfolders |

Large medical datasets, split manifests and trained weights are not copied to GitHub. Notebook source code, experiment settings, and final comparison tables are included. Avoid sending patient/image data through a public repository.

## 4. Completeness checks

- Four individual Ruba notebooks checked: **all present**.
- Live personal Task 5 notebook vs GitHub copy: **37 of 37 cell sources identical** (including code and markdown); generated execution outputs were stripped for GitHub readability.
- No `%run`, `nbimporter`, `import-ipynb`, `exec(open(other_notebook))`, or other direct dependency on an unarchived `.ipynb` file was identified in these versions.
- Original external MBCE source: **identified and pinned through Git submodule**.
- Training/test model weights and saved preprocessed images: **in Drive, not GitHub**; they are inputs, not missing notebook code.

**Audit scope:** these are the code files found in the four supplied/student-deliverable notebooks. It is not a guarantee that a separate, unshared exploratory notebook, deleted notebook, or work outside the audited Drive folders never existed.
