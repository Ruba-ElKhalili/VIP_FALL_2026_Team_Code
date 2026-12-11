# VIP Fall 2026 — Team Source Code

This private repository brings together the source code submitted for the VIP Fall 2026 LEPset ultrasound representation-learning project. The code is organized by student and by task, based on the **VIP_FALL_2026 → Student Deliverables** course Drive.

## Team

| Student | Work | Task 3 | Task 4 | Task 5 |
|---|---|---|---|---|
| [Ruba El Khalili](students/Ruba_El_Khalili/) | ResNet-50 | Data preparation | MBCE pretraining | Baseline/MBCE LP and FT |
| [Chelsey Saydi](students/Chelsey_Saydi/) | MBCE implementation; MedSigLIP | Data preparation | MBCE scripts/package; MedSigLIP pretraining notebook | MedSigLIP baseline LP and FT; MBCE runs pending |
| [Andrew Sleiman](students/Andrew_Sleiman/) | BiomedCLIP | Data preparation | MBCE pretraining | Baseline/MBCE LP and FT |
| [Carla Doumit](students/Carla_Doumit/) | ViT-B/16 | Data preparation | MBCE pretraining | Baseline/MBCE LP and FT |

## Organization

- **Task 3:** LEPset preparation, patient split, preprocessing, and frequency views.
- **Task 4:** Multi-Band Contrastive Encoding self-supervised experiments using different encoders.
- **Task 5:** Frozen linear probing, partial fine-tuning, and comparison results where submitted.
- **Earlier course research:** Literature review and research summaries remain on the course Drive; no executable Task 1/2 code was found.

See [SOURCE_MANIFEST.csv](SOURCE_MANIFEST.csv), [DATA_AND_REPRODUCIBILITY.md](DATA_AND_REPRODUCIBILITY.md), and [CONTRIBUTING.md](CONTRIBUTING.md).

## Files intentionally excluded

Raw medical images, patient-level manifests, large datasets, pretrained model weights, optimizer/resume checkpoints, and notebook output caches are not part of this source repository. Original Drive sources and results are retained separately. Notebook *code and markdown* cells were preserved; generated outputs were removed to keep them reviewable.

**Important:** Scripts and notebooks preserve the authors' original paths and assumptions; they are not necessarily standalone or immediately executable outside their original Colab/Drive environment. Do not treat a missing Task 5 submission as a completed experiment.

Initially collected from the course Drive on December 6, 2026; Andrew's Task 5 submission was added on December 8, 2026. Please confirm the complete roster with the team before publishing outside the course.

## Audited ResNet-50 code dependency

Ruba's Task 3/4 notebooks load code from the original MBCE authors' repository. The **exact source revision recorded for Task 4** is linked as a Git submodule in [`dependencies/Multi-Band-Contrastive-Encoder`](dependencies/Multi-Band-Contrastive-Encoder), pinned to `2534bb106026d9d8273714c50d152bd34aadbe71`. Clone with `git clone --recurse-submodules` to retrieve it. This is **not** the same thing as Chelsey's separately adapted MBCE files.

See [`CODE_DEPENDENCY_AUDIT.md`](CODE_DEPENDENCY_AUDIT.md) for the verified notebook relationships and the saved personal-Drive artifacts required to reproduce Task 4 and Task 5. Original model weights and medical-image data stay in Drive.
