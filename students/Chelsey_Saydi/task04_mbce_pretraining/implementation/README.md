# MBCE: Multi-Band Contrastive Encoding for Frequency-Aware Ultrasound Representation Learning

Ultrasound is cheap, portable, and everywhere in the clinic. Reading it well is the hard part. The scans are noisy, speckle muddies the picture, and the same organ can look different on two machines. Labeled ultrasound data is also scarce, so training a supervised model from scratch is usually off the table.

MBCE is our take on that problem. It is a self-supervised framework that learns from the *frequency* content of an ultrasound image, not just the pixels you see on screen. The idea is simple. Run each image through a Fourier transform, split the spectrum into low, mid, and high frequency bands, and treat those bands as different views of the same anatomy. A single shared ResNet-50 encodes all of them, a small cross-attention block ties the spatial picture back to its spectral bands, and a contrastive loss keeps the bands of one image in agreement while pushing them away from other images.

<p align="center">
  <img src="assets/Architecture_MBCE.png" alt="MBCE architecture" width="100%">
</p>

<p align="center"><em><b>Figure 1.</b> The MBCE architecture: a single shared ResNet-50 with multi-band spectral processing and spatial-to-spectral cross-attention fusion.</em></p>

---

## Why frequency?

Think about what a radiologist actually looks at. The broad shape of the tissue, the boundary of a lesion, the fine grainy texture inside it. These live at different scales, and in the frequency domain they fall apart almost on their own. Low frequencies carry the smooth, global structure. Mid frequencies pick up edges and transitions. High frequencies hold the fine speckle detail. Most self-supervised methods were built for natural photos, think cats, cars, and street scenes, and they quietly throw this structure away. MBCE leans into it instead.

Here is the short version of how it works:

- **Multi-band decomposition.** We take a centered 2-D FFT, add a Hann window to keep the edges clean, then carve the spectrum into three radial bands: low, mid, and high. Each band is rebuilt into an image and used as its own view.
- **One encoder, shared across the board.** A single ResNet-50, started from ImageNet weights, embeds the spatial view and all three band views into the same 2048-dimensional space. There is no separate network per view, which keeps the whole thing light.
- **Cross-attention that knows its place.** The spatial embedding asks the questions (it is the query) and each frequency band answers (it supplies the key and value). So the model uses the anatomy to decide which spectral cues are worth keeping.
- **A loss built for bands (SBCL).** The three bands of one image should agree with each other, and bands from different images should not. That is the whole objective, and we blend it with a standard spatial InfoNCE term.

Put it together and the training target is `L_total = λ·L_SBCL + (1 − λ)·L_InfoNCE`.

## What we found

Across breast (BUS-BRA, BUSI) and pancreas (LEPset) data, MBCE comes out ahead of the self-supervised baselines we compared against. The more telling test is the cross-organ one. We hold liver out of training completely, then evaluate on Liver-USG. The representation still transfers, and that is really the point. Different organs look different, but they share the same physics of speckle, acoustic attenuation, and scanner response, which is exactly what the frequency bands capture.

<p align="center">
  <img src="assets/gradcam_comparison.png" alt="Grad-CAM comparison" width="100%">
</p>

<p align="center"><em><b>Figure 2.</b> Grad-CAM comparison. MBCE keeps its attention on the lesion far more tightly than the baseline SSL methods.</em></p>

---

## Installation

```bash
git clone https://github.com/dsatyam09/Multi-Band-Contrastive-Encoder.git
cd Multi-Band-Contrastive-Encoder

python -m venv mbce_env
source mbce_env/bin/activate       # Windows: mbce_env\Scripts\activate

pip install -r requirements.txt
# optional: install as an editable package so `import mbce` works from anywhere
pip install -e .
```

You do not strictly need that last step. The scripts in `scripts/` add the repo root to `sys.path` on their own, so they run from the project root without installing anything.

---

## Getting your data ready

MBCE trains in two stages, and each one wants the data laid out a little differently. The self-supervised stage just needs a folder full of images. It ignores labels and searches sub-folders for you. The downstream stages (fine-tuning and evaluation) expect the usual one-folder-per-class layout that torchvision's `ImageFolder` reads.

```
dataset/
├── unlabeled/                 # SSL adaptation (no labels)
│   ├── img0001.png
│   └── ...
├── labeled/
│   ├── train/                 # downstream fine-tuning
│   │   ├── benign/
│   │   ├── malignant/
│   │   └── normal/
│   ├── val/                   # optional, for early stopping
│   └── test/                  # evaluation
│       ├── BUSBRA/   { benign, malignant }
│       ├── BUSI/     { benign, malignant, normal }
│       ├── LEPset/   { PC, NPC }
│       └── LIVERUSG/ { benign, malignant, normal }   # cross-organ, held out
```

The datasets we used in the paper:

| Dataset | Organ / modality | Images | Role |
|---------|------------------|--------|------|
| BUS-BRA | Breast (B-mode)  | 1,064  | Adaptation + downstream |
| BUSI    | Breast (B-mode)  | 780    | Adaptation + downstream (80/20 split) |
| LEPset  | Pancreas (EUS)   | 8,000  | Adaptation + downstream |
| Liver-USG | Liver (B-mode) | 770    | Cross-organ generalization (held out) |

For the primary datasets we split 70% for adaptation, 10% for validation, and 20% for evaluation.

---

## Running things

### 1. Self-supervised adaptation (SBCL + InfoNCE)

```bash
python scripts/pretrain.py \
    --data_dir dataset/unlabeled \
    --val_dir dataset/labeled/val \
    --epochs 300 \
    --batch_size 64 \
    --lr 3e-4 \
    --temperature 0.07 \
    --lambda_weight 0.5
```

Want to reproduce the loss ablation from the paper? Swap the spectral objective:

```bash
python scripts/pretrain.py --spectral_loss infonce   # MBCE + InfoNCE
python scripts/pretrain.py --spectral_loss rcl       # MBCE + RCL
python scripts/pretrain.py --spectral_loss sbcl      # MBCE + SBCL (proposed)
```

### 2. Downstream fine-tuning (frozen encoder + linear classifier)

```bash
python scripts/finetune.py \
    --data_dir dataset/labeled/train \
    --pretrained checkpoints/mbce_best.pth \
    --num_classes 3 \
    --epochs 30
```

### 3. Evaluation, including the cross-organ Liver-USG test

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/mbce_finetuned.pth \
    --test_dirs dataset/labeled/test/BUSBRA \
                dataset/labeled/test/BUSI \
                dataset/labeled/test/LEPset \
                dataset/labeled/test/LIVERUSG
```

### 4. Grad-CAM visualization

```bash
python scripts/gradcam.py \
    --checkpoint checkpoints/mbce_finetuned.pth \
    --image path/to/ultrasound.png \
    --output gradcam_out.png
```

### 5. Frequency-feature visualization (UMAP + pair plot)

```bash
python scripts/visualize_features.py \
    --data_dirs dataset/labeled/test/BUSBRA dataset/labeled/test/BUSI \
                dataset/labeled/test/LEPset dataset/labeled/test/LIVERUSG \
    --out_dir visualizations
```

---

## Training setup

These are the settings used in the paper.

| Hyperparameter | Value |
|----------------|-------|
| Backbone | ResNet-50 (ImageNet-pretrained) |
| Image size | 256 × 256 |
| Batch size | 64 |
| Learning rate | 3 × 10⁻⁴ (Adam) |
| Temperature τ | 0.07 |
| Epochs | 300, with early stopping on the validation contrastive loss |
| Feature / bottleneck / projection dims | 2048 / 128 / 256 |
| Band cutoffs | 0.25 ρ_max, 0.65 ρ_max |
| Hardware | NVIDIA RTX A4000 |

---

## What's in the repo

```
Multi-Band-Contrastive-Encoder/
├── mbce/                        # core package
│   ├── __init__.py
│   ├── data/                    # datasets & preprocessing
│   │   ├── spectral.py          # preprocessing + FFT sub-band decomposition
│   │   └── datasets.py          # SSL + supervised datasets/dataloaders
│   ├── models/                  # architecture
│   │   ├── backbone.py          # shared ResNet-50 (pretrained)
│   │   └── mbce.py              # MBCE model + cross-attention fusion
│   └── losses/                  # objectives
│       └── contrastive.py       # SBCL, InfoNCE, RCL, combined loss
├── scripts/                     # experiment entrypoints
│   ├── pretrain.py              # self-supervised adaptation (SBCL + InfoNCE)
│   ├── finetune.py              # downstream classification
│   ├── evaluate.py              # evaluation metrics on test sets
│   ├── gradcam.py               # Grad-CAM visualization
│   └── visualize_features.py    # UMAP + pair plot
├── assets/                      # figures used in the README
│   ├── Architecture_MBCE.pdf    # architecture figure (vector source)
│   ├── Architecture_MBCE.png    # rendered from the PDF for README display
│   └── gradcam_comparison.png
├── visualizations/              # generated UMAP / t-SNE / clustering / loss plots
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Pre-trained models

Grab the checkpoints here: [**Google Drive**](https://drive.google.com/drive/u/0/folders/1w3ETOdHNQOwOr-sRyzRD7KWvNLv6p-Dz)

---

## Citation

If MBCE helps your work, a citation is much appreciated. The paper has been accepted at IEEE Access, and we will fill in the final volume, article number, and DOI once they are assigned.

```bibtex
@article{dubey2026mbce,
  title   = {{MBCE}: Multi-Band Contrastive Encoding for Frequency-Aware Ultrasound Representation Learning},
  author  = {Dubey, Satyam and Meena, Tanushree and Mahapatra, Dwarikanath and Bozorgtabar, Behzad and Roy, Sudipta},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Accepted, to appear},
  doi     = {}
}
```

---

## Authors

| Author | Affiliation |
|--------|-------------|
| Satyam Dubey | Luddy School of Informatics, Computing, and Engineering, Indiana University Bloomington, USA; Jio Institute, India |
| Tanushree Meena | Indian Institute of Technology (IIT) Ropar, India |
| Dwarikanath Mahapatra | Khalifa University, Abu Dhabi, UAE |
| Behzad Bozorgtabar | Aarhus University, Denmark |
| Sudipta Roy (corresponding) | Jio Institute, India |

---

## Acknowledgment

Our thanks to Dr. Kalyan Tadepalli from H. N. Reliance Foundation Hospital and Research Centre, whose clinical guidance kept this project grounded in what actually matters at the bedside.

---

## Contact

- **Sudipta Roy** (corresponding author): sudiptaroy01@yahoo.com
- **Satyam Dubey**: satyamdubey5302@gmail.com
