# 🧠 Brain Tumor Segmentation from MRI

> A U-Net that outlines brain tumors on MRI scans, trained on the BraTS glioma dataset. I built it to learn deep learning properly and to connect it with what I studied in neuroscience.

[![tests](https://github.com/JulianMunozCarrera/brain-tumor-segmentation/actions/workflows/tests.yml/badge.svg)](https://github.com/JulianMunozCarrera/brain-tumor-segmentation/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3+-ee4c2c.svg)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JulianMunozCarrera/brain-tumor-segmentation/blob/main/notebooks/train_on_colab.ipynb)

---

## What it does

A brain MRI exam is really four different scans of the same head (T1, T1 with contrast, T2 and FLAIR). Each one makes different tissue bright. The model looks at all four at once and marks every voxel as belonging to one of three tumor regions:

- **Whole Tumor (WT)**: everything abnormal, including the swelling around the tumor
- **Tumor Core (TC)**: the solid tumor without the swelling
- **Enhancing Tumor (ET)**: the part that lights up after contrast is injected

Doing this by hand takes a neuroradiologist a long time per patient, and two experts will not draw exactly the same outline. That is the reason people want to automate it.

### Why these three regions matter

- **Enhancing tumor** shows where the blood-brain barrier has broken down, which points to active, high grade tumor. It is usually the main target for maximal safe resection.
- **The non enhancing core** includes necrosis, tissue that outgrew its blood supply. Necrosis is one of the hallmarks of glioblastoma.
- **The swelling** (bright on FLAIR) is not just water. In high grade gliomas it also contains infiltrating tumor cells, so the line between "tumor" and "brain" is blurry in the biology itself, not only in the image.

More on this in [docs/neuroscience_analysis.md](docs/neuroscience_analysis.md).

---

## How it works

```
raw scans (.nii.gz)
   │  preprocess.py   normalize each scan, crop to the brain, save slices as numpy
   ▼
2D slices (4 channels)
   │  train.py        U-Net, Dice + focal loss, augmentation, mixed precision
   ▼
trained model
   │  evaluate.py     stack the slice predictions back into a 3D brain, score per patient
   ▼
Dice, HD95, sensitivity, specificity for WT / TC / ET
```

Two models are included so they can be compared:

| Model | What it is |
|---|---|
| `unet` | A U-Net I wrote from scratch (about 7.8M parameters) |
| `resnet_unet` | The same decoder on top of a ResNet34 encoder pretrained on ImageNet, with the first layer changed to take 4 MRI channels (about 24M parameters) |

## Things I was careful about

These are the parts that are easy to get wrong and quietly give you a score that looks great and means nothing.

- **Split by patient, not by slice.** Neighbouring slices of one brain look almost identical. If they land on both sides of the split, the model has effectively seen the test set. BraTS 2024 also has several scans of the same patient from different days, so I group by patient ID before splitting.
- **A test set that is never touched.** Validation patients are used to choose the best checkpoint, so their score is slightly optimistic. The numbers I report come from separate test patients.
- **Score in 3D, per patient.** The model works on 2D slices, but the evaluation rebuilds the full volume and scores each patient, the way BraTS does. Averaging over slices would give a different (and less meaningful) number.
- **Label numbers changed between BraTS years.** Enhancing tumor is label 4 in the 2021 data and label 3 from 2023 on, and in 2024 label 4 means resection cavity instead. The preprocessing maps everything to one convention so this cannot silently break the masks.
- **Loss in full precision.** With mixed precision, summing a whole batch of pixels for the Dice loss overflows 16 bit floats, so the loss is always computed in 32 bit.

The reasoning behind each choice is written up in [docs/design_notes.md](docs/design_notes.md).

## Experiments

1. **From scratch vs pretrained encoder.** Does starting from ImageNet weights help on MRI, which looks nothing like a photo?
2. **Which scan matters for which region?** `ablation.py` blanks out one MRI scan at a time and measures how much Dice is lost. Radiology says T1 with contrast should matter most for enhancing tumor and FLAIR for whole tumor, so this checks whether the model learned the same thing.
3. **Grad-CAM.** Heat maps of where the network is looking when it marks each region.

---

## Results

> Training on the full dataset is in progress. This table is produced by `python -m src.evaluate` on the held out test patients and will be filled in from that output, along with example predictions and the ablation chart.

| Tumor Region    | Dice (mean ± std) | Dice (median) | HD95 mm (mean) | Sensitivity | Specificity |
|-----------------|-------------------|---------------|----------------|-------------|-------------|
| Whole Tumor     | -                 | -             | -              | -           | -           |
| Tumor Core      | -                 | -             | -              | -           | -           |
| Enhancing Tumor | -                 | -             | -              | -           | -           |

---

## Run it yourself

### Install

```bash
git clone https://github.com/JulianMunozCarrera/brain-tumor-segmentation.git
cd brain-tumor-segmentation
pip install -r requirements.txt
```

### Try the whole pipeline in a few minutes (no real data needed)

This uses fake blob "brains" just to show that every step runs. It works on a laptop CPU.

```bash
python scripts/make_synthetic_data.py --out data/synthetic --n 12
python -m src.preprocess --raw_dir data/synthetic --out_dir data/processed
python -m src.train --epochs 3
python -m src.evaluate
python -m src.visualization
```

### Train on the real data

1. Request access to BraTS on [Synapse](https://www.synapse.org/brats) and download the adult glioma (GLI) training data.
2. Unzip it into `data/raw/`. Each case is a folder with four scans and a `seg` file.
3. Run:

```bash
python -m src.preprocess                 # once, about an hour for everything
python -m src.train                      # add --resume to continue an interrupted run
python -m src.evaluate                   # test set scores
python -m src.ablation                   # which scan matters for which region
python -m src.visualization              # curves, example predictions, Grad-CAM
```

No NVIDIA GPU? Open [notebooks/train_on_colab.ipynb](notebooks/train_on_colab.ipynb) in Google Colab. The code also runs on Apple Silicon (MPS) and on CPU, just slower.

### Segment a single case

```bash
python -m src.predict --case data/raw/BraTS-GLI-00005-100 --out prediction.nii.gz
```

The output lines up with the original scans and can be opened on top of them in ITK-SNAP or 3D Slicer.

### Tests

```bash
pytest
```

---

## Project structure

```
brain-tumor-segmentation/
├── configs/config.yaml          every setting in one place
├── src/
│   ├── preprocess.py            raw scans -> normalized, cropped numpy slices
│   ├── dataset.py               PyTorch Dataset + the patient level split
│   ├── transforms.py            augmentation (flip, rotate, zoom, brightness, noise)
│   ├── model.py                 U-Net from scratch + ResNet34 U-Net
│   ├── losses.py                Dice loss, focal loss
│   ├── metrics.py               Dice, HD95, sensitivity, specificity
│   ├── train.py                 training loop, checkpoints, early stopping
│   ├── evaluate.py              3D per patient scores on the test set
│   ├── predict.py               segment one case and save a .nii.gz
│   ├── ablation.py              hide one MRI scan at a time
│   ├── visualization.py         curves, overlays, Grad-CAM
│   ├── labels.py                label numbers <-> the three regions
│   └── utils.py
├── scripts/make_synthetic_data.py   fake data for testing
├── tests/                       unit tests + an end to end run on fake data
├── notebooks/                   data exploration, Colab training
└── docs/                        design notes, neuroscience analysis
```

---

## Limitations

- **2D, not 3D.** The model sees one slice at a time and has no idea what is above or below it. A 3D network like nnU-Net does better, but it does not fit on a free Colab GPU. This is the biggest thing I would change with more compute.
- **Resection cavity is ignored.** BraTS 2024 is post-treatment data and labels the surgical cavity as its own class. I kept the classic three regions, so the cavity is treated as background.
- **Not the official metric.** BraTS 2024 ranks teams with lesion-wise Dice. I report the older per-case Dice and HD95, so my numbers are not directly comparable to the 2024 leaderboard.
- **Research code.** This is a learning project. It is not a medical device and should not be used on real patients.

## References

- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation.
- Menze, B. H., et al. (2015). The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS).
- de Verdier, M. C., et al. (2024). The 2024 Brain Tumor Segmentation (BraTS) Challenge: Glioma Segmentation on Post-treatment MRI.
- Isensee, F., et al. (2021). nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.
- Lin, T.-Y., et al. (2017). Focal Loss for Dense Object Detection.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.

## License

MIT, see [LICENSE](LICENSE).

## Author

**Julian Munoz** · CS (AI/ML) · Neuroscience · Aspiring Neurosurgeon

*Building at the intersection of artificial intelligence and neurosurgery.*
