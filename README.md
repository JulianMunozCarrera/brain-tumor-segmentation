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
| `unet` | A plain U-Net trained from scratch, no pretrained weights (about 7.8M parameters) |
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

I used 271 scans from 118 patients (the BraTS 2024 GLI "additional training data" release), split by patient into 196 training, 40 validation and 35 test scans. These are the scores on the 35 test scans, for the U-Net trained from scratch:

| Tumor Region    | Dice (mean ± std) | Dice (median) | HD95 mm (mean) | HD95 mm (median) | Sensitivity | Specificity |
|-----------------|-------------------|---------------|----------------|------------------|-------------|-------------|
| Whole Tumor     | 0.870 ± 0.177     | 0.920         | 14.1           | 3.0              | 0.918       | 0.9990      |
| Tumor Core      | 0.748 ± 0.300     | 0.877         | 48.2           | 3.5              | 0.788       | 0.9998      |
| Enhancing Tumor | 0.781 ± 0.270     | 0.887         | 36.9           | 2.0              | 0.800       | 0.9998      |

The medians are a lot better than the means. On a typical scan nearly all of the outline is within 2 to 4 mm of the expert one, but a few scans go badly wrong and drag the average down. Those are the ones I want to fix next.

A good case (Dice 0.96 to 0.97):

![Prediction next to the expert labels, good case](results/figures/BraTS-GLI-02408-100_prediction.png)

A weaker one. The core is right, but the swelling is off (whole tumor Dice 0.76):

![Prediction next to the expert labels, weaker case](results/figures/BraTS-GLI-02405-100_prediction.png)

### From scratch vs pretrained

| Model | Validation Dice (best) | WT | TC | ET |
|---|---|---|---|---|
| `unet`, from scratch | 0.881 | **0.870** | 0.748 | 0.781 |
| `resnet_unet`, pretrained | 0.871 | 0.852 | **0.801** | **0.803** |

(WT, TC and ET are mean Dice on the test scans.)

No clear winner. The pretrained model learned much faster: it reached 0.871 validation Dice in 7 epochs, and the plain U-Net needed 25 to pass that. On the test scans it did better on the core and enhancing tumor and worse on the whole tumor. The medians are almost the same, so the gap comes from a few hard scans, and 35 scans is too few to call it. The pretrained run also stopped early at epoch 15, while its learning rate was still high, so it may have had more to give.

### Which scan matters for which region

![Dice lost when each MRI scan is hidden](results/figures/modality_ablation.png)

| Hidden scan | WT | TC | ET |
|---|---|---|---|
| none | 0.870 | 0.748 | 0.781 |
| T1 | 0.782 | 0.622 | 0.638 |
| T1c | 0.835 | 0.189 | 0.178 |
| T2 | 0.797 | 0.816 | 0.823 |
| FLAIR | 0.175 | 0.365 | 0.382 |

The two big effects match radiology. Without T1c the model can barely find enhancing tumor, and without FLAIR it can barely find the whole tumor. The surprise is T2: hiding it made the core and enhancing scores slightly *better*. I go through this in [docs/neuroscience_analysis.md](docs/neuroscience_analysis.md).

### Training curves

![Loss and validation Dice over 40 epochs](results/figures/training_curves.png)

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

- **Small test set.** 35 scans from 18 patients, and one train/test split. The averages move a lot if one or two scans change.
- **Grad-CAM is only a rough guide.** The heat maps usually cover the tumor, but some also light up the empty background next to the head, so I trust the hidden scan experiment more.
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

**Julian Munoz** · CS (AI/ML) · Neuroscience
