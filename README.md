# Brain Tumor Segmentation from MRI

[![tests](https://github.com/JulianMunozCarrera/brain-tumor-segmentation/actions/workflows/tests.yml/badge.svg)](https://github.com/JulianMunozCarrera/brain-tumor-segmentation/actions/workflows/tests.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JulianMunozCarrera/brain-tumor-segmentation/blob/main/notebooks/train_on_colab.ipynb)

A U-Net in PyTorch that finds and outlines brain tumors on MRI scans. I started in neuroscience before switching to CS, so I wanted a project that uses both.

![Model prediction next to the expert labels](results/figures/BraTS-GLI-02408-100_prediction.png)

## What it does

Each patient has 4 MRI scans of the same brain (T1, T1 with contrast, T2, FLAIR). The model looks at all 4 and marks three regions:

- **Whole tumor (WT)**: everything, including the swelling around it
- **Tumor core (TC)**: the solid part, no swelling
- **Enhancing tumor (ET)**: the part that lights up with contrast, usually the most active

The data is from the BraTS 2024 glioma challenge. I used the "additional training data" release: 271 scans from 118 patients.

## Results

Scores on 35 test scans from patients the model never saw in training. Dice is how much the prediction overlaps the expert's outline (1 = perfect). HD95 is roughly how far apart the two outlines are.

| Region | Dice (mean) | Dice (median) | HD95 mm (median) |
|---|---|---|---|
| Whole tumor | 0.870 | 0.920 | 3.0 |
| Tumor core | 0.748 | 0.877 | 3.5 |
| Enhancing tumor | 0.781 | 0.887 | 2.0 |

The median is a lot higher than the mean because a few scans go really wrong. Full table in [results/metrics_test.md](results/metrics_test.md).

Not every case looks like the one at the top. On this one it got the core but was off on the swelling (WT Dice 0.76):

![A weaker prediction](results/figures/BraTS-GLI-02405-100_prediction.png)

### Does a pretrained model help?

I also trained a version that starts from a ResNet34 pretrained on normal photos.

| Model | WT | TC | ET |
|---|---|---|---|
| U-Net from scratch | 0.870 | 0.748 | 0.781 |
| ResNet34 U-Net | 0.852 | 0.801 | 0.803 |

It learned a lot faster, but the final scores are too close to pick a winner with only 35 test scans.

### Which MRI scan matters most?

I hid one scan at a time and checked how much the Dice dropped.

![Dice lost when each scan is hidden](results/figures/modality_ablation.png)

Without T1 contrast it can barely find the enhancing tumor, and without FLAIR it can barely find the whole tumor. That matches what each scan is used for in real life. Hiding T2 made TC and ET a bit better, which I didn't expect and still need to look into.

## Running it

```bash
git clone https://github.com/JulianMunozCarrera/brain-tumor-segmentation.git
cd brain-tumor-segmentation
pip install -r requirements.txt
```

To try it without the real data, this makes fake scans and runs everything on them (the scores mean nothing, it just shows the code works):

```bash
python scripts/make_synthetic_data.py --out data/synthetic --n 12
python -m src.preprocess --raw_dir data/synthetic --out_dir data/processed
python -m src.train --epochs 3
python -m src.evaluate
```

For the real data you need access to BraTS 2024 on [Synapse](https://www.synapse.org/Synapse:syn59059776). I don't have an NVIDIA GPU, so I trained on a free Colab T4 with [this notebook](notebooks/train_on_colab.ipynb). 40 epochs took about an hour and a half.

To run it on one patient:

```bash
python -m src.predict --case path/to/patient_folder --out prediction.nii.gz
```

## Files

```
configs/     settings
src/         preprocessing, model, training, evaluation, figures
scripts/     makes the fake test data
notebooks/   data exploration and the Colab training notebook
tests/       run with pytest
docs/        notes on why I did things a certain way
results/     scores and figures
```

## Things to know

- I split by patient, not by slice. Slices from the same brain look almost the same, so mixing them would make the test score look better than it is.
- It works on 2D slices, so it can't see the slices above and below. A 3D model would probably do better but needs a bigger GPU.
- The BraTS 2024 scans are from after treatment, and some have a hole where tumor was removed. I treat that as background for now.
- The official 2024 leaderboard scores each lesion separately. I use normal per-scan Dice, so the numbers can't be compared directly.
- This is a student project, not something to use on real patients.

## To do**

- [ ] Look at the worst scans and figure out why they fail
- [ ] Write up the neuroscience side ([docs/neuroscience_analysis.md](docs/neuroscience_analysis.md))
- [ ] Train on the full BraTS 2024 set (almost 35GB might have to resume on free colab notebooks)
- [ ] Small demo website (maybe)

## References

- Ronneberger et al. (2015), U-Net
- de Verdier et al. (2024), The 2024 BraTS Challenge: Glioma Segmentation on Post-treatment MRI
- Lin et al. (2017), Focal Loss for Dense Object Detection
- Selvaraju et al. (2017), Grad-CAM
