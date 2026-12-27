# Design notes

Why the project is built the way it is. I wrote these down mostly so I would remember my own reasoning, and so anyone reading the code can see that the choices were made on purpose.

## 1. Why 2D slices and not the full 3D brain

A full scan is roughly 180 x 220 x 180 voxels times 4 scans. A 3D U-Net on that needs far more GPU memory than a free Colab T4 has, unless you train on small patches, which adds a lot of machinery.

So the model sees one axial slice at a time (4 channels, 192 x 192). 40 epochs took about an hour and a half on a free Colab T4.

The cost: the model cannot see the slices above and below. A blob on one slice might obviously be tumor if you could see it continue through the next five. I accept this for now and list it under limitations.

Important detail: even though training is 2D, **scoring is 3D**. For evaluation I run every slice of a patient, stack the results back into a volume, and compute Dice and HD95 on that volume.

## 2. Preprocessing once, up front

Opening four compressed `.nii.gz` files to get a single slice takes about a second. Training asks for hundreds of thousands of slices, so that would never finish.

`preprocess.py` does the slow part one time:

1. **Normalize** each scan so brain voxels have mean 0 and standard deviation 1. MRI intensities have no units. The same tissue can read 500 on one scanner and 1500 on another, so raw values cannot be compared between patients. Only brain voxels are used for the statistics, and the background stays exactly 0.
2. **Crop** a 192 x 192 window centred on the brain. Most of the image is empty air. 192 was picked because it fits a whole brain and divides by 32, which the network needs (it halves the image 5 times in the ResNet version).
3. **Save** as `.npy` with the slice axis first. That way one slice is one continuous chunk on disk and `np.load(..., mmap_mode="r")` can read just that chunk.

An `index.csv` lists every slice and how many tumor pixels it has, so the Dataset never has to open files just to find out what exists.

## 3. Splitting by patient

This is the one I think matters most.

If you shuffle all slices and split them 80/20, slice 70 of a patient ends up in training and slice 71 of the same patient in testing. They are nearly the same picture. The test score comes out high, and it is measuring memory, not skill. This is called data leakage.

BraTS 2024 makes it worse because the same patient can appear several times (`BraTS-GLI-00005-100`, `BraTS-GLI-00005-101` are two visits of patient 00005). Splitting by case would still leak.

So: take the patient ID, shuffle the patients, and put each patient with all of their scans into exactly one of train / val / test. There is a unit test that fails if a patient ever shows up in two groups.

## 4. Three groups, not two

- **train**: the model learns from these
- **val**: after every epoch I score on these and keep the best checkpoint
- **test**: used once, at the end, for the numbers in the README

Why not report the val score? Because I picked the checkpoint that happened to do best on val. That choice is a mild form of fitting to the val set. Test patients played no part in any decision, so their score is the honest one.

## 5. Throwing away most empty slices (training only)

Most slices contain no tumor. If the model sees all of them, the easiest thing to learn is "always say nothing". I keep all slices with tumor and a random 20% of the empty ones for training. Validation and test keep everything, because in real life the model has to handle the empty slices too.

## 6. Three overlapping regions instead of one label per pixel

The label file gives each voxel one number. I could train the model to predict that number (softmax). BraTS does not score it that way though. It scores WT, TC and ET, and those overlap: every ET voxel is also TC and also WT.

So the model has three outputs per pixel, each a separate yes/no (sigmoid). It trains directly on what it gets scored on. After predicting I force the nesting to hold (ET inside TC inside WT), since three independent answers could otherwise contradict each other.

## 7. The loss

Tumor is a tiny fraction of the pixels. Plain accuracy or plain cross entropy is happy with "everything is background".

- **Dice loss** only looks at overlap between prediction and truth. Background does not appear in the formula. I compute it over the whole batch at once, not per slice, because on a slice with no tumor a single wrong pixel makes that slice's Dice 0, which makes training jumpy.
- **Focal loss** is cross entropy that turns down the easy pixels, so the boundary pixels (the hard ones) drive learning.

Dice is good at getting the overall shape and size right, focal gives a clean per-pixel signal. Using both is standard for this problem.

One bug worth remembering: with mixed precision the network outputs 16 bit floats. Summing ~600,000 pixel values in 16 bit overflows to infinity. The loss casts to 32 bit first.

## 8. Two models

`unet` has no pretrained parts, so every layer is there to read in `model.py`. `resnet_unet` swaps the downward half for a ResNet34 pretrained on ImageNet.

ResNet expects 3 colour channels and I have 4 MRI scans. I replace the first conv with a 4 channel one, copy the pretrained weights into the first 3 channels, and fill the 4th with their average, so the network still starts from something sensible.

Whether photo features help on MRI is a real question, and comparing the two is one of the experiments. Short answer: it learned faster, but the final scores were too close to call on 35 test scans.

## 9. Training details

- **AdamW** with cosine learning rate decay: big steps early, tiny steps at the end.
- **Mixed precision** on NVIDIA GPUs: roughly twice as fast and half the memory.
- **Gradient clipping** at 1.0 so one weird batch cannot blow up the weights.
- **Early stopping**: if validation Dice has not improved in 8 epochs the model is starting to memorize, so stop.
- **Checkpoint every epoch** (`last.pt`) with optimizer and scheduler state. Colab disconnects, and `--resume` continues exactly where it stopped.
- **Fixed seed** so the split and the initial weights are the same every run.

## 10. Metrics

- **Dice**: overlap, 0 to 1. The main number.
- **HD95**: distance between the two outlines in mm, 95th percentile so one stray voxel does not dominate. Dice can look fine while the prediction has a chunk floating far from the tumor. HD95 catches that. I implemented it with distance transforms from scipy and tested it against a cube shifted by a known number of voxels.
- **Sensitivity / specificity**: of the real tumor, how much was found, and of the healthy tissue, how much was left alone. Specificity is always near 1 here because there is so much healthy tissue, so sensitivity is the more interesting one.

Edge cases follow the BraTS convention: if a region is absent and the model predicts none, Dice is 1 and HD95 is 0. If only one of them is empty, Dice is 0 and HD95 gets a fixed penalty of 373.13 mm. This matters a lot for ET, which is missing in some patients, and it is why I report the median next to the mean.

## 11. Modality ablation and Grad-CAM

Grad-CAM gives a heat map of where the network was looking. It is nice to look at, but it is coarse and it cannot tell me which of the four input scans mattered.

The ablation answers that directly: set one scan to zero, re-run, measure the Dice drop. Because of the normalization, zero is just "average brain", so a blanked scan carries no information. I trust this experiment more than the heat maps.

## 12. Testing

`tests/test_units.py` checks the small pieces against cases where I know the right answer by hand. `tests/test_pipeline.py` generates fake data and runs preprocess, train, evaluate and predict end to end. GitHub Actions runs both on every push.

The fake data comes from `scripts/make_synthetic_data.py`. It is only there to prove the code runs. Scores on it mean nothing.

## What I would do next

- A 3D model (or 2.5D: feed the neighbouring slices in as extra channels) to get context across slices
- Add resection cavity as a fourth output for the 2024 data
- Lesion-wise metrics to match the 2024 leaderboard
- Remove tiny isolated predicted blobs (connected component filtering), which usually helps ET
- Proper cross validation instead of a single split
