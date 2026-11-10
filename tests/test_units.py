"""Small checks for the pieces: labels, loss, metrics, models, and the patient split."""

import nibabel as nib
import numpy as np
import pandas as pd
import torch

from src.dataset import split_cases
from src.predict import paste_back
from src.labels import fix_hierarchy, labels_to_regions, regions_to_labels
from src.losses import DiceFocalLoss, DiceLoss
from src.metrics import HD95_PENALTY, dice_score, hd95, sensitivity
from src.model import ResNetUNet, UNet
from src.preprocess import load_case, normalize, patient_id
from src.transforms import Augment


def test_labels_round_trip():
    seg = np.array([[0, 1, 2], [3, 3, 0]])
    regions = labels_to_regions(seg)
    assert regions.shape == (3, 2, 3)
    assert regions[0].sum() == 4      # whole tumor = every non-zero label
    assert regions[1].sum() == 3      # core = labels 1 and 3
    assert regions[2].sum() == 2      # enhancing = label 3
    assert np.array_equal(regions_to_labels(regions), seg)


def test_resection_cavity_is_not_tumor():
    assert labels_to_regions(np.array([[4]])).sum() == 0


def test_fix_hierarchy():
    # enhancing predicted somewhere the core was not: the core should grow to include it
    regions = np.zeros((3, 1, 2), dtype=bool)
    regions[2, 0, 0] = True
    fixed = fix_hierarchy(regions)
    assert fixed[0, 0, 0] and fixed[1, 0, 0]


def test_dice_loss_good_vs_bad():
    target = torch.zeros(2, 3, 16, 16)
    target[:, :, 4:10, 4:10] = 1
    good = (target * 2 - 1) * 20      # very confident and right
    bad = -good                       # very confident and wrong
    assert DiceLoss()(good, target) < 0.01
    assert DiceLoss()(bad, target) > 0.9


def test_loss_has_gradient():
    logits = torch.zeros(2, 3, 16, 16, requires_grad=True)
    target = torch.zeros(2, 3, 16, 16)
    target[:, :, :8] = 1
    DiceFocalLoss()(logits, target).backward()
    assert logits.grad.abs().sum() > 0


def test_dice_score():
    a = np.zeros((8, 8, 8), bool)
    a[2:6, 2:6, 2:6] = True
    assert dice_score(a, a) == 1.0
    assert dice_score(a, ~a) == 0.0
    assert dice_score(np.zeros_like(a), np.zeros_like(a)) == 1.0


def test_hd95_shift():
    a = np.zeros((20, 20, 20), bool)
    b = np.zeros((20, 20, 20), bool)
    a[5:10, 5:10, 5:10] = True
    b[8:13, 5:10, 5:10] = True        # same cube moved 3 voxels
    assert hd95(a, a) == 0.0
    assert abs(hd95(a, b) - 3.0) < 1e-6
    assert hd95(a, np.zeros_like(a)) == HD95_PENALTY


def test_sensitivity():
    truth = np.zeros((4, 4), bool)
    truth[:2] = True
    pred = np.zeros((4, 4), bool)
    pred[:1] = True                   # found half of it
    assert sensitivity(pred, truth) == 0.5


def test_model_output_shapes():
    x = torch.randn(2, 4, 64, 64)
    assert UNet(base_channels=8)(x).shape == (2, 3, 64, 64)
    assert ResNetUNet(pretrained=False)(x).shape == (2, 3, 64, 64)


def test_normalize_keeps_background_zero():
    vol = np.zeros((10, 10, 10), np.float32)
    vol[2:8, 2:8, 2:8] = np.random.default_rng(0).uniform(100, 500, (6, 6, 6))
    out = normalize(vol)
    assert out[0, 0, 0] == 0
    assert abs(out[vol > 0].mean()) < 1e-3


def test_augment_keeps_mask_binary():
    image = torch.randn(4, 32, 32)
    mask = (torch.rand(3, 32, 32) > 0.5).float()
    for _ in range(10):
        new_image, new_mask = Augment()(image, mask)
        assert new_image.shape == image.shape
        assert set(new_mask.unique().tolist()) <= {0.0, 1.0}


def test_old_labels_and_paste_back(tmp_path):
    # an old style (2021) case: different file names, and enhancing tumor is label 4
    shape = (40, 70, 10)                         # one side smaller than the crop, one bigger
    brain = np.zeros(shape, bool)
    brain[5:35, 10:60, 2:8] = True
    seg = np.zeros(shape, np.uint8)
    seg[10:30, 20:50, 3:7] = 2
    seg[15:25, 30:40, 4:6] = 4
    case = tmp_path / "BraTS2021_00001"
    case.mkdir()
    for name in ["t1", "t1ce", "t2", "flair"]:
        scan = np.where(brain, 100.0, 0.0).astype(np.float32)
        nib.save(nib.Nifti1Image(scan, np.eye(4)), str(case / f"BraTS2021_00001_{name}.nii.gz"))
    nib.save(nib.Nifti1Image(seg, np.eye(4)), str(case / "BraTS2021_00001_seg.nii.gz"))

    image, cropped_seg, info = load_case(str(case), 48)
    assert image.shape == (6, 4, 48, 48)          # 6 slices contain brain
    assert set(np.unique(cropped_seg)) == {0, 2, 3}   # the 4 became a 3

    # cropping and then pasting back has to land in exactly the same place
    expected = np.where(seg == 4, 3, seg)
    assert np.array_equal(paste_back(cropped_seg, info), expected)


def test_patient_id():
    assert patient_id("BraTS-GLI-00005-100") == "BraTS-GLI-00005"
    assert patient_id("BraTS-GLI-00005-101") == "BraTS-GLI-00005"
    assert patient_id("BraTS2021_00005") == "BraTS2021_00005"


def test_split_keeps_patients_together():
    rows = []
    for p in range(20):
        for visit in range(2):
            for s in range(3):
                rows.append({"case": f"BraTS-GLI-{p:05d}-{100 + visit}", "patient": f"BraTS-GLI-{p:05d}",
                             "slice": s, "tumor_px": 5})
    splits = split_cases(pd.DataFrame(rows), 0.2, 0.2, seed=1)

    people = {name: {patient_id(c) for c in cases} for name, cases in splits.items()}
    assert not people["train"] & people["val"]
    assert not people["train"] & people["test"]
    assert not people["val"] & people["test"]
    assert sum(len(c) for c in splits.values()) == 40
