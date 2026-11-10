"""What the label numbers mean, and how I turn them into the 3 regions the model predicts.

After preprocessing every label file uses the same numbers:
    0 = healthy brain / background
    1 = tumor core that does not enhance (dead tissue, cysts)
    2 = swelling around the tumor (bright on FLAIR)
    3 = enhancing tumor (lights up after contrast is injected)
    4 = resection cavity (hole left by surgery, only in the 2024 data, ignored for now)

The model does not predict those numbers directly. It answers 3 yes/no questions per pixel,
because these are the regions BraTS scores and the ones a surgeon thinks in:
    WT (whole tumor)     = 1 + 2 + 3   everything abnormal
    TC (tumor core)      = 1 + 3       the solid part you would try to remove
    ET (enhancing tumor) = 3           the most active part
"""

import numpy as np

REGIONS = ["WT", "TC", "ET"]
REGION_LABELS = {"WT": [1, 2, 3], "TC": [1, 3], "ET": [3]}
REGION_FULL_NAMES = {"WT": "Whole Tumor", "TC": "Tumor Core", "ET": "Enhancing Tumor"}


def labels_to_regions(seg):
    """label map (H, W) or (D, H, W)  ->  3 yes/no masks stacked on a new first axis."""
    masks = [np.isin(seg, REGION_LABELS[name]) for name in REGIONS]
    return np.stack(masks).astype(np.float32)


def fix_hierarchy(regions):
    """ET sits inside TC and TC sits inside WT, so make the predictions respect that."""
    wt, tc, et = regions[0].astype(bool), regions[1].astype(bool), regions[2].astype(bool)
    tc = tc | et
    wt = wt | tc
    return np.stack([wt, tc, et])


def regions_to_labels(regions):
    """3 yes/no masks -> one label map. Later lines overwrite earlier ones on purpose."""
    wt, tc, et = regions[0].astype(bool), regions[1].astype(bool), regions[2].astype(bool)
    seg = np.zeros(wt.shape, dtype=np.uint8)
    seg[wt] = 2   # start by calling the whole tumor "swelling"
    seg[tc] = 1   # the core part becomes "core"
    seg[et] = 3   # and the enhancing part becomes "enhancing"
    return seg
