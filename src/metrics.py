"""How I score a prediction against the expert labels.

All of these take two yes/no arrays (prediction and truth) for one region of one brain.
    dice         how much the two shapes overlap (1 = identical)
    hd95         how far apart the two outlines are, in mm (0 = identical)
    sensitivity  of the real tumor, how much did I find
    specificity  of the healthy tissue, how much did I correctly leave alone
"""

import numpy as np
from scipy import ndimage

# BraTS gives this fixed penalty when one mask is empty and the other is not.
# It is the longest possible distance inside a 240 x 240 x 155 scan.
HD95_PENALTY = 373.13


def dice_score(pred, truth):
    pred, truth = pred.astype(bool), truth.astype(bool)
    total = pred.sum() + truth.sum()
    if total == 0:
        return 1.0    # nothing there and I predicted nothing, that is a perfect answer
    return float(2 * (pred & truth).sum() / total)


def _outline(mask):
    # the surface = the mask minus the mask with one layer peeled off
    return mask & ~ndimage.binary_erosion(mask)


def hd95(pred, truth, spacing=1.0):
    """95th percentile Hausdorff distance.

    For every point on one outline, measure the distance to the closest point on the
    other outline, both ways round. Then take the 95th percentile rather than the worst
    one, so a single stray pixel far away cannot wreck the score.
    """
    pred, truth = pred.astype(bool), truth.astype(bool)
    if not pred.any() and not truth.any():
        return 0.0
    if not pred.any() or not truth.any():
        return HD95_PENALTY

    # cut down to the box around both masks so this runs fast
    where = np.where(pred | truth)
    box = tuple(slice(max(a.min() - 1, 0), a.max() + 2) for a in where)
    pred, truth = pred[box], truth[box]

    pred_edge, truth_edge = _outline(pred), _outline(truth)
    # distance_transform_edt gives, for every voxel, the distance to the nearest outline voxel
    to_truth = ndimage.distance_transform_edt(~truth_edge, sampling=spacing)
    to_pred = ndimage.distance_transform_edt(~pred_edge, sampling=spacing)
    distances = np.concatenate([to_truth[pred_edge], to_pred[truth_edge]])
    return float(np.percentile(distances, 95))


def sensitivity(pred, truth):
    pred, truth = pred.astype(bool), truth.astype(bool)
    if not truth.any():
        return float("nan")    # no tumor to find, so the question makes no sense
    return float((pred & truth).sum() / truth.sum())


def specificity(pred, truth):
    pred, truth = pred.astype(bool), truth.astype(bool)
    healthy = ~truth
    if not healthy.any():
        return float("nan")
    return float((~pred & healthy).sum() / healthy.sum())


def all_metrics(pred, truth):
    return {
        "dice": dice_score(pred, truth),
        "hd95": hd95(pred, truth),
        "sensitivity": sensitivity(pred, truth),
        "specificity": specificity(pred, truth),
    }


class RunningDice:
    """Quick Dice for watching training. It pools every validation slice together.

    This is only a progress check. The real scores come from evaluate.py, which scores
    each patient's full 3D brain separately.
    """

    def __init__(self, n_regions=3):
        self.overlap = np.zeros(n_regions)
        self.total = np.zeros(n_regions)

    def update(self, logits, target):
        pred = (logits > 0).float()    # logit above 0 is the same as probability above 0.5
        self.overlap += (pred * target).sum(dim=(0, 2, 3)).cpu().numpy()
        self.total += (pred.sum(dim=(0, 2, 3)) + target.sum(dim=(0, 2, 3))).cpu().numpy()

    def result(self):
        return (2 * self.overlap + 1e-6) / (self.total + 1e-6)
