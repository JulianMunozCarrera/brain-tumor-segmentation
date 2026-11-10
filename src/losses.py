"""Loss functions. The loss is one number that says how wrong the model is right now.

Why not just count wrong pixels? Tumor is a tiny part of the image. A model that answers
"no tumor" for every single pixel would be about 98% correct and completely useless.
So I use two losses that do not fall for that, and add them together.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """1 minus the Dice overlap between the predicted mask and the real one.

    Dice = 2 * overlap / (size of prediction + size of truth)
    1 means a perfect match, 0 means no overlap. The background does not enter the
    formula at all, so the "just say no tumor" trick scores terribly.
    """

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth   # stops a divide by zero when a region is missing

    def forward(self, logits, target):
        probs = torch.sigmoid(logits)
        # add up over the whole batch, one total per region. Doing it per slice goes
        # wrong on slices with no tumor, where even one stray pixel gives a Dice of 0.
        dims = (0, 2, 3)
        overlap = (probs * target).sum(dims)
        total = probs.sum(dims) + target.sum(dims)
        dice = (2 * overlap + self.smooth) / (total + self.smooth)
        return 1 - dice.mean()


class FocalLoss(nn.Module):
    """Cross entropy that cares less about the pixels the model already gets right.

    Most pixels are easy (obvious background). Focal loss shrinks their share so the
    hard pixels on the tumor edge do the teaching. gamma sets how strongly, and
    gamma = 0 is ordinary cross entropy.
    """

    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p_correct = torch.exp(-bce)   # how much probability went to the right answer
        return ((1 - p_correct) ** self.gamma * bce).mean()


class DiceFocalLoss(nn.Module):
    """Dice looks at the whole shape, focal looks at single pixels. I use both."""

    def __init__(self, dice_weight=0.5, focal_weight=0.5, focal_gamma=2.0):
        super().__init__()
        self.dice = DiceLoss()
        self.focal = FocalLoss(focal_gamma)
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, logits, target):
        # .float() matters with mixed precision. Summing a whole batch of pixels
        # overflows 16 bit numbers and the loss turns into inf.
        logits = logits.float()
        return self.dice_weight * self.dice(logits, target) + self.focal_weight * self.focal(logits, target)
