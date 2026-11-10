"""Data augmentation: slightly change each training slice so the model sees more variety.

There are only so many patients, so I fake a bit of extra variety. Every change has to be
something that could really happen: a head tilted in the scanner, a slightly bigger brain,
a scanner that makes images a bit brighter. The mask always gets the exact same move as the
image, otherwise the labels would no longer line up with the tumor.
"""

import math
import random

import torch
import torch.nn.functional as F


class Augment:
    def __init__(self, flip=True, rotate_degrees=15, scale=0.1, intensity=0.1, noise_std=0.05):
        self.flip = flip
        self.rotate_degrees = rotate_degrees
        self.scale = scale
        self.intensity = intensity
        self.noise_std = noise_std

    def __call__(self, image, mask):
        # mirror the slice. brains are close to symmetric so a flipped brain still looks real
        if self.flip:
            for axis in (1, 2):
                if random.random() < 0.5:
                    image, mask = image.flip(axis), mask.flip(axis)

        # small rotation and zoom, half of the time
        if (self.rotate_degrees or self.scale) and random.random() < 0.5:
            image, mask = self._rotate_and_zoom(image, mask)

        brain = image != 0   # only touch brain pixels so the background stays exactly 0

        # each scan gets a little brighter or darker, on its own
        if self.intensity:
            gain = 1 + (torch.rand(image.shape[0], 1, 1) * 2 - 1) * self.intensity
            shift = (torch.rand(image.shape[0], 1, 1) * 2 - 1) * self.intensity
            image = torch.where(brain, image * gain + shift, image)

        # a bit of grain, sometimes
        if self.noise_std and random.random() < 0.2:
            image = torch.where(brain, image + torch.randn_like(image) * self.noise_std, image)

        return image, mask

    def _rotate_and_zoom(self, image, mask):
        angle = math.radians(random.uniform(-self.rotate_degrees, self.rotate_degrees))
        zoom = random.uniform(1 - self.scale, 1 + self.scale)
        cos, sin = math.cos(angle) / zoom, math.sin(angle) / zoom
        theta = torch.tensor([[cos, -sin, 0.0], [sin, cos, 0.0]]).unsqueeze(0)

        grid = F.affine_grid(theta, [1, *image.shape], align_corners=False)
        # smooth blending for the image, but "nearest" for the mask so it stays 0s and 1s
        image = F.grid_sample(image[None], grid, mode="bilinear", align_corners=False)[0]
        mask = F.grid_sample(mask[None], grid, mode="nearest", align_corners=False)[0]
        return image, mask
