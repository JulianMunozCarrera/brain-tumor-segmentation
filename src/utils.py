"""Small helpers that the other files share."""

import os
import random

import numpy as np
import torch
import yaml


def load_config(path="configs/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed):
    # same seed = same random numbers = I can repeat a run
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    # NVIDIA GPU if there is one (Colab), then the Mac GPU, then plain CPU
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def results_paths(cfg):
    """Make the results folders and return where things go."""
    root = cfg["paths"]["results_dir"]
    paths = {
        "models": os.path.join(root, "models"),
        "logs": os.path.join(root, "logs"),
        "figures": os.path.join(root, "figures"),
    }
    for folder in paths.values():
        os.makedirs(folder, exist_ok=True)
    return paths


def load_checkpoint(path, device):
    # weights_only=True means torch only loads numbers, never runs code from the file
    return torch.load(path, map_location=device, weights_only=True)
