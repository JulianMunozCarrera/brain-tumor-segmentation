"""The PyTorch Dataset. It hands the model one MRI slice and its tumor masks at a time."""

import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.labels import labels_to_regions
from src.transforms import Augment


def read_index(processed_dir):
    path = os.path.join(processed_dir, "index.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing. Run `python -m src.preprocess` first.")
    return pd.read_csv(path)


def split_cases(index, val_fraction, test_fraction, seed):
    """Split into train / val / test BY PATIENT, not by slice.

    Two slices next to each other in the same brain look almost the same. If one went to
    training and the other to testing, the model would basically have seen the test answers
    and the score would be fake. Same story for one patient scanned on two different days.
    So a patient goes into exactly one group, with all of their scans.
    """
    patients = sorted(index["patient"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)

    n_test = max(1, round(len(patients) * test_fraction)) if test_fraction > 0 else 0
    n_val = max(1, round(len(patients) * val_fraction)) if val_fraction > 0 else 0
    groups = {
        "test": patients[:n_test],
        "val": patients[n_test:n_test + n_val],
        "train": patients[n_test + n_val:],
    }

    cases_of = index.drop_duplicates("case").groupby("patient")["case"].apply(list)
    return {name: sorted(c for p in group for c in cases_of[p]) for name, group in groups.items()}


def get_splits(processed_dir, index, cfg):
    """Load the saved split so training and evaluation always agree on who is in the test set."""
    path = os.path.join(processed_dir, "splits.json")
    all_cases = set(index["case"].unique())

    if os.path.exists(path):
        with open(path) as f:
            splits = json.load(f)
        if set(sum(splits.values(), [])) == all_cases:
            return splits
        print("The processed data changed since the last split, making a new one. "
              "Retrain before trusting test scores from an older checkpoint.")

    splits = split_cases(index, cfg["data"]["val_fraction"], cfg["data"]["test_fraction"],
                         cfg["training"]["seed"])
    with open(path, "w") as f:
        json.dump(splits, f, indent=1)
    return splits


class BraTSSlices(Dataset):
    """One item = one 2D slice: 4 MRI channels in, 3 tumor masks out."""

    def __init__(self, processed_dir, index, cases, transform=None, keep_empty_fraction=1.0, seed=0):
        self.processed_dir = processed_dir
        self.transform = transform

        rows = index[index["case"].isin(cases)]

        # Most slices have no tumor at all. Showing the model all of them mostly teaches it
        # to say "nothing here", so for training I throw most of the empty ones away.
        if keep_empty_fraction < 1.0:
            rng = np.random.default_rng(seed)
            has_tumor = rows["tumor_px"].to_numpy() > 0
            lucky = rng.random(len(rows)) < keep_empty_fraction
            rows = rows[has_tumor | lucky]

        self.samples = list(zip(rows["case"], rows["slice"]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        case, s = self.samples[i]

        # mmap_mode="r" reads just this one slice from disk instead of the whole brain
        image = np.load(os.path.join(self.processed_dir, case + ".img.npy"), mmap_mode="r")[s]
        seg = np.load(os.path.join(self.processed_dir, case + ".seg.npy"), mmap_mode="r")[s]

        image = torch.from_numpy(np.array(image, dtype=np.float32))    # (4, H, W)
        mask = torch.from_numpy(labels_to_regions(np.array(seg)))      # (3, H, W)

        if self.transform:
            image, mask = self.transform(image, mask)
        return image, mask


def make_loaders(cfg):
    """Build the training and validation loaders from the config."""
    data, train_cfg = cfg["data"], cfg["training"]
    index = read_index(data["processed_dir"])
    splits = get_splits(data["processed_dir"], index, cfg)

    train_set = BraTSSlices(data["processed_dir"], index, splits["train"],
                            transform=Augment(**cfg["augmentation"]),
                            keep_empty_fraction=data["keep_empty_fraction"],
                            seed=train_cfg["seed"])
    val_set = BraTSSlices(data["processed_dir"], index, splits["val"])

    workers = data["num_workers"]
    shared = dict(batch_size=train_cfg["batch_size"], num_workers=workers,
                  pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)
    # shuffle the training slices every epoch, and drop the last half-full batch
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **shared)
    val_loader = DataLoader(val_set, shuffle=False, **shared)

    print(f"patients/cases  train: {len(splits['train'])} cases, "
          f"val: {len(splits['val'])}, test: {len(splits['test'])}")
    print(f"slices          train: {len(train_set)}, val: {len(val_set)}")
    return train_loader, val_loader, splits
