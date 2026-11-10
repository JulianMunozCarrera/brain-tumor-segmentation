"""Turn the raw BraTS folders into small numpy files that load fast.

Reading four big .nii.gz files every time the model wants one slice is way too slow,
so I do the slow work once here and training just reads the results.

Run from the repo root:
    python -m src.preprocess
    python -m src.preprocess --max_cases 300     (smaller, good for a first run on Colab)
"""

import argparse
import csv
import os
import re
from multiprocessing import Pool

import nibabel as nib
import numpy as np
from tqdm import tqdm

from src.utils import load_config

# BraTS renamed its files in 2023, so I accept both styles.
# The channel order is always the same: T1, T1 with contrast, T2, FLAIR.
NEW_NAMES = ["t1n", "t1c", "t2w", "t2f"]      # 2023 and 2024
OLD_NAMES = ["t1", "t1ce", "t2", "flair"]     # 2021 and older
MODALITIES = ["T1", "T1c", "T2", "FLAIR"]


def find_cases(raw_dir):
    """Every folder that has scan files in it counts as one case."""
    cases = []
    for folder, _, files in os.walk(raw_dir):
        if any(f.endswith((".nii", ".nii.gz")) for f in files):
            cases.append(folder)
    return sorted(cases)


def find_case_files(case_dir):
    """Find the 4 scans in a case folder, plus the label file if it has one."""
    files = sorted(f for f in os.listdir(case_dir) if f.endswith((".nii", ".nii.gz")))

    def pick(suffix):
        for f in files:
            stem = f.replace(".nii.gz", "").replace(".nii", "")
            if stem.endswith("-" + suffix) or stem.endswith("_" + suffix):
                return os.path.join(case_dir, f)
        return None

    for style, names in (("new", NEW_NAMES), ("old", OLD_NAMES)):
        scans = [pick(name) for name in names]
        if all(scans):
            return scans, pick("seg"), style
    raise FileNotFoundError(f"could not find the 4 MRI scans in {case_dir}")


def patient_id(case_name):
    """BraTS-GLI-00005-100 and BraTS-GLI-00005-101 are the same person scanned twice."""
    match = re.match(r"^(.*-\d{5})-\d{3}$", case_name)
    return match.group(1) if match else case_name


def normalize(volume):
    """Give the brain voxels mean 0 and spread 1. Background stays exactly 0.

    MRI numbers have no fixed unit, the same tissue can be 500 on one scanner and
    1500 on another, so every scan gets put on the same scale.
    """
    out = np.zeros(volume.shape, dtype=np.float32)
    brain = volume > 0
    if brain.any():
        values = volume[brain]
        out[brain] = (values - values.mean()) / (values.std() + 1e-8)
        out = np.clip(out, -5, 5)   # a few crazy bright voxels should not dominate
    return out


def _window_start(inside, size):
    # centre a window of `size` on the brain, without going off the edge of the image
    idx = np.where(inside)[0]
    centre = (idx[0] + idx[-1] + 1) // 2
    return int(np.clip(centre - size // 2, 0, max(len(inside) - size, 0)))


def brain_box(brain, size):
    """Where to cut: a size x size window around the brain, and the slices that contain brain."""
    in_x = brain.any(axis=(1, 2))
    in_y = brain.any(axis=(0, 2))
    in_z = np.where(brain.any(axis=(0, 1)))[0]
    return _window_start(in_x, size), _window_start(in_y, size), int(in_z[0]), int(in_z[-1]) + 1


def crop(volume, box, size):
    """Cut the window out, and pad with zeros if the image was smaller than the window."""
    x0, y0, z0, z1 = box
    out = volume[x0:x0 + size, y0:y0 + size, z0:z1]
    pad_x, pad_y = size - out.shape[0], size - out.shape[1]
    if pad_x or pad_y:
        out = np.pad(out, ((0, pad_x), (0, pad_y), (0, 0)))
    return out


def load_case(case_dir, size):
    """Load one case and get it ready for the model.

    Returns
        image : (slices, 4, size, size)  the 4 scans, normalized and cropped
        seg   : (slices, size, size)     the expert labels, or None if the case has none
        info  : what I need to paste a prediction back into the original scan
    """
    scans, seg_path, style = find_case_files(case_dir)
    first = nib.load(scans[0])
    volumes = [np.asarray(nib.load(p).dataobj, dtype=np.float32) for p in scans]

    brain = np.any([v > 0 for v in volumes], axis=0)
    if not brain.any():
        raise ValueError(f"{case_dir} looks empty")
    box = brain_box(brain, size)

    image = np.stack([crop(normalize(v), box, size) for v in volumes])   # (4, x, y, z)
    image = image.transpose(3, 0, 1, 2)                                  # (z, 4, x, y)

    seg = None
    if seg_path:
        seg = np.asarray(nib.load(seg_path).dataobj).round().astype(np.uint8)
        if style == "old":
            seg[seg == 4] = 3    # old data called the enhancing tumor 4, new data calls it 3
        seg = crop(seg, box, size).transpose(2, 0, 1)                    # (z, x, y)

    # did the window cut off any brain? (should basically never happen at 192)
    kept = crop(brain, box, size).sum()
    info = {
        "box": box,
        "shape": brain.shape,
        "affine": first.affine,
        "brain_cut_off": bool(kept < brain.sum()),
    }
    return image, seg, info


def _process_one(job):
    """Preprocess one case and return its rows for the index file."""
    case_dir, out_dir, size, overwrite = job
    name = os.path.basename(case_dir.rstrip("/"))
    img_path = os.path.join(out_dir, name + ".img.npy")
    seg_path = os.path.join(out_dir, name + ".seg.npy")

    cut_off = False
    if os.path.exists(img_path) and os.path.exists(seg_path) and not overwrite:
        seg = np.load(seg_path)          # already done, just rebuild the index rows
    else:
        try:
            image, seg, info = load_case(case_dir, size)
        except (FileNotFoundError, ValueError) as error:
            return name, None, str(error)
        if seg is None:
            return name, None, "no label file, skipped"
        cut_off = info["brain_cut_off"]
        # float16 halves the disk space and the model cannot tell the difference
        np.save(img_path, image.astype(np.float16))
        np.save(seg_path, seg)

    tumor = np.isin(seg, [1, 2, 3]).sum(axis=(1, 2))
    rows = [(name, patient_id(name), i, int(tumor[i])) for i in range(len(seg))]
    return name, rows, "brain cut off by the crop" if cut_off else None


def main():
    parser = argparse.ArgumentParser(description="Preprocess raw BraTS cases")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--raw_dir")
    parser.add_argument("--out_dir")
    parser.add_argument("--max_cases", type=int, help="only do the first N cases")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)["data"]
    raw_dir = args.raw_dir or cfg["raw_dir"]
    out_dir = args.out_dir or cfg["processed_dir"]
    os.makedirs(out_dir, exist_ok=True)

    cases = find_cases(raw_dir)
    if args.max_cases:
        cases = cases[:args.max_cases]
    if not cases:
        raise SystemExit(f"No .nii.gz files found under {raw_dir}. Put the BraTS folders there first.")
    print(f"Found {len(cases)} cases in {raw_dir}")

    jobs = [(c, out_dir, cfg["crop_size"], args.overwrite) for c in cases]
    all_rows, problems = [], []
    with Pool(args.workers) as pool:
        for name, rows, note in tqdm(pool.imap_unordered(_process_one, jobs), total=len(jobs)):
            if rows:
                all_rows.extend(rows)
            if note:
                problems.append(f"{name}: {note}")

    # the index is a list of every slice, so the dataset knows what exists without opening files
    all_rows.sort()
    with open(os.path.join(out_dir, "index.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "patient", "slice", "tumor_px"])
        writer.writerows(all_rows)

    n_cases = len({r[0] for r in all_rows})
    n_patients = len({r[1] for r in all_rows})
    with_tumor = sum(r[3] > 0 for r in all_rows)
    print(f"Saved {n_cases} cases from {n_patients} patients to {out_dir}")
    print(f"{len(all_rows)} slices in total, {with_tumor} of them contain tumor")
    for line in problems:
        print("  note:", line)


if __name__ == "__main__":
    main()
