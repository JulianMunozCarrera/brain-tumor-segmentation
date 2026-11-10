"""Score the trained model on the test patients.

Run from the repo root:
    python -m src.evaluate
    python -m src.evaluate --split val

The model predicts slice by slice, but here I stack the slices back into the full 3D
brain and score each patient as a whole, the same way BraTS does. The test patients
were never used for training or for picking the best model.
"""

import argparse
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.dataset import get_splits, read_index
from src.labels import REGION_FULL_NAMES, REGIONS, labels_to_regions
from src.metrics import all_metrics
from src.predict import load_model, predict_volume, probs_to_regions
from src.utils import get_device


def load_processed_case(processed_dir, case):
    image = np.load(os.path.join(processed_dir, case + ".img.npy")).astype(np.float32)
    seg = np.load(os.path.join(processed_dir, case + ".seg.npy"))
    return image, seg


def evaluate_cases(model, processed_dir, cases, device, drop_channel=None):
    """Score every case. drop_channel blanks out one MRI scan (used by ablation.py)."""
    rows = []
    for case in tqdm(cases, desc="evaluating"):
        image, seg = load_processed_case(processed_dir, case)
        if drop_channel is not None:
            image[:, drop_channel] = 0
        pred = probs_to_regions(predict_volume(model, image, device))
        truth = labels_to_regions(seg)
        for i, region in enumerate(REGIONS):
            rows.append({"case": case, "region": region, **all_metrics(pred[i], truth[i])})
    return pd.DataFrame(rows)


def summarize(scores):
    """Per-case scores -> one markdown table with the mean and spread for each region."""
    lines = ["| Tumor Region | Dice (mean ± std) | Dice (median) | HD95 mm (mean) | HD95 mm (median) | Sensitivity | Specificity |",
             "|---|---|---|---|---|---|---|"]
    for region in REGIONS:
        s = scores[scores["region"] == region]
        lines.append(
            f"| {REGION_FULL_NAMES[region]} | {s['dice'].mean():.3f} ± {s['dice'].std(ddof=0):.3f} | "
            f"{s['dice'].median():.3f} | {s['hd95'].mean():.1f} | {s['hd95'].median():.1f} | "
            f"{s['sensitivity'].mean():.3f} | {s['specificity'].mean():.4f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Evaluate on held-out patients")
    parser.add_argument("--checkpoint", default="results/models/best.pt")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--out_dir", help="where to save the tables (default: next to the models)")
    args = parser.parse_args()

    device = get_device()
    model, cfg = load_model(args.checkpoint, device)
    processed_dir = cfg["data"]["processed_dir"]
    cases = get_splits(processed_dir, read_index(processed_dir), cfg)[args.split]

    scores = evaluate_cases(model, processed_dir, cases, device)

    out_dir = args.out_dir or os.path.dirname(os.path.dirname(args.checkpoint))
    os.makedirs(out_dir, exist_ok=True)
    scores.to_csv(os.path.join(out_dir, f"metrics_{args.split}_per_case.csv"), index=False)

    table = summarize(scores)
    header = f"{len(cases)} {args.split} cases, model: {cfg['model']['name']}"
    with open(os.path.join(out_dir, f"metrics_{args.split}.md"), "w") as f:
        f.write(header + "\n\n" + table + "\n")

    print("\n" + header + "\n")
    print(table)
    print(f"\nsaved to {out_dir}/metrics_{args.split}.md")


if __name__ == "__main__":
    main()
