"""Which MRI scan does the model actually need for which tumor region?

Run from the repo root:
    python -m src.ablation

The experiment is simple: blank out one of the 4 scans, run the model again, and see
how far the Dice score falls. A big fall means the model was leaning on that scan.

Radiologists already know what to expect, which makes this a good sanity check:
    enhancing tumor is defined by T1 with contrast, so hiding T1c should hurt ET the most
    swelling is brightest on FLAIR, so hiding FLAIR should hurt WT the most
If the model agrees, it probably learned real radiology and not some shortcut.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dataset import get_splits, read_index
from src.evaluate import evaluate_cases
from src.labels import REGIONS
from src.predict import load_model
from src.preprocess import MODALITIES
from src.utils import get_device


def main():
    parser = argparse.ArgumentParser(description="Blank out one MRI scan at a time")
    parser.add_argument("--checkpoint", default="results/models/best.pt")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--max_cases", type=int, help="use fewer cases to go faster")
    parser.add_argument("--out_dir")
    args = parser.parse_args()

    device = get_device()
    model, cfg = load_model(args.checkpoint, device)
    processed_dir = cfg["data"]["processed_dir"]
    cases = get_splits(processed_dir, read_index(processed_dir), cfg)[args.split]
    if args.max_cases:
        cases = cases[:args.max_cases]

    # first with all 4 scans, then with each one hidden in turn
    table = {}
    for name, channel in [("all 4 scans", None)] + [(f"no {m}", i) for i, m in enumerate(MODALITIES)]:
        print(name)
        scores = evaluate_cases(model, processed_dir, cases, device, drop_channel=channel)
        table[name] = scores.groupby("region")["dice"].mean()[REGIONS]
    table = pd.DataFrame(table).T
    drop = table.iloc[0] - table.iloc[1:]     # how much Dice was lost each time

    out_dir = args.out_dir or os.path.dirname(os.path.dirname(args.checkpoint))
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    table.round(4).to_csv(os.path.join(out_dir, "modality_ablation.csv"))

    # bar chart: one group per hidden scan, one bar per region
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(MODALITIES))
    for i, (region, color) in enumerate(zip(REGIONS, ["#4daf4a", "#377eb8", "#e41a1c"])):
        ax.bar(x + (i - 1) * 0.25, drop[region], width=0.25, label=region, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels([f"hide {m}" for m in MODALITIES])
    ax.set_ylabel("Dice lost")
    ax.set_title(f"How much each MRI scan matters ({len(cases)} {args.split} cases)")
    ax.legend(title="region")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "modality_ablation.png"), dpi=150)

    print("\nmean Dice")
    print(table.round(3).to_string())
    print(f"\nsaved {out_dir}/modality_ablation.csv and {fig_dir}/modality_ablation.png")


if __name__ == "__main__":
    main()
