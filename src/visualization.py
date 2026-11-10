"""Pictures: training curves, prediction next to the expert labels, and Grad-CAM.

Run from the repo root:
    python -m src.visualization                       (curves + a few test cases)
    python -m src.visualization --case BraTS-GLI-00005-100
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")   # draw straight to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from src.dataset import get_splits, read_index
from src.evaluate import load_processed_case
from src.labels import REGIONS, labels_to_regions, regions_to_labels
from src.metrics import dice_score
from src.predict import load_model, predict_volume, probs_to_regions
from src.preprocess import MODALITIES
from src.utils import get_device

# one colour per label: 1 core = blue, 2 swelling = green, 3 enhancing = red, 4 cavity = grey
LABEL_COLORS = ["#377eb8", "#4daf4a", "#e41a1c", "#999999"]
LABEL_NAMES = ["core", "swelling", "enhancing"]


def _show(ax, slice_2d, title=None):
    # rot90 so the brain shows up the way people normally look at axial slices
    ax.imshow(np.rot90(slice_2d), cmap="gray")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=11)


def _overlay(ax, background, labels, title):
    _show(ax, background, title)
    shown = np.ma.masked_equal(np.rot90(labels), 0)     # hide label 0 so the brain shows through
    ax.imshow(shown, cmap=ListedColormap(LABEL_COLORS), vmin=1, vmax=4, alpha=0.6, interpolation="nearest")


def plot_training_curves(log_path, out_path):
    log = pd.read_csv(log_path)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))

    left.plot(log["epoch"], log["train_loss"], label="train")
    left.plot(log["epoch"], log["val_loss"], label="validation")
    left.set_xlabel("epoch")
    left.set_ylabel("loss")
    left.set_title("Loss (lower is better)")
    left.legend()

    for region, color in zip(REGIONS, ["#4daf4a", "#377eb8", "#e41a1c"]):
        right.plot(log["epoch"], log[f"dice_{region}"], label=region, color=color)
    right.plot(log["epoch"], log["dice_mean"], label="mean", color="black", linestyle="--")
    right.set_xlabel("epoch")
    right.set_ylabel("validation Dice")
    right.set_title("Dice (higher is better)")
    right.legend()

    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_prediction(image, seg, pred_regions, case, out_path):
    """4 scans, then the expert labels, then what the model drew, for the slice with the most tumor."""
    truth_regions = labels_to_regions(seg)
    s = int(np.argmax(truth_regions[0].sum(axis=(1, 2))))
    pred_labels = regions_to_labels(pred_regions)

    fig, axes = plt.subplots(1, 6, figsize=(19, 3.7))
    for i, name in enumerate(MODALITIES):
        _show(axes[i], image[s, i], name)
    _overlay(axes[4], image[s, 1], np.where(seg[s] > 3, 0, seg[s]), "expert labels")
    _overlay(axes[5], image[s, 1], pred_labels[s], "model prediction")

    dice = [dice_score(pred_regions[i], truth_regions[i]) for i in range(3)]
    fig.suptitle(f"{case}, slice {s}    3D Dice  " +
                 "  ".join(f"{r} {d:.2f}" for r, d in zip(REGIONS, dice)), fontsize=12)
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(LABEL_COLORS, LABEL_NAMES)],
               loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def grad_cam(model, image, region, device):
    """Heat map of where the model was "looking" when it marked one region.

    image: (4, H, W) numpy array for one slice. region: 0 = WT, 1 = TC, 2 = ET.

    How it works: take the feature maps from the middle of the network, check how much
    each one pushes the score for this region up (that is the gradient), and add the
    maps together weighted by that. Bright = this area made the model say "tumor".
    """
    saved = {}
    hook = model.cam_layer.register_forward_hook(lambda module, inp, out: saved.update(maps=out))

    x = torch.from_numpy(np.asarray(image, dtype=np.float32))[None].to(device)
    model.zero_grad()
    logits = model(x)[0, region]
    hook.remove()

    # the score to explain = total evidence inside the area the model marked as this region
    marked = logits > 0
    score = logits[marked].sum() if marked.any() else logits.sum()
    grads = torch.autograd.grad(score, saved["maps"])[0]

    weights = grads.mean(dim=(2, 3), keepdim=True)              # importance of each feature map
    cam = torch.relu((weights * saved["maps"]).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().cpu().numpy()
    return cam / (cam.max() + 1e-8)


def plot_grad_cam(model, image, seg, case, out_path, device):
    s = int(np.argmax(np.isin(seg, [1, 2, 3]).sum(axis=(1, 2))))
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.7))
    _show(axes[0], image[s, 3], "FLAIR")
    for region, name in enumerate(REGIONS):
        cam = grad_cam(model, image[s], region, device)
        _show(axes[region + 1], image[s, 3], f"Grad-CAM for {name}")
        axes[region + 1].imshow(np.rot90(cam), cmap="jet", alpha=0.45)
    fig.suptitle(f"{case}, slice {s}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Make the figures")
    parser.add_argument("--checkpoint", default="results/models/best.pt")
    parser.add_argument("--case", help="case name to draw (default: the first few test cases)")
    parser.add_argument("--n_cases", type=int, default=3)
    args = parser.parse_args()

    device = get_device()
    model, cfg = load_model(args.checkpoint, device)
    results_dir = os.path.dirname(os.path.dirname(args.checkpoint))
    fig_dir = os.path.join(results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    log_path = os.path.join(results_dir, "logs", "train_log.csv")
    if os.path.exists(log_path):
        plot_training_curves(log_path, os.path.join(fig_dir, "training_curves.png"))
        print("saved training_curves.png")

    processed_dir = cfg["data"]["processed_dir"]
    if args.case:
        cases = [args.case]
    else:
        cases = get_splits(processed_dir, read_index(processed_dir), cfg)["test"][:args.n_cases]

    for case in cases:
        image, seg = load_processed_case(processed_dir, case)
        pred = probs_to_regions(predict_volume(model, image, device))
        plot_prediction(image, seg, pred, case, os.path.join(fig_dir, f"{case}_prediction.png"))
        plot_grad_cam(model, image, seg, case, os.path.join(fig_dir, f"{case}_gradcam.png"), device)
        print(f"saved {case}_prediction.png and {case}_gradcam.png")
    print(f"figures are in {fig_dir}")


if __name__ == "__main__":
    main()
