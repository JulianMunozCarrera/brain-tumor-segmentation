"""Use a trained model on one brain and save the tumor map as a .nii.gz file.

Run from the repo root:
    python -m src.predict --case data/raw/BraTS-GLI-00005-100 --out prediction.nii.gz

The output lines up with the original scans, so it can be opened on top of them in
a viewer like ITK-SNAP or 3D Slicer. Labels: 1 = core, 2 = swelling, 3 = enhancing.
"""

import argparse

import nibabel as nib
import numpy as np
import torch

from src.labels import fix_hierarchy, regions_to_labels
from src.model import build_model
from src.preprocess import load_case
from src.utils import get_device, load_checkpoint


def load_model(checkpoint_path, device):
    """Rebuild the model from a checkpoint. The config is stored inside the file."""
    ckpt = load_checkpoint(checkpoint_path, device)
    cfg = ckpt["config"]
    model = build_model(cfg["model"], pretrained=False)   # the weights come from the checkpoint
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, cfg


@torch.no_grad()
def predict_volume(model, image, device, batch_size=32, flip_average=True):
    """Run the model on every slice of one brain.

    image: (slices, 4, H, W) numpy array
    returns the probability of each region for every voxel, shape (3, slices, H, W)
    """
    probs = []
    for start in range(0, len(image), batch_size):
        batch = torch.from_numpy(np.asarray(image[start:start + batch_size], dtype=np.float32)).to(device)
        p = torch.sigmoid(model(batch))
        if flip_average:
            # also predict on the mirror image, flip the answer back, and average the two.
            # two opinions are a little better than one.
            p_mirror = torch.sigmoid(model(batch.flip(3))).flip(3)
            p = (p + p_mirror) / 2
        probs.append(p.cpu().numpy())
    return np.concatenate(probs).transpose(1, 0, 2, 3)


def probs_to_regions(probs, threshold=0.5):
    """Probability above 0.5 = yes. Then make sure ET is inside TC and TC is inside WT."""
    return fix_hierarchy(probs > threshold)


def paste_back(seg_crop, info):
    """Put the cropped prediction back where it belongs in the full size scan."""
    x0, y0, z0, z1 = info["box"]
    full = np.zeros(info["shape"], dtype=np.uint8)
    seg_crop = seg_crop.transpose(1, 2, 0)                       # (z, x, y) -> (x, y, z)
    size_x = min(seg_crop.shape[0], full.shape[0] - x0)          # drop any zero padding
    size_y = min(seg_crop.shape[1], full.shape[1] - y0)
    full[x0:x0 + size_x, y0:y0 + size_y, z0:z1] = seg_crop[:size_x, :size_y]
    return full


def predict_case(model, cfg, case_dir, device):
    image, _, info = load_case(case_dir, cfg["data"]["crop_size"])
    regions = probs_to_regions(predict_volume(model, image, device))
    return paste_back(regions_to_labels(regions), info), info


def main():
    parser = argparse.ArgumentParser(description="Segment one case")
    parser.add_argument("--checkpoint", default="results/models/best.pt")
    parser.add_argument("--case", required=True, help="folder with the 4 scans of one case")
    parser.add_argument("--out", default="prediction.nii.gz")
    args = parser.parse_args()

    device = get_device()
    model, cfg = load_model(args.checkpoint, device)
    seg, info = predict_case(model, cfg, args.case, device)

    nib.save(nib.Nifti1Image(seg, info["affine"]), args.out)
    print(f"saved {args.out}")
    for label, name in [(1, "core"), (2, "swelling"), (3, "enhancing")]:
        # one voxel is 1 mm x 1 mm x 1 mm, so 1000 voxels = 1 mL
        print(f"  {name:10s} {np.sum(seg == label) / 1000:.1f} mL")


if __name__ == "__main__":
    main()
