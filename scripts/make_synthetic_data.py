"""Make fake BraTS-style cases so the code can be tested without the real dataset.

Run from the repo root:
    python scripts/make_synthetic_data.py --out data/synthetic --n 12

The "brains" are just blobs with a fake tumor inside. They are NOT medical data and a
model trained on them is useless for real scans. They only exist so I can check that
every step of the pipeline runs (and so the tests can run on GitHub).

The fake tumor copies how the real scans behave:
    swelling is bright on FLAIR and T2
    the enhancing ring is bright only on T1 with contrast
    the dead core is dark on T1 with contrast
"""

import argparse
import os

import nibabel as nib
import numpy as np


def make_case(rng, size, slices):
    x, y, z = np.meshgrid(np.arange(size), np.arange(size), np.arange(slices), indexing="ij")
    centre = np.array([size / 2, size / 2, slices / 2])

    # the brain: an egg shape
    brain = (((x - centre[0]) / (size * 0.36)) ** 2 + ((y - centre[1]) / (size * 0.42)) ** 2
             + ((z - centre[2]) / (slices * 0.45)) ** 2) < 1

    # the tumor: three balls inside each other, somewhere off centre
    spot = centre + rng.uniform(-0.15, 0.15, 3) * [size, size, slices]
    dist = np.sqrt((x - spot[0]) ** 2 + (y - spot[1]) ** 2 + ((z - spot[2]) * size / slices / 1.5) ** 2)
    radius = rng.uniform(0.10, 0.16) * size

    seg = np.zeros(brain.shape, dtype=np.uint8)
    seg[(dist < radius) & brain] = 2             # swelling on the outside
    seg[(dist < radius * 0.6) & brain] = 3       # enhancing ring
    seg[(dist < radius * 0.3) & brain] = 1       # dead core in the middle

    # how bright each tissue is on each scan: [healthy, core, swelling, enhancing]
    brightness = {
        "t1n": [100, 60, 85, 95],
        "t1c": [100, 55, 85, 190],
        "t2w": [100, 170, 160, 130],
        "t2f": [100, 120, 185, 140],
    }
    scans = {}
    for name, levels in brightness.items():
        scan = np.take(np.array(levels, dtype=np.float32), seg)
        scan = scan * rng.uniform(0.7, 1.4) + rng.normal(0, 8, seg.shape)   # scanner differences + noise
        scans[name] = np.where(brain, np.clip(scan, 1, None), 0).astype(np.float32)
    return scans, seg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--n", type=int, default=12, help="number of fake patients")
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--slices", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    affine = np.eye(4)
    n_cases = 0
    for p in range(args.n):
        # every third patient gets a second scan, like the follow-up visits in BraTS
        for visit in range(2 if p % 3 == 0 else 1):
            case = f"BraTS-GLI-{p:05d}-{100 + visit}"
            folder = os.path.join(args.out, case)
            os.makedirs(folder, exist_ok=True)
            scans, seg = make_case(rng, args.size, args.slices)
            for name, scan in scans.items():
                nib.save(nib.Nifti1Image(scan, affine), os.path.join(folder, f"{case}-{name}.nii.gz"))
            nib.save(nib.Nifti1Image(seg, affine), os.path.join(folder, f"{case}-seg.nii.gz"))
            n_cases += 1
    print(f"made {n_cases} fake cases from {args.n} fake patients in {args.out}")


if __name__ == "__main__":
    main()
