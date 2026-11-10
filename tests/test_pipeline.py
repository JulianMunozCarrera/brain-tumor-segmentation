"""Run the whole thing on tiny fake data: make data -> preprocess -> train -> evaluate -> predict.

This does not check that the model is any good, only that every step runs and the
files come out in the right shape.
"""

import os
import subprocess
import sys

import nibabel as nib
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def test_full_pipeline(tmp_path):
    raw, processed, results = tmp_path / "raw", tmp_path / "processed", tmp_path / "results"

    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "config.yaml")))
    cfg["data"].update(raw_dir=str(raw), processed_dir=str(processed), crop_size=64, num_workers=0)
    cfg["model"]["base_channels"] = 8
    cfg["training"].update(epochs=1, batch_size=4)
    cfg["paths"]["results_dir"] = str(results)
    config_path = tmp_path / "config.yaml"
    yaml.safe_dump(cfg, open(config_path, "w"))

    run("scripts/make_synthetic_data.py", "--out", str(raw), "--n", "8", "--size", "64", "--slices", "12")
    run("-m", "src.preprocess", "--config", str(config_path))
    assert (processed / "index.csv").exists()

    run("-m", "src.train", "--config", str(config_path))
    best = results / "models" / "best.pt"
    assert best.exists()
    assert len(pd.read_csv(results / "logs" / "train_log.csv")) == 1

    run("-m", "src.evaluate", "--checkpoint", str(best))
    scores = pd.read_csv(results / "metrics_test_per_case.csv")
    assert set(scores["region"]) == {"WT", "TC", "ET"}
    assert scores["dice"].between(0, 1).all()

    # the saved prediction has to be the same shape as the scan it came from
    case = sorted(os.listdir(raw))[0]
    out = tmp_path / "pred.nii.gz"
    run("-m", "src.predict", "--checkpoint", str(best), "--case", str(raw / case), "--out", str(out))
    assert nib.load(str(out)).shape == (64, 64, 12)
