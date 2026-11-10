"""Train the model.

Run from the repo root:
    python -m src.train
    python -m src.train --resume              (carry on after Colab disconnects)
    python -m src.train --model resnet_unet   (try the pretrained encoder)

One epoch = the model sees every training slice once. After each epoch I check it on
validation patients it never trained on, and keep the version that scored best there.
"""

import argparse
import csv
import os
import time

import torch
from tqdm import tqdm

from src.dataset import make_loaders
from src.labels import REGIONS
from src.losses import DiceFocalLoss
from src.metrics import RunningDice
from src.model import build_model, count_parameters
from src.utils import get_device, load_checkpoint, load_config, results_paths, set_seed


def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device, use_amp):
    model.train()
    total = 0.0
    for image, mask in tqdm(loader, desc="train", leave=False):
        image, mask = image.to(device), mask.to(device)

        optimizer.zero_grad()                       # forget the gradients from the last batch
        with torch.autocast(device.type, enabled=use_amp):
            logits = model(image)                   # 1. guess
        loss = loss_fn(logits, mask)                # 2. measure how wrong the guess was

        scaler.scale(loss).backward()               # 3. work out which weights to blame
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # no giant jumps
        scaler.step(optimizer)                      # 4. nudge the weights
        scaler.update()

        total += loss.item()
    return total / len(loader)


@torch.no_grad()   # no learning here, just checking
def validate(model, loader, loss_fn, device, use_amp):
    model.eval()
    total = 0.0
    dice = RunningDice()
    for image, mask in tqdm(loader, desc="val", leave=False):
        image, mask = image.to(device), mask.to(device)
        with torch.autocast(device.type, enabled=use_amp):
            logits = model(image)
        total += loss_fn(logits, mask).item()
        dice.update(logits.float(), mask)
    return total / len(loader), dice.result()


def main():
    parser = argparse.ArgumentParser(description="Train the segmentation model")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--resume", action="store_true", help="continue from last.pt")
    parser.add_argument("--model", help="unet or resnet_unet")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--results_dir")
    args = parser.parse_args()

    # the command line can override a few settings from the config file
    cfg = load_config(args.config)
    if args.model:
        cfg["model"]["name"] = args.model
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    if args.results_dir:
        cfg["paths"]["results_dir"] = args.results_dir
    train_cfg = cfg["training"]

    set_seed(train_cfg["seed"])
    device = get_device()
    use_amp = train_cfg["amp"] and device.type == "cuda"
    paths = results_paths(cfg)
    print(f"device: {device}")

    train_loader, val_loader, _ = make_loaders(cfg)

    model = build_model(cfg["model"]).to(device)
    print(f"model: {cfg['model']['name']} with {count_parameters(model) / 1e6:.1f}M parameters")

    loss_fn = DiceFocalLoss(**cfg["loss"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                                  weight_decay=train_cfg["weight_decay"])
    # start with big learning steps, smoothly shrink them to almost nothing by the end
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    last_path = os.path.join(paths["models"], "last.pt")
    best_path = os.path.join(paths["models"], "best.pt")
    log_path = os.path.join(paths["logs"], "train_log.csv")

    start_epoch, best_dice, bad_epochs = 1, 0.0, 0
    if args.resume and os.path.exists(last_path):
        ckpt = load_checkpoint(last_path, device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch, best_dice, bad_epochs = ckpt["epoch"] + 1, ckpt["best_dice"], ckpt["bad_epochs"]
        print(f"resuming from epoch {start_epoch} (best Dice so far {best_dice:.4f})")
    else:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "lr", "train_loss", "val_loss",
                                    *[f"dice_{r}" for r in REGIONS], "dice_mean", "seconds"])

    for epoch in range(start_epoch, train_cfg["epochs"] + 1):
        start = time.time()
        lr = optimizer.param_groups[0]["lr"]

        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, scaler, device, use_amp)
        val_loss, dice = validate(model, val_loader, loss_fn, device, use_amp)
        scheduler.step()
        mean_dice = float(dice.mean())
        seconds = time.time() - start

        print(f"epoch {epoch:3d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
              + " ".join(f"{r} {d:.3f}" for r, d in zip(REGIONS, dice))
              + f" | mean {mean_dice:.4f} | {seconds:.0f}s")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{lr:.6f}", f"{train_loss:.5f}", f"{val_loss:.5f}",
                                    *[f"{d:.5f}" for d in dice], f"{mean_dice:.5f}", f"{seconds:.0f}"])

        # best so far? then remember it
        improved = mean_dice > best_dice
        if improved:
            best_dice, bad_epochs = mean_dice, 0
        else:
            bad_epochs += 1

        # save everything needed to pick up exactly where I left off
        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_dice": best_dice,
            "bad_epochs": bad_epochs,
            "config": cfg,
        }
        torch.save(ckpt, last_path)
        if improved:
            torch.save(ckpt, best_path)
            print(f"          new best model saved (mean Dice {best_dice:.4f})")

        # no progress for a while means it has started memorizing, so stop
        if bad_epochs >= train_cfg["patience"]:
            print(f"no improvement for {bad_epochs} epochs, stopping early")
            break

    print(f"done. best validation Dice {best_dice:.4f}, model saved at {best_path}")


if __name__ == "__main__":
    main()
