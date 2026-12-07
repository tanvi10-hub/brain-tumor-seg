"""Train the U-Net with a patient-level split and keep the checkpoint with the best val Dice.

    python train.py --data kaggle_3m --epochs 40            # FLAIR-only model (default)
    python train.py --data kaggle_3m --channels all          # original 3-sequence model

The FLAIR-only model works on scans from any source (DICOM, NIfTI, pictures): see
tumorseg/pipeline.py for the shared pre-processing and tumorseg/data.py for the augmentation.
"""
import argparse
import os
import time

import numpy as np
import torch
import segmentation_models_pytorch as smp
from tqdm import tqdm

from tumorseg.data import (FLAIR, FlairSliceDataset, SliceDataset, find_pairs, load_volumes,
                           prepare_flair_volumes, save_split, split_patients)
from tumorseg.metrics import volume_dice
from tumorseg.model import build_model, predict_probs, predict_scan, save_checkpoint


def evaluate_volumes(model, volumes, device, threshold=0.5, flair=False):
    """Dice per patient volume, on each patient's original pixel grid."""
    model.eval()
    dices = []
    for v in volumes:
        probs = (predict_scan(model, v.images[..., FLAIR], device=device) if flair
                 else predict_probs(model, v.images, v.mean, v.std, device))
        dices.append(volume_dice(probs > threshold, v.masks))
    return float(np.mean(dices)), dices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="kaggle_3m")
    ap.add_argument("--channels", choices=["flair", "all"], default="flair",
                    help="flair: 1-channel model for any scan; all: original 3-sequence model")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--no-pretrained", action="store_true", help="skip ImageNet weights (offline)")
    ap.add_argument("--out", default="checkpoints/best.pt")
    ap.add_argument("--split", default="results/split.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.split) or ".", exist_ok=True)

    _, _, patients = find_pairs(args.data)
    split = split_patients(patients, seed=args.seed)
    save_split(split, args.split)
    print(f"patients: train {len(split['train'])}, val {len(split['val'])}, test {len(split['test'])}"
          f"  (split saved to {args.split})")

    train_vols = load_volumes(args.data, set(split["train"]))
    val_vols = load_volumes(args.data, set(split["val"]))
    flair = args.channels == "flair"
    train_ds = (FlairSliceDataset(prepare_flair_volumes(train_vols), augment=True) if flair
                else SliceDataset(train_vols, augment=True))
    loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                         num_workers=args.workers, drop_last=True,
                                         pin_memory=device == "cuda")
    print(f"train slices: {len(train_ds)}, val patients: {len(val_vols)}, device: {device}")

    in_ch = 1 if flair else 3
    model = build_model(args.encoder, None if args.no_pretrained else "imagenet", in_ch).to(device)
    dice_loss = smp.losses.DiceLoss("binary")
    bce = torch.nn.BCEWithLogitsLoss()
    loss_fn = lambda logits, masks: dice_loss(logits, masks) + bce(logits, masks)  # noqa: E731
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for x, y in tqdm(loader, desc=f"epoch {epoch}", leave=False):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()
        val_dice, _ = evaluate_volumes(model, val_vols, device, flair=flair)
        flag = ""
        if val_dice > best:
            best = val_dice
            save_checkpoint(args.out, model, args.encoder, epoch, val_dice, channels=in_ch)
            flag = "  <- saved"
        print(f"epoch {epoch:3d}  loss {np.mean(losses):.4f}  val Dice/patient {val_dice:.4f}"
              f"  ({time.time() - t0:.0f}s){flag}")
    print(f"best val Dice {best:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
