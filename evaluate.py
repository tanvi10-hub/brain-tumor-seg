"""Evaluate U-Net vs FLAIR baseline per patient on the held-out test patients.

    python evaluate.py --data kaggle_3m

Writes results/per_patient.csv, results/summary.json and results/worst_cases.png.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image

from tumorseg.data import load_split, load_volumes
from tumorseg.metrics import false_alarms, flair_baseline, volume_dice
from tumorseg.model import load_checkpoint, predict_probs
from tumorseg.viz import overlay


def worst_case_montage(rows, vols, preds, path, n=4):
    """For the n worst test patients: their largest-tumor slice with truth (green) and U-Net (red)."""
    tiles = []
    for _, r in rows.head(n).iterrows():
        v = vols[r.patient]
        s = int(v.masks.reshape(len(v.masks), -1).sum(1).argmax())
        img = overlay(v.images[s], preds[r.patient][s], truth=v.masks[s])
        tiles.append(img)
    if tiles:
        Image.fromarray(np.concatenate(tiles, axis=1)).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="kaggle_3m")
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--split", default="results/split.json")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    split = load_split(args.split)
    model, ckpt = load_checkpoint(args.ckpt, device)
    vols = {v.patient: v for v in load_volumes(args.data, set(split["test"]))}

    rows, preds = [], {}
    fa_unet = fa_base = n_empty = 0
    for p, v in vols.items():
        pred = predict_probs(model, v.images, v.mean, v.std, device) > args.threshold
        base = np.stack([flair_baseline(im) for im in v.images])
        preds[p] = pred
        fu, ne = false_alarms(pred, v.masks)
        fb, _ = false_alarms(base, v.masks)
        fa_unet, fa_base, n_empty = fa_unet + fu, fa_base + fb, n_empty + ne
        rows.append({"patient": p, "slices": len(v.images),
                     "tumor_pixels": int(v.masks.sum()),
                     "dice_unet": volume_dice(pred, v.masks),
                     "dice_baseline": volume_dice(base, v.masks),
                     "false_alarms_unet": fu, "false_alarms_baseline": fb, "tumor_free_slices": ne})
    df = pd.DataFrame(rows).sort_values("dice_unet").reset_index(drop=True)
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, "per_patient.csv"), index=False)

    summary = {
        "test_patients": len(df),
        "unet_dice_mean": float(df.dice_unet.mean()),
        "unet_dice_median": float(df.dice_unet.median()),
        "baseline_dice_mean": float(df.dice_baseline.mean()),
        "baseline_dice_median": float(df.dice_baseline.median()),
        "tumor_free_slices": n_empty,
        "false_alarm_slices_unet": fa_unet,
        "false_alarm_slices_baseline": fa_base,
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_val_dice": ckpt.get("val_dice"),
        "threshold": args.threshold,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    worst_case_montage(df, vols, preds, os.path.join(args.out, "worst_cases.png"))

    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(json.dumps(summary, indent=2))
    if summary["unet_dice_mean"] > 0.90:
        print("WARNING: Dice far above ~0.82 (Buda et al.) - check for patient leakage.")
    print(f'\nResume line: "Built a U-Net that segments brain tumors in MRI scans from 110 patients '
          f'with patient-level splits, reaching {summary["unet_dice_mean"]:.0%} mean Dice on unseen '
          f'patients (versus {summary["baseline_dice_mean"]:.0%} for a FLAIR threshold baseline), '
          f'with an interactive web demo."')


if __name__ == "__main__":
    main()
