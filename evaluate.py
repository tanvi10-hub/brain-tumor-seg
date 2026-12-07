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
from tumorseg.metrics import false_alarms, flair_baseline, tune_baseline, volume_dice
from tumorseg.data import FLAIR
from tumorseg.model import is_flair, load_checkpoint, predict_images, predict_scan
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


def scanner_variants(flair, masks):
    """The same scan as other scanners might deliver it: (name, volume, masks on that grid)."""
    from scipy import ndimage as ndi
    rng = np.random.default_rng(0)
    f = flair.astype(np.float32)
    yield "as in the dataset", f, masks
    yield "16-bit scanner values", f * 12.7 + 3, masks
    yield "darker contrast (gamma 1.4)", 255 * (f / 255) ** 1.4, masks
    yield "brighter contrast (gamma 0.7)", 255 * (f / 255) ** 0.7, masks
    yield "rotated 90 degrees", np.rot90(f, 1, (1, 2)).copy(), np.rot90(masks, 1, (1, 2)).copy()
    pad = ((0, 0), (64, 64), (64, 64))
    yield "wider field of view (384 px)", np.pad(f, pad), np.pad(masks, pad)
    yield "higher resolution (512 px)", ndi.zoom(f, (1, 2, 2), order=1), ndi.zoom(masks, (1, 2, 2), order=0)
    yield "lower resolution (128 px)", ndi.zoom(f, (1, .5, .5), order=1), ndi.zoom(masks, (1, .5, .5), order=0)
    yield "scanner noise", np.clip(f + rng.normal(0, 8, f.shape), 0, None), masks


def robustness(model, vols, device, threshold):
    rows = {}
    for v in vols.values():
        for name, vol, m in scanner_variants(v.images[..., FLAIR], v.masks):
            rows.setdefault(name, []).append(volume_dice(predict_scan(model, vol, device=device) > threshold, m))
    return {name: float(np.mean(d)) for name, d in rows.items()}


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
    # baseline parameters are chosen on VALIDATION patients only, then frozen for the test set
    print("tuning FLAIR baseline (k, rim margin) on validation patients ...")
    tuned = tune_baseline(load_volumes(args.data, set(split["val"])))
    bk, bm = tuned["k"], tuned["margin"]
    print(f"  best on validation: k={bk}, margin={bm}px, val Dice {tuned['val_dice']:.3f}")
    vols = {v.patient: v for v in load_volumes(args.data, set(split["test"]))}

    rows, preds = [], {}
    fa_unet = fa_base = fa_raw = n_empty = 0
    for p, v in vols.items():
        pred = predict_images(model, ckpt, v.images, device, v.mean, v.std) > args.threshold
        base = np.stack([flair_baseline(im, bk, bm) for im in v.images])     # tuned
        raw = np.stack([flair_baseline(im) for im in v.images])              # as specified
        preds[p] = pred
        fu, ne = false_alarms(pred, v.masks)
        fb, _ = false_alarms(base, v.masks)
        fr, _ = false_alarms(raw, v.masks)
        fa_unet, fa_base, fa_raw, n_empty = fa_unet + fu, fa_base + fb, fa_raw + fr, n_empty + ne
        rows.append({"patient": p, "slices": len(v.images),
                     "tumor_pixels": int(v.masks.sum()),
                     "dice_unet": volume_dice(pred, v.masks),
                     "dice_baseline": volume_dice(base, v.masks),
                     "dice_baseline_k3_raw": volume_dice(raw, v.masks),
                     "false_alarms_unet": fu, "false_alarms_baseline": fb,
                     "false_alarms_baseline_k3_raw": fr, "tumor_free_slices": ne})
    df = pd.DataFrame(rows).sort_values("dice_unet").reset_index(drop=True)
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, "per_patient.csv"), index=False)

    summary = {
        "test_patients": len(df),
        "unet_dice_mean": float(df.dice_unet.mean()),
        "unet_dice_median": float(df.dice_unet.median()),
        "baseline_dice_mean": float(df.dice_baseline.mean()),
        "baseline_dice_median": float(df.dice_baseline.median()),
        "baseline_k3_raw_dice_mean": float(df.dice_baseline_k3_raw.mean()),
        "baseline_k": bk,
        "baseline_margin": bm,
        "baseline_val_dice": tuned["val_dice"],
        "baseline_val_grid": tuned["grid"],
        "tumor_free_slices": n_empty,
        "false_alarm_slices_unet": fa_unet,
        "false_alarm_slices_baseline": fa_base,
        "false_alarm_slices_baseline_k3_raw": fa_raw,
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_val_dice": ckpt.get("val_dice"),
        "threshold": args.threshold,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    worst_case_montage(df, vols, preds, os.path.join(args.out, "worst_cases.png"))
    summary["model"] = "FLAIR only" if is_flair(ckpt) else "3 sequences"
    if is_flair(ckpt):
        print("robustness: the test patients as other scanners might deliver them ...")
        summary["robustness"] = robustness(model, vols, device, args.threshold)
        for name, d in summary["robustness"].items():
            print(f"  {name:32s} mean Dice {d:.3f}")
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("baseline_val_grid", "robustness")}, indent=2))
    if summary["unet_dice_mean"] > 0.90:
        print("WARNING: Dice far above ~0.82 (Buda et al.) - check for patient leakage.")
    print(f'\nResume line: "Built a U-Net that segments brain tumors in MRI scans from 110 patients '
          f'with patient-level splits, reaching {summary["unet_dice_mean"]:.0%} mean Dice on unseen '
          f'patients (versus {summary["baseline_dice_mean"]:.0%} for a FLAIR threshold baseline), '
          f'with an interactive web demo."')
    print(f"(baseline = FLAIR > mean + {bk}*std inside the brain, {bm}px skull rim removed, "
          f"both tuned on validation patients; untuned k=3 as specified: "
          f"{summary['baseline_k3_raw_dice_mean']:.0%})")


if __name__ == "__main__":
    main()
