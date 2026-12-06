"""Baseline and per-patient metrics."""
import numpy as np
from scipy import ndimage as ndi

from .data import BRAIN_THRESHOLD, FLAIR


def inner_brain(flair: np.ndarray, margin: int = 0) -> np.ndarray:
    """Head pixels (FLAIR > background), holes filled, minus a `margin`-pixel outer rim.

    The kaggle_3m slices are not skull-stripped: the skull/scalp ring is bright on FLAIR, so
    without the margin a mean + k*std threshold lands on the rim instead of the tumor.
    """
    head = ndi.binary_fill_holes(flair > BRAIN_THRESHOLD)
    if margin <= 0:
        return flair > BRAIN_THRESHOLD
    return ndi.distance_transform_edt(head) > margin


def flair_baseline(img: np.ndarray, k: float = 3.0, margin: int = 0) -> np.ndarray:
    """Tumors are bright on FLAIR: mark brain pixels brighter than brain mean + k * std.

    margin=0, k=3 is the baseline exactly as specified (stats over every non-black pixel).
    margin>0 drops the outer rim of the head (skull, scalp) from both the statistics and the
    prediction. Tune k and margin on validation patients with `tune_baseline`, never on test.
    """
    flair = img[..., FLAIR].astype(float)
    brain = inner_brain(flair, margin)
    if brain.sum() < 50:
        return np.zeros(flair.shape, bool)
    vals = flair[brain]
    return brain & (flair > vals.mean() + k * vals.std())


def tune_baseline(volumes, ks=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0), margins=(0, 6, 10, 15, 20, 25, 30)):
    """Grid-search (k, margin) for the best mean per-patient Dice on the given (validation) volumes."""
    results = {}
    for m in margins:
        for k in ks:
            d = [volume_dice(np.stack([flair_baseline(im, k, m) for im in v.images]), v.masks)
                 for v in volumes]
            results[(k, m)] = float(np.mean(d))
    (k, m), best = max(results.items(), key=lambda kv: kv[1])
    return {"k": k, "margin": m, "val_dice": best,
            "grid": {f"k={a},margin={b}": round(c, 4) for (a, b), c in results.items()}}


def volume_dice(pred_slices, true_slices) -> float:
    """Dice on the whole 3D volume of one patient (not averaged over slices)."""
    p = np.asarray(pred_slices).astype(bool)
    t = np.asarray(true_slices).astype(bool)
    denom = p.sum() + t.sum()
    if denom == 0:          # no tumor anywhere and none predicted
        return 1.0
    return float(2 * (p & t).sum() / denom)


def false_alarms(pred_slices, true_slices, min_pixels: int = 1):
    """(#tumor-free slices with a predicted tumor, #tumor-free slices)."""
    p = np.asarray(pred_slices).astype(bool)
    t = np.asarray(true_slices).astype(bool)
    empty = t.reshape(len(t), -1).sum(1) == 0
    flagged = p.reshape(len(p), -1).sum(1) >= min_pixels
    return int((empty & flagged).sum()), int(empty.sum())
