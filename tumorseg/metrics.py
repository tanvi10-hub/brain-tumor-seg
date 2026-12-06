"""Baseline and per-patient metrics."""
import numpy as np

from .data import BRAIN_THRESHOLD, FLAIR


def flair_baseline(img: np.ndarray, k: float = 3.0, mean=None, std=None) -> np.ndarray:
    """Tumors are bright on FLAIR: mark pixels brighter than brain mean + k * std.

    Pass the patient's FLAIR mean/std to threshold a whole scan consistently; otherwise the
    statistics come from this slice alone.
    """
    flair = img[..., FLAIR].astype(float)
    if mean is None or std is None:
        brain = flair[flair > BRAIN_THRESHOLD]          # ignore the black background
        if brain.size == 0:
            return np.zeros(flair.shape, bool)
        mean, std = brain.mean(), brain.std()
    return flair > mean + k * std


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
