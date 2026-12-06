"""Overlays: tumor outline drawn on top of the MRI slice."""
import numpy as np
from skimage.morphology import dilation, disk
from skimage.segmentation import find_boundaries

RED = np.array([255, 40, 40])
GREEN = np.array([40, 230, 90])
YELLOW = np.array([255, 210, 0])


def _outline(mask, width=1):
    b = find_boundaries(mask.astype(bool), mode="outer")
    return dilation(b, disk(width)).astype(bool) if width > 0 else b


def overlay(img, pred, truth=None, baseline=None, fill_alpha=0.25, width=1):
    """img (H,W,3) uint8. pred -> red fill + outline, truth -> green outline, baseline -> yellow."""
    out = img.astype(np.float32).copy()
    pred = np.asarray(pred, bool)
    if baseline is not None:
        out[_outline(baseline, width)] = YELLOW
    out[pred] = (1 - fill_alpha) * out[pred] + fill_alpha * RED
    if truth is not None:
        out[_outline(truth, width)] = GREEN
    out[_outline(pred, width)] = RED
    return out.clip(0, 255).astype(np.uint8)


def flair_view(img):
    """FLAIR channel on its own, as a gray image."""
    f = img[..., 1]
    return np.stack([f] * 3, -1)
