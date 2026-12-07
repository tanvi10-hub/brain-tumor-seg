"""Scanner-independent pre-processing for the FLAIR-only model.

Every scan, whatever its source (a kaggle_3m patient, a DICOM series, a NIfTI file or one
picture), goes through the same three steps before the model sees it. web/scan.js mirrors this
file line for line, so the browser and Python give the same answer.

1. rescale   intensities to 0-255 using the scan's own 99.5th percentile, so 8-bit pictures and
             16-bit scanner data look alike;
2. frame     a square window (in millimetres) around the head, sampled to 256x256 pixels, so the
             head always fills the frame whatever the scanner's field of view or resolution;
3. normalize z-score over head pixels of the whole scan; background stays 0.

`unframe` maps the model's 256x256 probabilities back onto the scan's own pixel grid.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIZE = 256            # model input size
HEAD_THRESHOLD = 10   # on the 0-255 rescaled scan: brighter than this = head, not background
MARGIN = 0.06         # extra border around the head, as a fraction of the head size
PROFILE_FRACTION = 0.02  # ignore stray bright pixels: a row/column must hold 2% of the peak
MAX_PERCENTILE_VALUES = 4_000_000  # bigger scans: percentile from every k-th voxel (same in JS)
BACKGROUND_FRACTION = 0.1     # rescale: voxels below 10% of the bright level count as background
EMPTY_SLICE_FRACTION = 0.005  # slices with less head than this are skipped (no tumor possible)


@dataclass
class Frame:
    """Square sampling window: scan pixel (r, c) <-> model pixel (i, j)."""
    r0: float          # top-left corner of the window, in scan pixels (can be negative)
    c0: float
    step_r: float      # scan pixels per model pixel, along rows / columns
    step_c: float
    shape: tuple       # (rows, cols) of the scan's slices


def _percentile(values: np.ndarray, q: float) -> float:
    """np.percentile (linear), on every k-th value when there are very many (same rule in JS)."""
    if values.size > MAX_PERCENTILE_VALUES:
        values = values[::int(np.ceil(values.size / MAX_PERCENTILE_VALUES))]
    return float(np.percentile(values, q)) if values.size else 0.0


def rescale(vol: np.ndarray) -> np.ndarray:
    """(S,H,W) any range -> float32 0-255.

    The 99.5th percentile of the HEAD is mapped to 255. Head voxels are those brighter than 10%
    of the 99th percentile of all positive voxels, so a scanner's faint background noise is
    ignored the same way as the perfectly black background of the training pictures.
    """
    vol = np.asarray(vol, dtype=np.float64)
    pos = vol[vol > 0]                       # raster order (slice, row, col), as in JS
    p = 1.0
    if pos.size:
        head = pos[pos > BACKGROUND_FRACTION * _percentile(pos, 99)]
        p = _percentile(head, 99.5) if head.size else 1.0
        p = p if p > 0 else 1.0
    return np.clip(vol / p * 255.0, 0, 255).astype(np.float32)


def _extent(profile: np.ndarray):
    keep = np.nonzero(profile > PROFILE_FRACTION * profile.max())[0]
    return keep[0], keep[-1]


def find_frame(v8: np.ndarray, spacing=(1.0, 1.0)) -> Frame:
    """Square window around the head over ALL slices (one window per scan, so scale is constant)."""
    s, h, w = v8.shape
    head = v8 > HEAD_THRESHOLD
    rows, cols = head.sum(axis=(0, 2)).astype(float), head.sum(axis=(0, 1)).astype(float)
    if rows.max() == 0:
        r_lo, r_hi, c_lo, c_hi = 0, h - 1, 0, w - 1
    else:
        (r_lo, r_hi), (c_lo, c_hi) = _extent(rows), _extent(cols)
    sr, sc = spacing
    # centre and side in millimetres
    cy, cx = (r_lo + r_hi + 1) / 2 * sr, (c_lo + c_hi + 1) / 2 * sc
    side = max((r_hi - r_lo + 1) * sr, (c_hi - c_lo + 1) * sc) * (1 + 2 * MARGIN)
    step_r, step_c = side / SIZE / sr, side / SIZE / sc
    return Frame(r0=cy / sr - side / 2 / sr, c0=cx / sc - side / 2 / sc,
                 step_r=step_r, step_c=step_c, shape=(h, w))


def _bilinear(img: np.ndarray, rr: np.ndarray, cc: np.ndarray) -> np.ndarray:
    """Sample img (H,W) at float pixel coordinates (pixel centres at integers); outside -> 0."""
    h, w = img.shape
    r0, c0 = np.floor(rr).astype(int), np.floor(cc).astype(int)
    fr, fc = rr - r0, cc - c0
    out = np.zeros(rr.shape, np.float64)
    for dr, wr in ((0, 1 - fr), (1, fr)):
        for dc, wc in ((0, 1 - fc), (1, fc)):
            r, c = r0 + dr, c0 + dc
            ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
            vals = np.zeros(rr.shape, np.float64)
            vals[ok] = img[r[ok], c[ok]]
            out += wr * wc * vals
    return out


def frame_slices(vol: np.ndarray, f: Frame) -> np.ndarray:
    """(S,H,W) -> (S,256,256), bilinear. Model pixel (i,j) has its centre at scan pixel
    r = r0 + (i + 0.5) * step_r - 0.5."""
    i = np.arange(SIZE)
    rr = (f.r0 + (i + 0.5) * f.step_r - 0.5)[:, None] * np.ones((1, SIZE))
    cc = (f.c0 + (i + 0.5) * f.step_c - 0.5)[None, :] * np.ones((SIZE, 1))
    return np.stack([_bilinear(sl, rr, cc) for sl in vol]).astype(np.float32)


def frame_mask(masks: np.ndarray, f: Frame) -> np.ndarray:
    """Binary masks into the frame: bilinear then > 0.5 (the same rule as `unframe`)."""
    return frame_slices(masks.astype(np.float32), f) > 0.5


def unframe(probs: np.ndarray, f: Frame) -> np.ndarray:
    """(S,256,256) model probabilities -> (S,H,W) on the scan's own pixel grid (bilinear)."""
    h, w = f.shape
    r, c = np.arange(h), np.arange(w)
    ii = ((r + 0.5 - f.r0) / f.step_r - 0.5)[:, None] * np.ones((1, w))
    jj = ((c + 0.5 - f.c0) / f.step_c - 0.5)[None, :] * np.ones((h, 1))
    return np.stack([_bilinear(p, ii, jj) for p in probs]).astype(np.float32)


def normalize(framed: np.ndarray) -> np.ndarray:
    """z-score over head pixels of the whole framed scan; background -> 0."""
    head = framed > HEAD_THRESHOLD
    vals = (framed[head] if head.sum() >= 100 else framed.ravel()).astype(np.float64)
    mean, std = vals.mean(), vals.std() + 1e-6
    x = (framed - mean) / std
    x[~head] = 0
    return x.astype(np.float32)


def prepare(vol: np.ndarray, spacing=(1.0, 1.0)):
    """Raw scan (S,H,W) -> (model input (S,1,256,256), Frame, framed 0-255 scan)."""
    v8 = rescale(vol)
    f = find_frame(v8, spacing)
    framed = frame_slices(v8, f)
    return normalize(framed)[:, None], f, framed


def empty_slices(framed: np.ndarray) -> np.ndarray:
    """(S,) True where a framed slice holds almost no head (e.g. above the skull)."""
    return (framed > HEAD_THRESHOLD).mean(axis=(1, 2)) < EMPTY_SLICE_FRACTION
