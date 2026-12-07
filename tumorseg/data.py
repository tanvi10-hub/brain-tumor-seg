"""Data loading, patient-level splitting, per-patient normalization and augmentation.

Layout expected (Kaggle "LGG MRI Segmentation"):
    kaggle_3m/<patient>/<patient>_<n>.tif        3 channels: pre-contrast, FLAIR, post-contrast
    kaggle_3m/<patient>/<patient>_<n>_mask.tif   0 / 255 tumor mask
"""
from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass

import numpy as np
import torch
from skimage.io import imread
from sklearn.model_selection import GroupShuffleSplit

FLAIR = 1             # middle channel
BRAIN_THRESHOLD = 10  # FLAIR intensity above which a pixel counts as brain (not black background)


# --------------------------------------------------------------------------- pairing
def slice_number(path: str) -> int:
    """Numeric slice index from '<patient>_<n>.tif' or '<patient>_<n>_mask.tif'."""
    m = re.search(r"_(\d+)(?:_mask)?\.tif$", os.path.basename(path))
    if m is None:
        raise ValueError(f"Cannot parse slice number from {path}")
    return int(m.group(1))


def find_pairs(root: str):
    """Return (images, masks, patients), paired BY NAME and sorted numerically per patient.

    We glob only *_mask.tif and derive each image path by removing '_mask', so masks are
    never mistaken for images and a single missing file can never shift every later pair.
    """
    masks = glob.glob(os.path.join(root, "*", "*_mask.tif"))
    if not masks:
        raise FileNotFoundError(f"No *_mask.tif files under {root}/<patient>/")
    patients = [os.path.basename(os.path.dirname(m)) for m in masks]
    order = sorted(range(len(masks)), key=lambda i: (patients[i], slice_number(masks[i])))
    masks = [masks[i] for i in order]
    patients = [patients[i] for i in order]
    images = [m.replace("_mask", "") for m in masks]
    missing = [p for p in images if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} masks have no matching image, e.g. {missing[0]}")
    return images, masks, patients


# --------------------------------------------------------------------------- splitting
def split_patients(patients, test_size=0.2, val_size=0.1, seed=42):
    """Split by patient: no person ends up in two sets. Returns dict of patient-id lists."""
    unique = np.array(sorted(set(patients)))
    idx = np.arange(len(unique))
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval, test = next(gss.split(idx, groups=unique))
    rel_val = val_size / (1 - test_size)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed)
    tr, va = next(gss2.split(trainval, groups=unique[trainval]))
    split = {
        "train": unique[trainval][tr].tolist(),
        "val": unique[trainval][va].tolist(),
        "test": unique[test].tolist(),
    }
    assert not (set(split["train"]) & set(split["test"])), "patient leakage train/test"
    assert not (set(split["val"]) & set(split["test"])), "patient leakage val/test"
    assert not (set(split["train"]) & set(split["val"])), "patient leakage train/val"
    return split


def save_split(split, path):
    with open(path, "w") as f:
        json.dump(split, f, indent=2)


def load_split(path):
    with open(path) as f:
        return json.load(f)


# --------------------------------------------------------------------------- volumes
@dataclass
class Volume:
    patient: str
    images: np.ndarray   # (S, H, W, 3) uint8
    masks: np.ndarray    # (S, H, W) bool
    mean: np.ndarray     # (3,) per-patient channel mean over brain pixels
    std: np.ndarray      # (3,) per-patient channel std over brain pixels
    paths: list


def read_image(path) -> np.ndarray:
    img = imread(path)
    if img.ndim == 2:  # grayscale fallback: replicate into 3 channels
        img = np.stack([img] * 3, axis=-1)
    if img.shape[-1] == 4:
        img = img[..., :3]
    return img.astype(np.uint8)


def read_mask(path) -> np.ndarray:
    m = imread(path)
    if m.ndim == 3:
        m = m[..., 0]
    return m > 127


def patient_stats(images: np.ndarray):
    """Per-patient, per-channel mean/std over brain pixels (all slices of one scan)."""
    brain = images[..., FLAIR] > BRAIN_THRESHOLD
    if brain.sum() < 100:
        brain = np.ones_like(brain)
    px = images[brain].astype(np.float32)        # (N, 3)
    return px.mean(0), px.std(0) + 1e-6


def normalize(images: np.ndarray, mean, std) -> np.ndarray:
    """uint8 (..., H, W, 3) -> float32 z-scored with the patient's statistics; background -> 0."""
    x = (images.astype(np.float32) - mean) / std
    x[images[..., FLAIR] <= BRAIN_THRESHOLD] = 0.0
    return x


def load_volumes(root, patient_ids=None):
    images, masks, patients = find_pairs(root)
    by_patient = {}
    for img, msk, p in zip(images, masks, patients):
        if patient_ids is not None and p not in patient_ids:
            continue
        by_patient.setdefault(p, []).append((img, msk))
    vols = []
    for p, pairs in sorted(by_patient.items()):
        imgs = np.stack([read_image(i) for i, _ in pairs])
        msks = np.stack([read_mask(m) for _, m in pairs])
        mean, std = patient_stats(imgs)
        vols.append(Volume(p, imgs, msks, mean, std, [i for i, _ in pairs]))
    return vols


# --------------------------------------------------------------------------- torch dataset
class SliceDataset(torch.utils.data.Dataset):
    """Slices from a list of volumes, normalized per patient, optional flip/rotate augmentation."""

    def __init__(self, volumes, augment=False, max_rotation=15.0):
        self.items = [(v, s) for v in volumes for s in range(len(v.images))]
        self.augment = augment
        self.max_rotation = max_rotation

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        v, s = self.items[i]
        x = torch.from_numpy(normalize(v.images[s], v.mean, v.std)).permute(2, 0, 1)  # (3,H,W)
        y = torch.from_numpy(v.masks[s].astype(np.float32))[None]                     # (1,H,W)
        if self.augment:
            x, y = augment_pair(x, y, self.max_rotation)
        return x, y


def augment_pair(x, y, max_rotation=15.0):
    """Same random flip/rotation on image and mask. Mask uses NEAREST so it stays binary."""
    from torchvision.transforms.v2 import InterpolationMode
    from torchvision.transforms.v2 import functional as F

    if torch.rand(1) < 0.5:
        x, y = torch.flip(x, [-1]), torch.flip(y, [-1])
    if torch.rand(1) < 0.5:
        x, y = torch.flip(x, [-2]), torch.flip(y, [-2])
    if max_rotation > 0 and torch.rand(1) < 0.7:
        angle = float(torch.empty(1).uniform_(-max_rotation, max_rotation))
        x = F.rotate(x, angle, interpolation=InterpolationMode.BILINEAR)
        y = F.rotate(y, angle, interpolation=InterpolationMode.NEAREST)
    return x, y


# --------------------------------------------------------------------------- FLAIR-only model
@dataclass
class FlairVolume:
    """One patient prepared like any scan (tumorseg/pipeline.py): framed 0-255 FLAIR + masks."""
    patient: str
    framed: np.ndarray       # (S,256,256) float32, 0-255
    masks: np.ndarray        # (S,256,256) bool, framed like the image
    head_sample: np.ndarray  # random head-pixel values, to recompute statistics under gamma


def prepare_flair_volumes(volumes, seed=0):
    from . import pipeline
    rng = np.random.default_rng(seed)
    out = []
    for v in volumes:
        v8 = pipeline.rescale(v.images[..., FLAIR])
        f = pipeline.find_frame(v8)
        framed = pipeline.frame_slices(v8, f)
        head = framed[framed > pipeline.HEAD_THRESHOLD]
        sample = rng.choice(head, size=min(len(head), 50_000), replace=False) if len(head) else head
        out.append(FlairVolume(v.patient, framed, pipeline.frame_mask(v.masks, f), sample))
    return out


class FlairSliceDataset(torch.utils.data.Dataset):
    """Framed FLAIR slices, normalized with the patient's whole-scan statistics.

    With augment=True it imitates other scanners and protocols: any orientation (90-degree
    rotations and flips), tilt, zoom, contrast curves (gamma), low resolution, blur and noise.
    """

    def __init__(self, volumes, augment=False):
        self.items = [(v, s) for v in volumes for s in range(len(v.framed))]
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from . import pipeline
        v, s = self.items[i]
        img, sample = v.framed[s], v.head_sample
        y = torch.from_numpy(v.masks[s].astype(np.float32))[None]
        if self.augment and np.random.rand() < 0.5:           # contrast curve, whole scan
            g = float(np.exp(np.random.uniform(np.log(0.7), np.log(1.5))))
            img = 255.0 * (img / 255.0) ** g
            sample = 255.0 * (sample / 255.0) ** g
        mean, std = (sample.mean(), sample.std() + 1e-6) if len(sample) else (0.0, 1.0)
        head = img > pipeline.HEAD_THRESHOLD
        x = np.where(head, (img - mean) / std, 0).astype(np.float32)
        x = torch.from_numpy(x)[None]
        if self.augment:
            x, y = augment_scan(x, y)
        return x, y


def augment_scan(x, y):
    """x (1,H,W) normalized image, y (1,H,W) mask. Geometry is applied identically to both;
    masks always use nearest-neighbour."""
    from torchvision.transforms.v2 import InterpolationMode
    from torchvision.transforms.v2 import functional as F

    k = int(torch.randint(0, 4, (1,)))
    x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
    if torch.rand(1) < 0.5:
        x, y = torch.flip(x, [-1]), torch.flip(y, [-1])
    if torch.rand(1) < 0.8:
        angle = float(torch.empty(1).uniform_(-20, 20))
        scale = float(torch.empty(1).uniform_(0.85, 1.2))
        tx, ty = [int(t) for t in torch.randint(-10, 11, (2,))]
        x = F.affine(x, angle=angle, translate=[tx, ty], scale=scale, shear=[0.0],
                     interpolation=InterpolationMode.BILINEAR)
        y = F.affine(y, angle=angle, translate=[tx, ty], scale=scale, shear=[0.0],
                     interpolation=InterpolationMode.NEAREST)
    if torch.rand(1) < 0.2:                                 # thick slices / low resolution
        f = float(torch.empty(1).uniform_(1.5, 2.5))
        h, w = x.shape[-2:]
        small = torch.nn.functional.interpolate(x[None], size=(int(h / f), int(w / f)),
                                                mode="bilinear", align_corners=False)
        x = torch.nn.functional.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)[0]
    if torch.rand(1) < 0.15:
        x = F.gaussian_blur(x, kernel_size=5, sigma=float(torch.empty(1).uniform_(0.5, 1.0)))
    head = x != 0
    if torch.rand(1) < 0.5:                                 # brightness / contrast drift
        a, b = float(torch.empty(1).uniform_(0.9, 1.1)), float(torch.empty(1).uniform_(-0.1, 0.1))
        x = torch.where(head, x * a + b, x)
    if torch.rand(1) < 0.4:                                 # scanner noise, up to strong
        x = torch.where(head, x + torch.randn_like(x) * float(torch.empty(1).uniform_(0, 0.35)), x)
    return x, y
