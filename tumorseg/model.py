"""U-Net construction, checkpoint I/O and inference."""
from __future__ import annotations

import numpy as np
import torch
import segmentation_models_pytorch as smp

from . import pipeline
from .data import FLAIR, normalize, patient_stats


def build_model(encoder="resnet34", encoder_weights="imagenet", in_channels=3):
    return smp.Unet(encoder, encoder_weights=encoder_weights, in_channels=in_channels, classes=1)


def save_checkpoint(path, model, encoder, epoch, val_dice, channels=3):
    """channels=1: FLAIR-only model using tumorseg.pipeline; channels=3: original 3-sequence model."""
    torch.save({"state_dict": model.state_dict(), "encoder": encoder, "channels": channels,
                "epoch": epoch, "val_dice": val_dice}, path)


def is_flair(ckpt) -> bool:
    return ckpt.get("channels", 3) == 1


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt.get("encoder", "resnet34"), encoder_weights=None,
                        in_channels=ckpt.get("channels", 3))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def predict_probs(model, images: np.ndarray, mean=None, std=None, device="cpu", batch_size=16):
    """images: (S,H,W,3) uint8 slices of ONE patient -> (S,H,W) tumor probabilities.

    If mean/std are not given they are estimated from the slices passed in, so pass the whole
    scan when you can (per-patient normalization, exactly as in training).
    """
    if mean is None or std is None:
        mean, std = patient_stats(images)
    x = normalize(images, mean, std)
    h, w = x.shape[1:3]
    ph, pw = (-h) % 32, (-w) % 32          # U-Net needs sides divisible by 32
    out = []
    for i in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[i:i + batch_size]).permute(0, 3, 1, 2).to(device)
        if ph or pw:
            xb = torch.nn.functional.pad(xb, (0, pw, 0, ph))
        prob = torch.sigmoid(model(xb))[:, 0, :h, :w]
        out.append(prob.cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def predict_scan(model, vol: np.ndarray, spacing=(1.0, 1.0), device="cpu", batch_size=16):
    """FLAIR-only model. vol: (S,H,W) one scan, any intensity range -> (S,H,W) probabilities on
    the scan's own pixel grid (see tumorseg/pipeline.py)."""
    x, frame, framed = pipeline.prepare(vol, spacing)
    probs = np.zeros((len(x), pipeline.SIZE, pipeline.SIZE), np.float32)
    todo = np.nonzero(~pipeline.empty_slices(framed))[0]
    for i in range(0, len(todo), batch_size):
        idx = todo[i:i + batch_size]
        probs[idx] = torch.sigmoid(model(torch.from_numpy(x[idx]).to(device)))[:, 0].cpu().numpy()
    return pipeline.unframe(probs, frame)


def predict_images(model, ckpt, images: np.ndarray, device="cpu", mean=None, std=None):
    """Either model on (S,H,W,3) kaggle_3m slices of one patient -> (S,H,W) probabilities."""
    if is_flair(ckpt):
        return predict_scan(model, images[..., FLAIR], device=device)
    return predict_probs(model, images, mean, std, device)
