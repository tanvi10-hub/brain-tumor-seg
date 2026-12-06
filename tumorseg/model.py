"""U-Net construction, checkpoint I/O and inference."""
from __future__ import annotations

import numpy as np
import torch
import segmentation_models_pytorch as smp

from .data import normalize, patient_stats


def build_model(encoder="resnet34", encoder_weights="imagenet"):
    return smp.Unet(encoder, encoder_weights=encoder_weights, in_channels=3, classes=1)


def save_checkpoint(path, model, encoder, epoch, val_dice):
    torch.save({"state_dict": model.state_dict(), "encoder": encoder,
                "epoch": epoch, "val_dice": val_dice}, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt.get("encoder", "resnet34"), encoder_weights=None)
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
