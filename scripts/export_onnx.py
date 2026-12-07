"""Export the trained U-Net to ONNX for the in-browser web app, and check it still agrees.

    python scripts/export_onnx.py --data kaggle_3m            # -> web_model/model.onnx

The browser version normalizes each slice with its own statistics (it sees one slice at a
time), so the check below compares PyTorch and ONNX on exactly that input, slice by slice,
on held-out test patients (or random input if --data is not given).

--precision int8 (default) stores weights as 8-bit: ~4x smaller download, tiny accuracy cost,
reported below. Use --precision fp32 if the agreement is not ~0.99+.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tumorseg.data import load_split, load_volumes, normalize, patient_stats  # noqa: E402
from tumorseg.metrics import volume_dice  # noqa: E402
from tumorseg.model import load_checkpoint  # noqa: E402

SIZE = 256


def slice_input(img):
    """(H,W,3) uint8 -> (1,3,H,W) float32, normalized with this slice's own statistics."""
    mean, std = patient_stats(img[None])
    return normalize(img, mean, std).transpose(2, 0, 1)[None].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--out", default="web_model/model.onnx")
    ap.add_argument("--precision", choices=["int8", "fp32"], default="int8")
    ap.add_argument("--data", default=None, help="kaggle_3m folder, to check agreement on test slices")
    ap.add_argument("--split", default="results/split.json")
    ap.add_argument("--max-slices", type=int, default=300)
    a = ap.parse_args()

    import onnxruntime as ort

    model, ckpt = load_checkpoint(a.ckpt, "cpu")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fp32_path = a.out if a.precision == "fp32" else a.out.replace(".onnx", ".fp32.onnx")
    torch.onnx.export(model, torch.zeros(1, 3, SIZE, SIZE), fp32_path, opset_version=17,
                      input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
    if a.precision == "int8":
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(fp32_path, a.out, weight_type=QuantType.QUInt8)
        os.remove(fp32_path)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB, {a.precision})")

    # ---- agreement check: PyTorch vs ONNX on per-slice-normalized input
    if a.data:
        vols = load_volumes(a.data, set(load_split(a.split)["test"]))
        imgs = [im for v in vols for im in v.images]
        truths = [m for v in vols for m in v.masks]
        idx = np.random.default_rng(0).permutation(len(imgs))[:a.max_slices]
        imgs, truths = [imgs[i] for i in idx], [truths[i] for i in idx]
    else:
        rng = np.random.default_rng(0)
        imgs = [rng.integers(0, 255, (SIZE, SIZE, 3), dtype=np.uint8) for _ in range(8)]
        truths = None
    sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    pt, ox = [], []
    with torch.no_grad():
        for im in imgs:
            x = slice_input(im)
            pt.append(torch.sigmoid(model(torch.from_numpy(x)))[0, 0].numpy())
            ox.append(1 / (1 + np.exp(-sess.run(None, {"image": x})[0][0, 0])))
    pt, ox = np.stack(pt), np.stack(ox)
    report = {"precision": a.precision, "slices_checked": len(imgs),
              "max_abs_prob_diff": float(np.abs(pt - ox).max()),
              "mask_agreement_dice": volume_dice(pt > 0.5, ox > 0.5)}
    if truths is not None:
        t = np.stack(truths)
        report["dice_vs_truth_pytorch_per_slice_norm"] = volume_dice(pt > 0.5, t)
        report["dice_vs_truth_onnx_per_slice_norm"] = volume_dice(ox > 0.5, t)
    print(json.dumps(report, indent=2))
    with open(os.path.join(os.path.dirname(a.out) or ".", "export_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    if report["mask_agreement_dice"] < 0.98:
        print("WARNING: ONNX and PyTorch masks differ noticeably; try --precision fp32")


if __name__ == "__main__":
    main()
