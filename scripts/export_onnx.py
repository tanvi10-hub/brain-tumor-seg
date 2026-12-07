"""Export the trained U-Net to ONNX for the in-browser web app, and check it still agrees.

    python scripts/export_onnx.py --data kaggle_3m     # -> web_model/model.onnx + model.json

The web app runs the FLAIR model (train.py --channels flair, the default) on whole scans, with
the same preprocessing as tumorseg/pipeline.py (mirrored in web/scan.js). The check below runs
held-out test patients through that pipeline with PyTorch and with the exported ONNX model and
compares the masks (or uses random input if --data is not given).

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
from tumorseg import pipeline  # noqa: E402
from tumorseg.data import FLAIR, load_split, load_volumes  # noqa: E402
from tumorseg.metrics import volume_dice  # noqa: E402
from tumorseg.model import is_flair, load_checkpoint  # noqa: E402

SIZE = pipeline.SIZE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--out", default="web_model/model.onnx")
    ap.add_argument("--precision", choices=["int8", "fp32"], default="int8")
    ap.add_argument("--data", default=None, help="kaggle_3m folder, to check agreement on test patients")
    ap.add_argument("--split", default="results/split.json")
    ap.add_argument("--max-patients", type=int, default=22)
    a = ap.parse_args()

    import onnxruntime as ort

    model, ckpt = load_checkpoint(a.ckpt, "cpu")
    if not is_flair(ckpt):
        sys.exit("The web app needs the FLAIR model: train with  python train.py --channels flair")
    model.eval()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fp32_path = a.out if a.precision == "fp32" else a.out.replace(".onnx", ".fp32.onnx")
    torch.onnx.export(model, torch.zeros(1, 1, SIZE, SIZE), fp32_path, opset_version=17,
                      input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
    if a.precision == "int8":
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(fp32_path, a.out, weight_type=QuantType.QUInt8)
        os.remove(fp32_path)
    meta = {"channels": 1, "size": SIZE, "encoder": ckpt.get("encoder", "resnet34"),
            "precision": a.precision, "threshold": 0.5}
    with open(os.path.join(os.path.dirname(a.out) or ".", "model.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB, {a.precision}) and model.json")

    # ---- agreement check: whole scans through tumorseg/pipeline, PyTorch vs ONNX
    if a.data:
        vols = load_volumes(a.data, set(load_split(a.split)["test"]))[:a.max_patients]
        scans = [(np.stack(v.images)[..., FLAIR], np.stack(v.masks)) for v in vols]
    else:
        rng = np.random.default_rng(0)
        scans = [(rng.integers(0, 255, (6, SIZE, SIZE)).astype(np.float32), None)]
    sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    agree, d_pt, d_ox, max_diff = [], [], [], 0.0
    with torch.no_grad():
        for vol, truth in scans:
            x, frame, framed = pipeline.prepare(vol)
            todo = ~pipeline.empty_slices(framed)
            pt = np.zeros((len(x), SIZE, SIZE), np.float32)
            ox = np.zeros_like(pt)
            for i in np.nonzero(todo)[0]:
                pt[i] = torch.sigmoid(model(torch.from_numpy(x[i:i + 1])))[0, 0].numpy()
                ox[i] = 1 / (1 + np.exp(-sess.run(None, {"image": x[i:i + 1]})[0][0, 0]))
            max_diff = max(max_diff, float(np.abs(pt - ox).max()))
            pt, ox = pipeline.unframe(pt, frame) > 0.5, pipeline.unframe(ox, frame) > 0.5
            agree.append(volume_dice(pt, ox))
            if truth is not None:
                d_pt.append(volume_dice(pt, truth))
                d_ox.append(volume_dice(ox, truth))
    report = {"precision": a.precision, "scans_checked": len(scans),
              "max_abs_prob_diff": max_diff, "mask_agreement_dice_mean": float(np.mean(agree))}
    if d_pt:
        report["test_dice_mean_pytorch"] = float(np.mean(d_pt))
        report["test_dice_mean_onnx"] = float(np.mean(d_ox))
    print(json.dumps(report, indent=2))
    with open(os.path.join(os.path.dirname(a.out) or ".", "export_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    if report["mask_agreement_dice_mean"] < 0.98:
        print("WARNING: ONNX and PyTorch masks differ noticeably; try --precision fp32")


if __name__ == "__main__":
    main()
