"""Gradio web app: brain tumor segmentation from MRI.

    python app.py                       # http://localhost:7860
    MODEL_PATH=checkpoints/best.pt DATA_DIR=kaggle_3m python app.py --share

Tabs
  1. Single slice   - upload a .tif/.png slice, get the tumor outlined in red plus its area.
  2. Whole scan     - upload every slice of one patient (or pick a held-out test patient):
                      per-patient normalization, 3D Dice for U-Net and FLAIR baseline, slice browser.
  3. Results        - the evaluation produced by evaluate.py (per-patient Dice, false alarms).
"""
from __future__ import annotations

import argparse
import json
import os

import gradio as gr
import numpy as np
import pandas as pd
import torch

from tumorseg.data import (BRAIN_THRESHOLD, FLAIR, find_pairs, load_split, patient_stats,
                           read_image, read_mask, slice_number)
from tumorseg.metrics import false_alarms, flair_baseline, volume_dice
from tumorseg.model import load_checkpoint, predict_images
from tumorseg.viz import flair_view, overlay

MODEL_PATH = os.environ.get("MODEL_PATH", "checkpoints/best.pt")
DATA_DIR = os.environ.get("DATA_DIR", "kaggle_3m")
RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")
EXAMPLES_DIR = os.environ.get("EXAMPLES_DIR", "examples")   # bundled slices, e.g. on a HF Space
GRADIO6 = int(gr.__version__.split(".")[0]) >= 6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL, CKPT = (load_checkpoint(MODEL_PATH, DEVICE) if os.path.exists(MODEL_PATH) else (None, None))


# --------------------------------------------------------------------------- helpers
def _path(f):
    return f if isinstance(f, str) else getattr(f, "name", None)


def baseline_params():
    """(k, margin) tuned on validation patients by evaluate.py; guide defaults otherwise."""
    try:
        s = json.load(open(os.path.join(RESULTS_DIR, "summary.json")))
        return float(s["baseline_k"]), int(s["baseline_margin"])
    except (OSError, KeyError, ValueError):
        return 3.0, 10


def segment(images: np.ndarray, threshold: float, stats=None):
    """(S,H,W,3) uint8 -> (U-Net mask or None, baseline mask, probabilities or None)."""
    k, margin = baseline_params()
    base = np.stack([flair_baseline(im, k, margin) for im in images])
    if MODEL is None:
        return None, base, None
    mean, std = stats if stats is not None else patient_stats(images)
    probs = predict_images(MODEL, CKPT, images, DEVICE, mean, std)
    return probs > threshold, base, probs


def status_md():
    if MODEL is None:
        return (f"⚠️ **No trained model found at `{MODEL_PATH}`.** Showing the FLAIR threshold "
                "baseline only. Train with `python train.py --data kaggle_3m` and restart the app.")
    vd = CKPT.get("val_dice")
    vd = f"{vd:.3f}" if isinstance(vd, (int, float)) else "n/a"
    return (f"✅ U-Net ({CKPT.get('encoder', 'resnet34')} encoder) loaded from `{MODEL_PATH}` - "
            f"epoch {CKPT.get('epoch')}, validation Dice per patient {vd}. Running on {DEVICE}.")


def brain_pixels(img):
    return int((img[..., FLAIR] > BRAIN_THRESHOLD).sum())


# --------------------------------------------------------------------------- tab 1: single slice
def run_slice(image_file, mask_file, threshold, show_baseline):
    if image_file is None:
        raise gr.Error("Upload an MRI slice (.tif from kaggle_3m, or .png/.jpg).")
    img = read_image(_path(image_file))
    truth = read_mask(_path(mask_file)) if mask_file is not None else None
    if truth is not None and truth.shape != img.shape[:2]:
        raise gr.Error(f"Mask shape {truth.shape} does not match image {img.shape[:2]}.")

    pred, base, probs = segment(img[None], threshold)
    base = base[0]
    shown = pred[0] if pred is not None else base
    vis = overlay(img, shown, truth=truth,
                  baseline=base if (show_baseline and pred is not None) else None, width=1)

    who = "U-Net" if pred is not None else "FLAIR baseline"
    area = int(shown.sum())
    lines = [f"### Tumor area ({who}): **{area:,} pixels**",
             f"- {100 * area / max(brain_pixels(img), 1):.1f}% of the brain area in this slice",
             f"- FLAIR baseline area: {int(base.sum()):,} pixels"]
    if probs is not None:
        lines.append(f"- Highest tumor probability: {probs[0].max():.2f}")
    if truth is not None:
        lines.append(f"- Ground-truth area: {int(truth.sum()):,} pixels")
        if truth.any() or shown.any():
            lines.append(f"- Slice Dice {who}: **{volume_dice(shown, truth):.3f}**"
                         + (f" · baseline: {volume_dice(base, truth):.3f}" if pred is not None else ""))
        else:
            lines.append("- Tumor-free slice and nothing predicted ✔")
    lines.append("\n<small>Red = model · green = ground truth · yellow = FLAIR baseline. "
                 "A single slice is normalized with its own statistics; use the *Whole scan* tab "
                 "for per-patient normalization as in training.</small>")
    return vis, flair_view(img), "\n".join(lines)


# --------------------------------------------------------------------------- tab 2: whole scan
def _pair_uploads(files):
    paths = [_path(f) for f in files or []]
    masks = {os.path.basename(p).replace("_mask", ""): p for p in paths if "_mask" in os.path.basename(p)}
    images = [p for p in paths if "_mask" not in os.path.basename(p)]
    if not images:
        raise gr.Error("No image slices found in the upload.")
    try:
        images.sort(key=slice_number)
    except ValueError:
        images.sort()
    return images, [masks.get(os.path.basename(p)) for p in images]


def _analyse(image_paths, mask_paths, threshold, label):
    images = np.stack([read_image(p) for p in image_paths])
    if len({im.shape for im in images}) > 1:
        raise gr.Error("All slices of a scan must have the same size.")
    have_truth = all(m is not None for m in mask_paths)
    truth = np.stack([read_mask(m) for m in mask_paths]) if have_truth else None

    pred, base, _ = segment(images, threshold)   # per-patient stats over all slices
    shown = pred if pred is not None else base
    who = "U-Net" if pred is not None else "FLAIR baseline"

    areas = shown.reshape(len(shown), -1).sum(1)
    lines = [f"### {label}: {len(images)} slices",
             f"- Slices with predicted tumor ({who}): **{int((areas > 0).sum())}**",
             f"- Total tumor volume: **{int(areas.sum()):,} voxels**"]
    if truth is not None:
        lines.append(f"- Ground-truth tumor volume: {int(truth.sum()):,} voxels")
        lines.append(f"- **3D Dice {who}: {volume_dice(shown, truth):.3f}**")
        if pred is not None:
            lines.append(f"- 3D Dice FLAIR baseline: {volume_dice(base, truth):.3f}")
        fa, ne = false_alarms(shown, truth)
        lines.append(f"- False alarms: {fa} of {ne} tumor-free slices get a predicted tumor"
                     + (f" (baseline: {false_alarms(base, truth)[0]})" if pred is not None else ""))
    else:
        lines.append("- Upload the `_mask.tif` files too to get Dice and false-alarm counts.")

    table = pd.DataFrame({
        "slice": [slice_number(p) if p.endswith(".tif") else i + 1 for i, p in enumerate(image_paths)],
        f"{who} area (px)": areas.astype(int),
        "baseline area (px)": base.reshape(len(base), -1).sum(1).astype(int),
    })
    if truth is not None:
        table["true area (px)"] = truth.reshape(len(truth), -1).sum(1).astype(int)

    state = {"images": images, "shown": shown, "truth": truth}
    start = int(areas.argmax()) if areas.any() else len(images) // 2
    gallery = [(overlay(images[i], shown[i], truth[i] if truth is not None else None),
                f"slice {table.slice[i]} · {int(areas[i])} px")
               for i in range(len(images))
               if areas[i] > 0 or (truth is not None and truth[i].any())]
    return ("\n".join(lines), table, gallery, state,
            gr.update(minimum=1, maximum=len(images), value=start + 1, step=1, interactive=True),
            *view_slice(start + 1, state))


def run_upload(files, threshold):
    images, masks = _pair_uploads(files)
    return _analyse(images, masks, threshold, "Uploaded scan")


def run_test_patient(patient, threshold):
    if not patient:
        raise gr.Error("Pick a patient.")
    folder = os.path.join(DATA_DIR, patient)
    masks = sorted((os.path.join(folder, f) for f in os.listdir(folder) if f.endswith("_mask.tif")),
                   key=slice_number)
    return _analyse([m.replace("_mask", "") for m in masks], masks, threshold, f"Patient {patient}")


def view_slice(k, state):
    if not state:
        return None, ""
    i = int(k) - 1
    truth = state["truth"][i] if state["truth"] is not None else None
    vis = overlay(state["images"][i], state["shown"][i], truth)
    cap = f"Slice {i + 1}/{len(state['images'])}: predicted {int(state['shown'][i].sum())} px"
    if truth is not None:
        cap += f", true {int(truth.sum())} px"
    return vis, cap


def test_patients():
    """Held-out patients (from results/split.json) available on disk, for the demo dropdown."""
    if not os.path.isdir(DATA_DIR):
        return []
    split_path = os.path.join(RESULTS_DIR, "split.json")
    try:
        if os.path.exists(split_path):
            return [p for p in load_split(split_path)["test"] if os.path.isdir(os.path.join(DATA_DIR, p))]
        return sorted(set(find_pairs(DATA_DIR)[2]))
    except FileNotFoundError:
        return []


def example_slices(n=4):
    """A few tumor slices for one-click examples: bundled examples/ first, else test patients."""
    if os.path.isdir(EXAMPLES_DIR):
        masks = sorted(f for f in os.listdir(EXAMPLES_DIR) if f.endswith("_mask.tif"))
        pairs = [[os.path.join(EXAMPLES_DIR, m.replace("_mask", "")), os.path.join(EXAMPLES_DIR, m)]
                 for m in masks]
        pairs = [pr for pr in pairs if os.path.exists(pr[0])]
        if pairs:
            return pairs[:n]
    out = []
    for p in test_patients():
        folder = os.path.join(DATA_DIR, p)
        best = max(((m, read_mask(os.path.join(folder, m)).sum()) for m in os.listdir(folder)
                    if m.endswith("_mask.tif")), key=lambda t: t[1], default=None)
        if best and best[1] > 0:
            m = os.path.join(folder, best[0])
            out.append([m.replace("_mask", ""), m])
        if len(out) >= n:
            break
    return out


# --------------------------------------------------------------------------- tab 3: results
def load_results():
    summ_p = os.path.join(RESULTS_DIR, "summary.json")
    csv_p = os.path.join(RESULTS_DIR, "per_patient.csv")
    if not os.path.exists(summ_p):
        return ("No evaluation yet. Run `python evaluate.py --data kaggle_3m` to fill this tab.",
                None, None, None)
    s = json.load(open(summ_p))
    md = f"""
| | U-Net | FLAIR baseline |
|---|---|---|
| **Mean Dice per patient** | **{s['unet_dice_mean']:.3f}** | {s['baseline_dice_mean']:.3f} |
| Median Dice per patient | {s['unet_dice_median']:.3f} | {s['baseline_dice_median']:.3f} |
| Tumor-free slices with a false tumor | {s['false_alarm_slices_unet']} / {s['tumor_free_slices']} | {s['false_alarm_slices_baseline']} / {s['tumor_free_slices']} |

{s['test_patients']} held-out test patients, none of them seen in training or validation.
Baseline: FLAIR > brain mean + {s.get('baseline_k', 3)}·std, {s.get('baseline_margin', 0)} px skull rim removed
(tuned on validation patients). Untuned k=3 as originally specified: {s.get('baseline_k3_raw_dice_mean', float('nan')):.3f}.
Reference: Buda et al. report ~0.82 mean Dice on this dataset with patient-level splits.
"""
    df = pd.read_csv(csv_p).round(3) if os.path.exists(csv_p) else None
    wc = os.path.join(RESULTS_DIR, "worst_cases.png")
    return md, df, df, wc if os.path.exists(wc) else None


# --------------------------------------------------------------------------- UI
CSS = """
#title h1 {margin-bottom: 0}
.legend span {padding: 2px 8px; border-radius: 4px; margin-right: 6px; color: #111; font-weight: 600}
"""
LEGEND = ('<div class="legend"><span style="background:#ff2828;color:#fff">model</span>'
          '<span style="background:#28e65a">ground truth</span>'
          '<span style="background:#ffd200">FLAIR baseline</span></div>')


def build_ui():
    patients = test_patients()
    style = dict(css=CSS, theme=gr.themes.Soft())
    with gr.Blocks(title="Brain tumor segmentation", **({} if GRADIO6 else style)) as demo:
        enc = CKPT.get("encoder", "resnet34") if CKPT else "resnet34"
        gr.Markdown("# Brain tumor segmentation from MRI\n"
                    f"U-Net ({enc} encoder) outlining lower-grade gliomas pixel by pixel, "
                    "evaluated on patients the model has never seen.", elem_id="title")
        gr.Markdown(status_md())
        gr.HTML(LEGEND)

        with gr.Tab("Single slice"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_in = gr.File(label="MRI slice (.tif, .png, .jpg)",
                                     file_types=[".tif", ".tiff", ".png", ".jpg", ".jpeg"])
                    mask_in = gr.File(label="Ground-truth mask (optional, _mask.tif)",
                                      file_types=[".tif", ".tiff", ".png"])
                    thr = gr.Slider(0.05, 0.95, 0.5, step=0.05, label="Probability threshold")
                    show_base = gr.Checkbox(True, label="Also outline the FLAIR baseline")
                    go = gr.Button("Segment", variant="primary")
                with gr.Column(scale=2):
                    with gr.Row():
                        out_img = gr.Image(label="Tumor outline", type="numpy", height=380)
                        out_flair = gr.Image(label="FLAIR channel", type="numpy", height=380)
                    out_md = gr.Markdown()
            ex = example_slices()
            if ex:
                gr.Examples(ex, [img_in, mask_in], label="Held-out test slices")
            go.click(run_slice, [img_in, mask_in, thr, show_base], [out_img, out_flair, out_md])

        with gr.Tab("Whole scan (per patient)"):
            state = gr.State()
            with gr.Row():
                with gr.Column(scale=1):
                    files = gr.File(label="All slices of ONE patient (+ their _mask.tif files)",
                                    file_count="multiple", file_types=[".tif", ".tiff", ".png"])
                    thr2 = gr.Slider(0.05, 0.95, 0.5, step=0.05, label="Probability threshold")
                    go2 = gr.Button("Analyse upload", variant="primary")
                    if patients:
                        gr.Markdown("**or** pick a held-out test patient")
                        pick = gr.Dropdown(patients, label="Test patient")
                        go3 = gr.Button("Analyse patient")
                    scan_md = gr.Markdown()
                with gr.Column(scale=2):
                    slider = gr.Slider(1, 2, 1, step=1, label="Slice", interactive=False)
                    slice_img = gr.Image(label="Slice viewer", type="numpy", height=420)
                    slice_cap = gr.Markdown()
            gallery = gr.Gallery(label="Slices with tumor", columns=6, height="auto")
            table = gr.Dataframe(label="Per-slice areas", wrap=True)
            outs = [scan_md, table, gallery, state, slider, slice_img, slice_cap]
            go2.click(run_upload, [files, thr2], outs)
            if patients:
                go3.click(run_test_patient, [pick, thr2], outs)
            slider.change(view_slice, [slider, state], [slice_img, slice_cap])

        with gr.Tab("Evaluation results"):
            res_md = gr.Markdown()
            with gr.Row():
                scatter = gr.ScatterPlot(x="dice_baseline", y="dice_unet", tooltip=["patient"],
                                         x_lim=[0, 1], y_lim=[0, 1], height=360,
                                         title="Per patient: U-Net vs FLAIR baseline Dice")
                worst = gr.Image(label="Worst test patients (largest tumor slice)", type="filepath")
            res_df = gr.Dataframe(label="Per-patient results (sorted by U-Net Dice, worst first)")
            refresh = gr.Button("Reload results")
            refresh.click(load_results, None, [res_md, res_df, scatter, worst])
            demo.load(load_results, None, [res_md, res_df, scatter, worst])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    ap.add_argument("--share", action="store_true", help="public gradio.live link (e.g. from Colab)")
    a = ap.parse_args()
    extra = dict(css=CSS, theme=gr.themes.Soft()) if GRADIO6 else {}
    build_ui().launch(server_name=a.host, server_port=a.port, share=a.share,
                      allowed_paths=[DATA_DIR, RESULTS_DIR, EXAMPLES_DIR], **extra)
