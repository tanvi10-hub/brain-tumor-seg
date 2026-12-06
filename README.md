# Brain tumor segmentation from MRI

A U-Net that outlines lower-grade gliomas pixel by pixel in brain MRI, evaluated per patient on
patients it has never seen, compared against a FLAIR threshold baseline, with a Gradio web app.

Data: [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
(Buda et al.): 110 patients, ~3,900 slices of 256×256, 3 channels (pre-contrast, FLAIR, post-contrast).

## Project layout

```
app.py                       Gradio web app (3 tabs, see below)
train.py                     patient-level split + U-Net training, keeps best val-Dice checkpoint
evaluate.py                  per-patient 3D Dice vs FLAIR baseline, false alarms, worst cases
tumorseg/data.py             pair-by-name loading, patient split, per-patient normalization, augmentation
tumorseg/metrics.py          flair_baseline, volume_dice, false_alarms
tumorseg/model.py            smp.Unet build / checkpoint / inference
tumorseg/viz.py              red tumor outline overlay
scripts/make_synthetic_data.py   fake data in the same layout, only for smoke-testing
```

## 1. Setup

```bash
pip install -r requirements.txt
```

Download the dataset from Kaggle and put the `kaggle_3m/` folder in the project root
(`kaggle_3m/<patient>/<patient>_<n>.tif` + `_mask.tif`).

## 2. Train (GPU: free Colab or Kaggle)

```bash
python train.py --data kaggle_3m --epochs 30
```

- Patients split 70 / 10 / 20 % (train / val / test, ~22 test patients) with `GroupShuffleSplit`;
  the split is saved to `results/split.json` and checked for overlap.
- ResNet-34 encoder pretrained on ImageNet, 3 input channels, 1 output; Dice + BCE loss.
- Intensities z-scored **per patient** (over all brain pixels of the scan), not per slice.
- Flips and ±15° rotations, applied identically to the mask with nearest-neighbour interpolation.
- Validation is Dice per patient volume; best checkpoint goes to `checkpoints/best.pt`.

## 3. Evaluate

```bash
python evaluate.py --data kaggle_3m
```

Stacks each test patient's slices into a 3D volume, computes Dice per patient for the U-Net and
the FLAIR baseline, reports mean and median, counts tumor-free slices with a false
tumor, writes `results/per_patient.csv`, `results/summary.json`, `results/worst_cases.png`, and
prints the filled-in resume line. Expect roughly 0.82 mean Dice (Buda et al.). If you are far
above that, check for leakage between patients.

### About the FLAIR baseline

The kaggle_3m slices are **not skull-stripped**, and the skull/scalp ring is bright on FLAIR. The
baseline as originally specified (pixels > mean + 3·std over every non-black pixel) therefore
outlines the skull rim instead of the tumor and scores ~0.01 Dice. `evaluate.py` fixes this fairly:

1. it removes an outer rim of `margin` pixels from the head mask (holes filled, distance transform),
   for both the statistics and the prediction;
2. it picks `k` and `margin` by grid search on the **validation** patients only, then freezes them
   for the test patients;
3. it still reports the untuned k=3 version (`dice_baseline_k3_raw`) for transparency.

The app uses the tuned `k` and `margin` saved in `results/summary.json`.

## 4. Web app

```bash
python app.py                    # http://localhost:7860
python app.py --share            # public link, e.g. when running in Colab
```

Environment variables: `MODEL_PATH` (default `checkpoints/best.pt`), `DATA_DIR` (default
`kaggle_3m`), `RESULTS_DIR` (default `results`), `PORT`.

| Tab | What it does |
|---|---|
| **Single slice** | Upload a `.tif`/`.png` slice (optionally its mask). Tumor outlined in red, FLAIR channel shown separately, tumor area in pixels and % of brain, slice Dice if a mask is given. One-click examples from held-out test patients. |
| **Whole scan** | Upload all slices of one patient (plus masks), or pick a held-out test patient. Per-patient normalization as in training, 3D Dice for U-Net and baseline, false alarms, slice browser, gallery, per-slice area table. |
| **Evaluation results** | Summary table, per-patient scatter of U-Net vs baseline Dice, worst cases, full per-patient table. |

Without a checkpoint the app still runs and shows the FLAIR baseline, with a warning.

Green = ground truth, red = model, yellow = FLAIR baseline.

## Smoke test without the real data

```bash
python scripts/make_synthetic_data.py --out data_synthetic
python train.py --data data_synthetic --epochs 10 --lr 1e-3 --encoder resnet18 --no-pretrained --workers 0
python evaluate.py --data data_synthetic
DATA_DIR=data_synthetic python app.py
```

Synthetic tumors are trivially easy (Dice ≈ 0.99); never report those numbers.

## Mistakes this code avoids

- **Slice-level random split** → split by patient folder (`GroupShuffleSplit`, asserted disjoint).
- **Averaging Dice over slices** → Dice on each patient's whole 3D volume.
- **Pairing two sorted lists** → masks are globbed, images derived by removing `_mask`; slices
  sorted numerically (2 before 10).
- **Bilinear masks** → nearest-neighbour for every mask transform.

## Resume line

> Built a U-Net that segments brain tumors in MRI scans from 110 patients with patient-level
> splits, reaching X mean Dice on unseen patients (versus Y for a FLAIR threshold baseline), with
> an interactive web demo.
