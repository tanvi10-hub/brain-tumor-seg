# Brain tumor segmentation from MRI

A U-Net that outlines lower-grade gliomas pixel by pixel in brain MRI, evaluated per patient on
patients it has never seen, compared against a FLAIR threshold baseline, with a Gradio web app.

Data: [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
(Buda et al.): 110 patients, ~3,900 slices of 256×256, 3 channels (pre-contrast, FLAIR, post-contrast).

**Live demo:** https://huggingface.co/spaces/tanvig10/brain-tumor-seg (runs in your browser, nothing is uploaded)

## Results

ResNet-34 U-Net trained for 30 epochs on a Kaggle T4 (best checkpoint: epoch 26, validation Dice
0.874 on 11 patients). Evaluated on **22 held-out test patients** that were never used for training,
validation or tuning. Dice is computed on each patient's whole 3D volume.

| | U-Net | FLAIR baseline |
|---|---|---|
| Mean Dice per patient | **0.841** | 0.341 |
| Median Dice per patient | **0.892** | 0.335 |
| Tumor-free slices with a false tumor | **11 / 483** (2%) | 420 / 483 (87%) |

For reference, Buda et al. report a mean Dice of about 0.82 on this dataset with patient-level
splits. The baseline is FLAIR > brain mean + 1.5·std with a 30-pixel skull rim removed, both chosen
on validation patients ([why](#about-the-flair-baseline)). The untuned k = 3 version from the
original spec scores 0.012 because it outlines the skull.

### Per patient

| Patient | Tumor voxels | U-Net Dice | Baseline Dice |
|---|---:|---:|---:|
| TCGA_DU_7018_19911220 | 73,567 | 0.458 | 0.070 |
| TCGA_DU_5852_19950709 | 5,083 | 0.517 | 0.044 |
| TCGA_CS_6665_20010817 | 14,838 | 0.710 | 0.443 |
| TCGA_HT_7616_19940813 | 30,881 | 0.767 | 0.456 |
| TCGA_HT_7608_19940304 | 33,561 | 0.795 | 0.313 |
| TCGA_FG_8189_20030516 | 46,439 | 0.807 | 0.306 |
| TCGA_FG_6688_20020215 | 20,172 | 0.853 | 0.697 |
| TCGA_CS_5393_19990606 | 29,990 | 0.855 | 0.086 |
| TCGA_FG_6692_20020606 | 7,115 | 0.877 | 0.240 |
| TCGA_HT_7602_19951103 | 6,946 | 0.880 | 0.620 |
| TCGA_CS_4941_19960909 | 14,379 | 0.889 | 0.460 |
| TCGA_HT_7882_19970125 | 67,288 | 0.895 | 0.361 |
| TCGA_DU_7306_19930512 | 21,134 | 0.895 | 0.046 |
| TCGA_CS_6290_20000917 | 6,616 | 0.896 | 0.334 |
| TCGA_HT_A61A_20000127 | 54,950 | 0.904 | 0.381 |
| TCGA_HT_7605_19950916 | 10,269 | 0.913 | 0.331 |
| TCGA_FG_7637_20000922 | 29,529 | 0.919 | 0.281 |
| TCGA_DU_A5TS_19970726 | 31,568 | 0.924 | 0.447 |
| TCGA_CS_6666_20011109 | 33,230 | 0.928 | 0.335 |
| TCGA_DU_6407_19860514 | 31,494 | 0.938 | 0.366 |
| TCGA_HT_7686_19950629 | 13,795 | 0.939 | 0.704 |
| TCGA_DU_7301_19911112 | 24,387 | 0.953 | 0.178 |

### What the per-patient comparison shows

- **Easy for both:** in `HT_7686` (0.94 vs 0.70) and `FG_6688` (0.85 vs 0.70) the tumor is clearly
  the brightest tissue on FLAIR, so even a threshold finds most of it.
- **Only the U-Net gets them:** `DU_7301` (0.95 vs 0.18), `CS_5393` (0.86 vs 0.09) and `DU_7306`
  (0.90 vs 0.05). The tumor is barely brighter than healthy tissue, so the U-Net must rely on
  shape and the other two MRI sequences rather than FLAIR intensity alone.
- **Hard for both:** `DU_5852` has a small tumor (5,083 voxels), where every missed edge pixel
  costs a lot of Dice. `DU_7018` has one of the largest tumors, but it is not bright on FLAIR, and
  the U-Net recovers less than half of it.
- **False alarms:** a per-slice threshold always marks the brightest pixels, so the baseline
  flags 87% of tumor-free slices. The U-Net flags 2%.

## Project layout

```
app.py                       Gradio web app (3 tabs, see below)
train.py                     patient-level split + U-Net training, keeps best val-Dice checkpoint
evaluate.py                  per-patient 3D Dice vs FLAIR baseline, false alarms, worst cases
tumorseg/data.py             pair-by-name loading, patient split, per-patient normalization, augmentation
tumorseg/metrics.py          flair_baseline, volume_dice, false_alarms
tumorseg/model.py            smp.Unet build / checkpoint / inference
tumorseg/viz.py              red tumor outline overlay
web/                         static in-browser demo (ONNX Runtime Web), no server needed
scripts/export_onnx.py       export the U-Net to ONNX for web/ and check it matches PyTorch
scripts/deploy_space.py      publish to a Hugging Face Space (static by default)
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

## 5. Deploy a free in-browser demo (Hugging Face static Space)

Hugging Face only hosts Gradio apps with a PRO subscription, but static Spaces are free. The
`web/` folder is a static version of the single-slice demo: the model is exported to ONNX and runs
in the visitor's browser with ONNX Runtime Web, so there is no server and nothing is uploaded.

From the folder where you trained (it needs `checkpoints/best.pt` and `results/`):

```python
!python scripts/export_onnx.py --data <path to kaggle_3m>   # -> web_model/model.onnx (int8, ~25 MB)
from huggingface_hub import login; from getpass import getpass
login(token=getpass("Hugging Face WRITE token: "))
!python scripts/deploy_space.py --name brain-tumor-seg
```

`export_onnx.py` checks on test slices that the ONNX model's masks match PyTorch's; use
`--precision fp32` if the agreement it reports is below ~0.98. `deploy_space.py` options:
`--examples 4 --data <kaggle_3m>` bundles one slice from each of 4 test patients as click-to-try
examples (check the dataset license first), `--example-patients ID ID ...` picks which test patients to show, `--dry-run` only builds
`space_build/`, and
`--gradio` deploys the full Python app instead (needs PRO).

To try the static page locally: build with `--dry-run`, then `python -m http.server -d space_build`.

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
> splits, reaching 84% mean Dice on unseen patients (versus 34% for a FLAIR threshold baseline),
> with an interactive web demo.

Demo: https://huggingface.co/spaces/tanvig10/brain-tumor-seg
