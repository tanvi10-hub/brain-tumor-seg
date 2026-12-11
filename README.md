# Brain Tumor Finder: brain tumor segmentation from MRI

A U-Net that outlines lower-grade gliomas pixel by pixel in brain MRI, evaluated per patient on
patients it has never seen, compared against a FLAIR threshold baseline, and a simple web app:
open an MRI scan (DICOM from a hospital CD, NIfTI, or a picture) and it outlines the tumor in red,
slice by slice, with an estimated size, entirely in your browser.

Data: [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
(Buda et al.): 110 patients, ~3,900 slices of 256×256, 3 channels (pre-contrast, FLAIR, post-contrast).

**Live app:** https://tanvi10-hub.github.io/brain-tumor-seg/ (runs in your browser, nothing is uploaded)

**Authors:** Tanvi Gode and Ojasvi Bodhane

![The app outlining a tumor in a held-out test patient](docs/screenshot.png)

**Try it:** open the [live app](https://tanvi10-hub.github.io/brain-tumor-seg/) and click one of the example patients (held-out test
patients the network never saw), or drop your own axial FLAIR scan.

## Results

The web app's model: ResNet-34 U-Net that reads **only the FLAIR sequence**, prepared the way the
app prepares a scanner file, trained 40 epochs on a Kaggle T4 with scanner-robust augmentation
(best checkpoint: epoch 32, validation Dice 0.868 on 11 patients). Evaluated on **22 held-out test
patients** never used for training, validation or tuning. Dice is computed on each patient's
whole 3D volume.

| | U-Net (FLAIR, web app) | U-Net (3 sequences, first model) | FLAIR baseline |
|---|---|---|---|
| Mean Dice per patient | **0.846** | 0.841 | 0.341 |
| Median Dice per patient | 0.870 | **0.892** | 0.335 |
| Tumor-free slices with a false tumor | 13 / 483 (3%) | **11 / 483** (2%) | 420 / 483 (87%) |

Reading one sequence instead of three costs nothing on average: the FLAIR model is slightly
better on the mean and slightly worse on the median, because it rescues the hardest patient
(`DU_7018`: 0.78 vs 0.46) but is a little less precise on easy ones. The ONNX model in the browser
(8-bit weights) scores 0.846 too and agrees with PyTorch at 0.994 Dice.

For reference, Buda et al. report a mean Dice of about 0.82 on this dataset with patient-level
splits. The baseline is FLAIR > brain mean + 1.5·std with a 30-pixel skull rim removed, both chosen
on validation patients ([why](#about-the-flair-baseline)). The untuned k = 3 version from the
original spec scores 0.012 because it outlines the skull.

### As other scanners might deliver the scans

The same 22 test patients, converted the way other hospitals' files differ, then run through the
app's pipeline:

| Variation | Mean Dice |
|---|---:|
| As in the dataset | 0.846 |
| 16-bit scanner values | 0.846 |
| Wider field of view (384 px) | 0.846 |
| Higher resolution (512 px) | 0.845 |
| Lower resolution (128 px) | 0.844 |
| Rotated 90° | 0.834 |
| Scanner noise | 0.829 |
| Darker contrast (gamma 1.4) | 0.822 |
| Brighter contrast (gamma 0.7) | 0.790 |

Format, size and resolution make no difference; noise and rotation cost about 1–2 points;
a strongly different contrast costs up to 6. These are simulations: real scans from other
hospitals have not been tested.

### Per patient

| Patient | Tumor voxels | FLAIR U-Net | 3-sequence U-Net | Baseline |
|---|---:|---:|---:|---:|
| TCGA_DU_5852_19950709 | 5,083 | 0.501 | 0.517 | 0.044 |
| TCGA_CS_6665_20010817 | 14,838 | 0.752 | 0.710 | 0.443 |
| TCGA_HT_7616_19940813 | 30,881 | 0.767 | 0.767 | 0.456 |
| TCGA_HT_7608_19940304 | 33,561 | 0.773 | 0.795 | 0.313 |
| TCGA_DU_7018_19911220 | 73,567 | 0.784 | 0.458 | 0.070 |
| TCGA_HT_7602_19951103 | 6,946 | 0.786 | 0.880 | 0.620 |
| TCGA_FG_6688_20020215 | 20,172 | 0.796 | 0.853 | 0.697 |
| TCGA_DU_7306_19930512 | 21,134 | 0.800 | 0.895 | 0.046 |
| TCGA_CS_5393_19990606 | 29,990 | 0.837 | 0.855 | 0.086 |
| TCGA_FG_6692_20020606 | 7,115 | 0.843 | 0.877 | 0.240 |
| TCGA_CS_4941_19960909 | 14,379 | 0.858 | 0.889 | 0.460 |
| TCGA_HT_7882_19970125 | 67,288 | 0.882 | 0.895 | 0.361 |
| TCGA_FG_7637_20000922 | 29,529 | 0.884 | 0.919 | 0.281 |
| TCGA_DU_7301_19911112 | 24,387 | 0.910 | 0.953 | 0.178 |
| TCGA_FG_8189_20030516 | 46,439 | 0.912 | 0.807 | 0.306 |
| TCGA_DU_A5TS_19970726 | 31,568 | 0.912 | 0.924 | 0.447 |
| TCGA_HT_7605_19950916 | 10,269 | 0.913 | 0.913 | 0.331 |
| TCGA_DU_6407_19860514 | 31,494 | 0.933 | 0.938 | 0.366 |
| TCGA_HT_A61A_20000127 | 54,950 | 0.934 | 0.904 | 0.381 |
| TCGA_CS_6290_20000917 | 6,616 | 0.940 | 0.896 | 0.334 |
| TCGA_CS_6666_20011109 | 33,230 | 0.942 | 0.928 | 0.335 |
| TCGA_HT_7686_19950629 | 13,795 | 0.945 | 0.939 | 0.704 |

### What the per-patient comparison shows

- **Easy for all:** in `HT_7686` (0.95 vs baseline 0.70) the tumor is clearly the brightest
  tissue on FLAIR, so even a threshold finds most of it.
- **Only the U-Nets get them:** `DU_7301` (0.91 vs 0.18), `CS_5393` (0.84 vs 0.09) and `DU_7306`
  (0.80 vs 0.05). The tumor is barely brighter than healthy tissue, so the network must rely on
  shape and texture rather than brightness alone.
- **Hard for both U-Nets:** `DU_5852` has a small tumor (5,083 voxels), where every missed edge
  pixel costs a lot of Dice (0.50 / 0.52).
- **Where FLAIR-only helps:** `DU_7018`, one of the largest tumors, went from 0.46 to 0.78:
  seeing whole scans, framed the same way every time, helps on large faint tumors.
- **False alarms:** a per-slice threshold always marks the brightest pixels, so the baseline
  flags 87% of tumor-free slices. The FLAIR U-Net flags 3%.

## Project layout

```
app.py                       Gradio web app (3 tabs, see below)
train.py                     patient-level split + U-Net training, keeps best val-Dice checkpoint
evaluate.py                  per-patient 3D Dice vs FLAIR baseline, false alarms, worst cases
tumorseg/data.py             pair-by-name loading, patient split, per-patient normalization, augmentation
tumorseg/metrics.py          flair_baseline, volume_dice, false_alarms
tumorseg/model.py            smp.Unet build / checkpoint / inference (predict_scan for whole scans)
tumorseg/pipeline.py         scan preprocessing: rescale, frame the head to 256x256, normalize, map back
tumorseg/scan_io.py          read DICOM (incl. multi-frame), NIfTI and pictures into axial scans
tumorseg/viz.py              red tumor outline overlay
web/                         the "Brain tumor finder" page: runs in the browser (ONNX Runtime Web)
web/scan.js                  JavaScript twin of scan_io.py + pipeline.py (tested to match pixel for pixel)
scripts/export_onnx.py       export the U-Net to ONNX for web/ and check it matches PyTorch
scripts/deploy_space.py      build the static site folder for GitHub Pages (--dry-run)
scripts/make_synthetic_data.py   fake data in the same layout, only for smoke-testing
scripts/make_test_scans.py   one synthetic head in every file format the app reads (reader tests)
```

## 1. Setup

```bash
pip install -r requirements.txt
```

Download the dataset from Kaggle and put the `kaggle_3m/` folder in the project root
(`kaggle_3m/<patient>/<patient>_<n>.tif` + `_mask.tif`).

## 2. Train (GPU: free Colab or Kaggle)

```bash
python train.py --data kaggle_3m                    # FLAIR-only model for the web app (default)
python train.py --data kaggle_3m --channels all     # the original 3-channel model
```

The **FLAIR-only** model (default, 40 epochs) is the one the web app uses, because a hospital
scan arrives as separate series and FLAIR is the one where these tumors show up best. It sees
each scan the way the app will: whole scan rescaled, head framed to 256×256 in millimetres,
z-scored over the head (`tumorseg/pipeline.py`), and it is trained with extra augmentation for
other scanners: 90° rotations and flips, zoom/rotation/shift, gamma (contrast), blur and
low-resolution, brightness and strong noise. `evaluate.py` then also reports Dice on the test
patients as other scanners might deliver them (16-bit, other contrast, rotated, 128/384/512 px,
noisy).

- Patients split 70 / 10 / 20 % (train / val / test, ~22 test patients) with `GroupShuffleSplit`;
  the split is saved to `results/split.json` and checked for overlap.
- ResNet-34 encoder pretrained on ImageNet, 1 (FLAIR) or 3 input channels, 1 output; Dice + BCE loss.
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

## 4. Web apps

### Brain tumor finder (the main app, `web/`)

A single page: drop a scan, wait a few seconds, see the tumor outlined in red.

- **Opens:** DICOM files or a whole folder (as on a hospital CD), a `.zip` of them, enhanced
  multi-frame DICOM, NIfTI (`.nii`, `.nii.gz`), or PNG/JPG/TIF pictures (one slice or a numbered
  series). Compressed DICOM (JPEG/JPEG 2000) is not supported yet: the page says so.
- **Finds the right series:** picks FLAIR, else T2, and lets you switch series. Sagittal or
  coronal acquisitions are resliced to axial.
- **Shows:** a verdict ("Possible tumor found" / "No tumor found"), which slices, the estimated
  volume in cm³ and largest cross-section (when the file has real dimensions), a slice viewer
  with the outline, and a download of the outlined image.
- **Private:** everything runs in the browser; nothing is uploaded.

Try it locally after exporting the model (section 5):

```bash
python scripts/deploy_space.py --dry-run
python -m http.server -d space_build
```

### Gradio research app (`app.py`)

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

## 5. Publish the app on GitHub Pages (free)

The brain tumor finder (`web/`) is a static page: the FLAIR model is exported to ONNX and runs in
the visitor's browser with ONNX Runtime Web, so there is no server and nothing is uploaded. The
live app is served from the `gh-pages` branch of this repository.

**1. Export the model** (from the folder where you trained; needs `checkpoints/best.pt` and `results/`):

```bash
python scripts/export_onnx.py --data <path to kaggle_3m>   # -> web_model/model.onnx (int8, ~25 MB) + model.json
```

It runs the test patients through the app's pipeline with PyTorch and with the ONNX model and
checks the masks agree; use `--precision fp32` if the agreement it reports is below ~0.98.

**2. Build the site and push it to the `gh-pages` branch:**

```bash
python scripts/deploy_space.py --dry-run          # builds the site folder space_build/
cd space_build && rm README.md && touch .nojekyll
git init -b gh-pages && git add -A && git commit -m "Update site"
git push -f https://github.com/<you>/<repo>.git gh-pages
```

`deploy_space.py --dry-run` only builds the folder (page, model, results). The live site also
includes three test patients as click-to-try examples:
`--data <kaggle_3m> --example-patients TCGA_HT_7686_19950629 TCGA_FG_7637_20000922 TCGA_CS_4941_19960909`
(only test patients are accepted, and the dataset licence requires attribution, see below).

**3. Once, in the repository:** Settings → Pages → Source "Deploy from a branch", branch
`gh-pages`, folder `/ (root)`. The app appears at `https://<you>.github.io/<repo>/`.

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

## Data and licence

The data is the [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
dataset (Buda et al., Computers in Biology and Medicine 2019; images from The Cancer Imaging
Archive / TCGA), licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The example scans on the website, the result figures and the trained model are derived from it
and shared under the same licence, for non-commercial use only.
