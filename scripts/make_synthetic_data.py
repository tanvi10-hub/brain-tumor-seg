"""Create a tiny fake dataset in the kaggle_3m layout, to smoke-test the pipeline and app
without downloading the real data. NOT for reporting results.

    python scripts/make_synthetic_data.py --out data_synthetic --patients 12
"""
import argparse
import os

import numpy as np
from skimage.io import imsave


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synthetic")
    ap.add_argument("--patients", type=int, default=12)
    ap.add_argument("--slices", type=int, default=20)
    ap.add_argument("--size", type=int, default=256)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:a.size, :a.size]
    c = a.size / 2
    for p in range(a.patients):
        pid = f"TCGA_SY_{1000 + p}_20000101"
        os.makedirs(os.path.join(a.out, pid), exist_ok=True)
        tx, ty = rng.uniform(c - 50, c + 50, 2)
        tr = rng.uniform(12, 30)
        gain = rng.uniform(0.8, 1.2)                       # scanner differences between patients
        for s in range(1, a.slices + 1):
            z = (s - a.slices / 2) / (a.slices / 2)        # -1 .. 1, brain smaller at top/bottom
            br = 0.38 * a.size * np.sqrt(max(1 - z ** 2, 0.05))
            brain = ((xx - c) / br) ** 2 + ((yy - c) / (br * 1.2)) ** 2 < 1
            r = tr * np.sqrt(max(1 - (z / 0.45) ** 2, 0))  # tumor only in middle slices
            tumor = brain & (((xx - tx) ** 2 + (yy - ty) ** 2) < r ** 2) if r > 0 else np.zeros_like(brain)
            img = np.zeros((a.size, a.size, 3), np.float32)
            for ch, (base, tum) in enumerate([(70, 85), (80, 190), (75, 120)]):
                img[..., ch] = brain * (base + rng.normal(0, 12, brain.shape)) + tumor * (tum - base)
            img[..., 1] += brain * (((xx - c + 30) ** 2 + (yy - c) ** 2) < 64) * 70  # bright distractor
            img = np.clip(img * gain, 0, 255).astype(np.uint8)
            imsave(os.path.join(a.out, pid, f"{pid}_{s}.tif"), img, check_contrast=False)
            imsave(os.path.join(a.out, pid, f"{pid}_{s}_mask.tif"),
                   (tumor * 255).astype(np.uint8), check_contrast=False)
    print(f"wrote {a.patients} patients x {a.slices} slices to {a.out}/")


if __name__ == "__main__":
    main()
