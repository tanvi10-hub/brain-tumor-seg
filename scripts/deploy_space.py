"""Deploy the web app to a free Hugging Face Space (Gradio, CPU).

Run from the project folder, where checkpoints/best.pt and results/ already exist (e.g. in the
Kaggle notebook you trained in), after logging in with a WRITE token:

    from huggingface_hub import notebook_login; notebook_login()
    !python scripts/deploy_space.py --name brain-tumor-seg

Optional: --examples 4 --data <kaggle_3m> bundles the largest-tumor slice of 4 test patients so
visitors can click an example. Check the dataset's license before publishing slices.
--dry-run only builds the folder (default: space_build/) without uploading.
"""
import argparse
import os
import shutil


SPACE_REQUIREMENTS = """\
--extra-index-url https://download.pytorch.org/whl/cpu
torch
torchvision
segmentation-models-pytorch
scikit-image
scikit-learn
scipy
numpy
pandas
pillow
"""

CODE = ["app.py", "tumorseg/__init__.py", "tumorseg/data.py", "tumorseg/metrics.py",
        "tumorseg/model.py", "tumorseg/viz.py"]
RESULTS = ["results/summary.json", "results/per_patient.csv", "results/worst_cases.png"]


def space_readme(title, sdk_version, github_url):
    # front matter is read by Hugging Face to configure the Space
    return f"""---
title: {title}
emoji: 🧠
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: {sdk_version}
app_file: app.py
pinned: false
short_description: U-Net brain tumor segmentation on MRI (LGG dataset)
---

# Brain tumor segmentation from MRI

U-Net (ResNet-34 encoder) that outlines lower-grade gliomas in brain MRI slices, trained on the
LGG MRI Segmentation dataset (Buda et al.) with patient-level splits and evaluated per patient on
22 held-out patients. Upload a 3-channel slice (pre-contrast, FLAIR, post-contrast), such as a
`.tif` from the dataset's `kaggle_3m` folder, to see the tumor outlined in red.

Code, training and full results: {github_url}

Research demo only, not a medical device.
"""


def pick_examples(data_dir, split_path, n):
    """Largest-tumor slice (+ mask) of the first n test patients."""
    import json
    from skimage.io import imread
    test = json.load(open(split_path))["test"]
    out = []
    for p in test[:n]:
        folder = os.path.join(data_dir, p)
        masks = [f for f in os.listdir(folder) if f.endswith("_mask.tif")]
        best = max(masks, key=lambda f: (imread(os.path.join(folder, f)) > 127).sum())
        out += [os.path.join(folder, best), os.path.join(folder, best.replace("_mask", ""))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="brain-tumor-seg", help="Space name (under your account)")
    ap.add_argument("--title", default="Brain Tumor Segmentation")
    ap.add_argument("--github", default="https://github.com/tanvi10-hub/brain-tumor-seg")
    ap.add_argument("--examples", type=int, default=0, help="bundle N example slices (needs --data)")
    ap.add_argument("--data", default="kaggle_3m")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--build-dir", default="space_build")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    missing = [f for f in CODE + ["checkpoints/best.pt"] if not os.path.exists(f)]
    if missing:
        raise SystemExit(f"Run from the project folder; missing: {missing}")

    import gradio
    build = a.build_dir
    shutil.rmtree(build, ignore_errors=True)
    for f in CODE + ["checkpoints/best.pt"] + [r for r in RESULTS if os.path.exists(r)]:
        os.makedirs(os.path.join(build, os.path.dirname(f)), exist_ok=True)
        shutil.copy2(f, os.path.join(build, f))
    if a.examples:
        os.makedirs(os.path.join(build, "examples"), exist_ok=True)
        for f in pick_examples(a.data, "results/split.json", a.examples):
            shutil.copy2(f, os.path.join(build, "examples", os.path.basename(f)))
    with open(os.path.join(build, "requirements.txt"), "w") as f:
        f.write(SPACE_REQUIREMENTS)
    with open(os.path.join(build, "README.md"), "w") as f:
        f.write(space_readme(a.title, gradio.__version__, a.github))

    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(build) for f in fs)
    print(f"built {build}/ ({size / 1e6:.0f} MB, gradio {gradio.__version__}):")
    for r, _, fs in sorted(os.walk(build)):
        for f in sorted(fs):
            print("  ", os.path.relpath(os.path.join(r, f), build))
    if a.dry_run:
        return

    from huggingface_hub import HfApi
    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{a.name}"
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", private=a.private, exist_ok=True)
    api.upload_folder(folder_path=build, repo_id=repo_id, repo_type="space",
                      commit_message="Deploy brain tumor segmentation app")
    print(f"\nDone. The Space builds for a few minutes, then runs at:\n"
          f"  https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
