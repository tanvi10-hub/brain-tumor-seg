"""Deploy the demo to a Hugging Face Space.

Default: a FREE static Space. The model runs in the visitor's browser (ONNX Runtime Web), so
there is no server. Export the model first, then deploy, from the folder where you trained:

    !python scripts/export_onnx.py --data <kaggle_3m>      # -> web_model/model.onnx + model.json
    from huggingface_hub import notebook_login; notebook_login()   # WRITE token
    !python scripts/deploy_space.py --name brain-tumor-seg

--gradio deploys the full Python/Gradio app instead (Hugging Face requires PRO for that).
--examples 4 --data <kaggle_3m> bundles the FLAIR scans (all slices, as PNG) of 4 held-out test
patients as click-to-try examples. Check the dataset's license before publishing them.
--dry-run only builds the folder (default: space_build/) without uploading.
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tumorseg.data import slice_number  # noqa: E402

GRADIO_REQUIREMENTS = """\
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
GRADIO_CODE = ["app.py", "tumorseg/__init__.py", "tumorseg/data.py", "tumorseg/metrics.py",
               "tumorseg/model.py", "tumorseg/pipeline.py", "tumorseg/viz.py"]
STATIC_CODE = {"web/index.html": "index.html", "web/app.js": "app.js", "web/scan.js": "scan.js",
               "web/style.css": "style.css"}
RESULTS = ["results/summary.json", "results/per_patient.csv", "results/worst_cases.png"]
DEFAULT_GITHUB = "https://github.com/tanvi10-hub/brain-tumor-seg"

DESCRIPTION = """# Brain tumor finder for MRI scans

Open a brain MRI scan (DICOM files or folder, a .zip of them, NIfTI .nii/.nii.gz, or a PNG/JPG
picture) and a U-Net outlines the tumor in red, slice by slice, with an estimated size. It runs
entirely in the browser: scans are never uploaded.

The network (ResNet-34 encoder) reads the FLAIR sequence and was trained on the LGG MRI
Segmentation dataset (Buda et al.) with patient-level splits, evaluated per patient on 22
held-out patients, with augmentation for other scanners' resolutions, contrasts and noise.

Code, training and full results: {github}

Research demo only, not a medical device.
"""


def front_matter(title, sdk, extra=""):
    # read by Hugging Face to configure the Space
    return (f"---\ntitle: {title}\nemoji: 🧠\ncolorFrom: red\ncolorTo: gray\nsdk: {sdk}\n{extra}"
            f"pinned: false\nshort_description: Outline brain tumors in MRI scans, in your browser\n---\n\n")


def check_test_patients(split_path, n, patients=None):
    """The chosen (or first n) TEST patients: examples must never come from training data."""
    test = json.load(open(split_path))["test"]
    unknown = [p for p in (patients or []) if p not in test]
    if unknown:
        raise SystemExit(f"not test patients (would leak training data): {unknown}")
    return patients or test[:n]


def pick_examples(data_dir, split_path, n, patients=None):
    """Largest-tumor slice (+ mask) of the chosen test patients: [(image, mask, patient)] (Gradio)."""
    from skimage.io import imread
    out = []
    for p in check_test_patients(split_path, n, patients):
        folder = os.path.join(data_dir, p)
        masks = [f for f in os.listdir(folder) if f.endswith("_mask.tif")]
        best = max(masks, key=lambda f: (imread(os.path.join(folder, f)) > 127).sum())
        out.append((os.path.join(folder, best.replace("_mask", "")), os.path.join(folder, best), p))
    return out


def write_scan_examples(data_dir, split_path, n, patients, build):
    """Each chosen test patient's FLAIR scan as numbered grey PNGs + examples/examples.json."""
    from PIL import Image
    from tumorseg.data import FLAIR, read_image
    listing = []
    for p in check_test_patients(split_path, n, patients):
        short = "_".join(p.split("_")[:3])
        os.makedirs(os.path.join(build, "examples", short), exist_ok=True)
        folder = os.path.join(data_dir, p)
        images = sorted((os.path.join(folder, f) for f in os.listdir(folder)
                         if f.endswith(".tif") and not f.endswith("_mask.tif")), key=slice_number)
        files = []
        for img_path in images:
            name = f"examples/{short}/{short}_{slice_number(img_path)}.png"
            Image.fromarray(read_image(img_path)[..., FLAIR]).save(os.path.join(build, name))
            files.append(name)
        listing.append({"label": f"Patient {short.split('_')[-1]}", "files": files})
    json.dump(listing, open(os.path.join(build, "examples", "examples.json"), "w"), indent=2)


def copy(src, build, dst):
    os.makedirs(os.path.join(build, os.path.dirname(dst)), exist_ok=True)
    shutil.copy2(src, os.path.join(build, dst))


def build_static(a, build):
    if not os.path.exists(a.model):
        raise SystemExit(f"{a.model} not found. Run first:  python scripts/export_onnx.py --data <kaggle_3m>")
    for src, dst in STATIC_CODE.items():
        copy(src, build, dst)
    if a.github != DEFAULT_GITHUB:
        p = os.path.join(build, "index.html")
        open(p, "w").write(open(p).read().replace(DEFAULT_GITHUB, a.github))
    copy(a.model, build, "model.onnx")
    meta = os.path.join(os.path.dirname(a.model), "model.json")
    if not os.path.exists(meta):
        raise SystemExit(f"{meta} not found: re-run scripts/export_onnx.py with the FLAIR model")
    copy(meta, build, "model.json")
    if a.examples:
        write_scan_examples(a.data, "results/split.json", a.examples, a.example_patients, build)
    with open(os.path.join(build, "README.md"), "w") as f:
        f.write(front_matter(a.title, "static", "app_file: index.html\n") + DESCRIPTION.format(github=a.github))


def build_gradio(a, build):
    import gradio
    for f in GRADIO_CODE + ["checkpoints/best.pt"]:
        copy(f, build, f)
    if a.examples:
        for img, mask, _ in pick_examples(a.data, "results/split.json", a.examples, a.example_patients):
            copy(img, build, "examples/" + os.path.basename(img))
            copy(mask, build, "examples/" + os.path.basename(mask))
    with open(os.path.join(build, "requirements.txt"), "w") as f:
        f.write(GRADIO_REQUIREMENTS)
    with open(os.path.join(build, "README.md"), "w") as f:
        f.write(front_matter(a.title, "gradio", f"sdk_version: {gradio.__version__}\napp_file: app.py\n")
                + DESCRIPTION.format(github=a.github))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="brain-tumor-seg", help="Space name (under your account)")
    ap.add_argument("--title", default="Brain Tumor Finder")
    ap.add_argument("--github", default=DEFAULT_GITHUB)
    ap.add_argument("--gradio", action="store_true", help="full Gradio app (needs Hugging Face PRO)")
    ap.add_argument("--model", default="web_model/model.onnx", help="ONNX model for the static app")
    ap.add_argument("--examples", type=int, default=0, help="bundle N example slices (needs --data)")
    ap.add_argument("--example-patients", nargs="+", default=None,
                    help="test patient IDs to use as examples (implies --examples)")
    ap.add_argument("--data", default="kaggle_3m")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--build-dir", default="space_build")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.example_patients:
        a.examples = len(a.example_patients)

    build = a.build_dir
    shutil.rmtree(build, ignore_errors=True)
    (build_gradio if a.gradio else build_static)(a, build)
    for r in RESULTS:
        if os.path.exists(r):
            copy(r, build, r)

    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(build) for f in fs)
    print(f"built {build}/ ({size / 1e6:.0f} MB, {'gradio' if a.gradio else 'static'} Space):")
    for r, _, fs in sorted(os.walk(build)):
        for f in sorted(fs):
            print("  ", os.path.relpath(os.path.join(r, f), build))
    if a.dry_run:
        return

    from huggingface_hub import HfApi
    api = HfApi()
    repo_id = f"{api.whoami()['name']}/{a.name}"
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio" if a.gradio else "static",
                    private=a.private, exist_ok=True)
    api.upload_folder(folder_path=build, repo_id=repo_id, repo_type="space",
                      commit_message="Deploy brain tumor finder", delete_patterns=["examples/**"])
    print(f"\nDone: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
