"""Deploy the demo to a Hugging Face Space.

Default: a FREE static Space. The model runs in the visitor's browser (ONNX Runtime Web), so
there is no server. Export the model first, then deploy, from the folder where you trained:

    !python scripts/export_onnx.py --data <kaggle_3m>      # -> web_model/model.onnx
    from huggingface_hub import notebook_login; notebook_login()   # WRITE token
    !python scripts/deploy_space.py --name brain-tumor-seg

--gradio deploys the full Python/Gradio app instead (Hugging Face requires PRO for that).
--examples 4 --data <kaggle_3m> bundles the largest-tumor slice of 4 test patients as
click-to-try examples. Check the dataset's license before publishing slices.
--dry-run only builds the folder (default: space_build/) without uploading.
"""
import argparse
import json
import os
import shutil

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
               "tumorseg/model.py", "tumorseg/viz.py"]
STATIC_CODE = {"web/index.html": "index.html", "web/app.js": "app.js", "web/style.css": "style.css"}
RESULTS = ["results/summary.json", "results/per_patient.csv", "results/worst_cases.png"]
DEFAULT_GITHUB = "https://github.com/tanvi10-hub/brain-tumor-seg"

DESCRIPTION = """# Brain tumor segmentation from MRI

U-Net (ResNet-34 encoder) that outlines lower-grade gliomas in brain MRI slices, trained on the
LGG MRI Segmentation dataset (Buda et al.) with patient-level splits and evaluated per patient on
22 held-out patients. Upload a 3-channel slice (pre-contrast, FLAIR, post-contrast), such as a
`.tif` from the dataset's `kaggle_3m` folder, to see the tumor outlined in red.

Code, training and full results: {github}

Research demo only, not a medical device.
"""


def front_matter(title, sdk, extra=""):
    # read by Hugging Face to configure the Space
    return (f"---\ntitle: {title}\nemoji: 🧠\ncolorFrom: red\ncolorTo: gray\nsdk: {sdk}\n{extra}"
            f"pinned: false\nshort_description: U-Net brain tumor segmentation on MRI (LGG dataset)\n---\n\n")


def pick_examples(data_dir, split_path, n, patients=None):
    """Largest-tumor slice (+ mask) of the chosen (or first n) test patients: [(image, mask, patient)]."""
    from skimage.io import imread
    test = json.load(open(split_path))["test"]
    if patients:
        unknown = [p for p in patients if p not in test]
        if unknown:
            raise SystemExit(f"not test patients (would leak training data): {unknown}")
    out = []
    for p in (patients or test[:n]):
        folder = os.path.join(data_dir, p)
        masks = [f for f in os.listdir(folder) if f.endswith("_mask.tif")]
        best = max(masks, key=lambda f: (imread(os.path.join(folder, f)) > 127).sum())
        out.append((os.path.join(folder, best.replace("_mask", "")), os.path.join(folder, best), p))
    return out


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
    if a.examples:
        listing = []
        for img, mask, patient in pick_examples(a.data, "results/split.json", a.examples, a.example_patients):
            copy(img, build, "examples/" + os.path.basename(img))
            copy(mask, build, "examples/" + os.path.basename(mask))
            listing.append({"label": "_".join(patient.split("_")[:3]), "image": os.path.basename(img),
                            "mask": os.path.basename(mask)})
        json.dump(listing, open(os.path.join(build, "examples", "examples.json"), "w"), indent=2)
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
    ap.add_argument("--title", default="Brain Tumor Segmentation")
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
                      commit_message="Deploy brain tumor segmentation demo")
    print(f"\nDone: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
