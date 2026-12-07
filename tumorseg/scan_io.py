"""Read an MRI scan from NIfTI, DICOM or ordinary images into axial slices.

Reference implementation for web/scan.js (which does the same in the browser). Every reader
returns a `Scan`: a (S,H,W) volume of axial slices ordered from the bottom of the head to the
top, with the front of the head at the top of each image and the patient's right on the left
(radiological convention), plus the voxel size in mm when the file says it.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


@dataclass
class Scan:
    volume: np.ndarray            # (S,H,W) float32, raw intensities
    spacing: tuple | None         # (slice, row, col) in mm, None if unknown (pictures)
    source: str                   # "nifti", "dicom" or "image"
    description: str = ""
    warnings: list = field(default_factory=list)


def orient(arr: np.ndarray, m: np.ndarray):
    """arr: 3D array; m: 3x3, column a = world step (RAS, mm) for one step along array axis a.
    Returns (S,H,W) axial slices (inferior -> superior, anterior at top, patient right on the
    left) and (slice, row, col) spacing."""
    m = np.asarray(m, float)
    s_ax = int(np.argmax(np.abs(m[2])))
    rest = [a for a in range(3) if a != s_ax]
    r_ax = max(rest, key=lambda a: abs(m[1, a]))
    c_ax = [a for a in rest if a != r_ax][0]
    vol = np.transpose(arr, (s_ax, r_ax, c_ax))
    if m[2, s_ax] < 0:
        vol = vol[::-1]
    if m[1, r_ax] > 0:
        vol = vol[:, ::-1]
    if m[0, c_ax] > 0:
        vol = vol[:, :, ::-1]
    spacing = tuple(float(np.linalg.norm(m[:, a])) for a in (s_ax, r_ax, c_ax))
    return np.ascontiguousarray(vol, dtype=np.float32), spacing


def read_nifti(path) -> Scan:
    import nibabel as nib
    img = nib.load(path)
    data = np.asarray(img.dataobj, dtype=np.float32)   # applies scl_slope / scl_inter
    if data.ndim == 4:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"expected a 3D scan, got shape {data.shape}")
    vol, spacing = orient(data, img.affine[:3, :3])
    return Scan(vol, spacing, "nifti", os.path.basename(str(path)))


def _dicom_series(paths):
    """{key: [datasets]}: single-frame files grouped by series; each multi-frame file alone."""
    import pydicom
    series = {}
    for p in paths:
        try:
            ds = pydicom.dcmread(p)
            _ = ds.pixel_array
        except Exception:
            continue
        key = str(ds.get("SeriesInstanceUID", ""))
        if int(ds.get("NumberOfFrames", 1) or 1) > 1:
            key += "#" + p
        series.setdefault(key, []).append(ds)
    return series


class _Frame:
    """One frame of an enhanced multi-frame DICOM, looking like a single-frame dataset."""

    def __init__(self, ds, i, pixels):
        shared = ds.SharedFunctionalGroupsSequence[0] if "SharedFunctionalGroupsSequence" in ds else None
        per = ds.PerFrameFunctionalGroupsSequence[i]

        def find(seq_name, attr):
            for group in (per, shared):
                if group is not None and seq_name in group and attr in group[seq_name][0]:
                    return group[seq_name][0][attr].value
            return None
        self.attrs = {
            "ImagePositionPatient": find("PlanePositionSequence", "ImagePositionPatient"),
            "ImageOrientationPatient": find("PlaneOrientationSequence", "ImageOrientationPatient"),
            "PixelSpacing": find("PixelMeasuresSequence", "PixelSpacing"),
            "SliceThickness": find("PixelMeasuresSequence", "SliceThickness"),
            "RescaleSlope": find("PixelValueTransformationSequence", "RescaleSlope"),
            "RescaleIntercept": find("PixelValueTransformationSequence", "RescaleIntercept"),
            "SeriesDescription": ds.get("SeriesDescription", ""),
            "ProtocolName": ds.get("ProtocolName", ""), "InstanceNumber": i + 1,
        }
        self.attrs = {k: v for k, v in self.attrs.items() if v is not None}
        self.pixel_array = pixels

    def __contains__(self, k):
        return k in self.attrs

    def get(self, k, default=None):
        return self.attrs.get(k, default)

    def __getattr__(self, k):
        if k in ("attrs", "pixel_array"):
            raise AttributeError(k)
        try:
            return self.attrs[k]
        except KeyError:
            raise AttributeError(k)


def _expand_frames(slices):
    if len(slices) == 1 and int(slices[0].get("NumberOfFrames", 1) or 1) > 1:
        ds = slices[0]
        px = ds.pixel_array
        return [_Frame(ds, i, px[i]) for i in range(px.shape[0])]
    return slices


def series_label(ds) -> str:
    return str(ds.get("SeriesDescription", "") or ds.get("ProtocolName", "") or "Series")


def pick_series(labels_counts):
    """Index of the series to analyse first: FLAIR, else T2, else the one with most slices."""
    for pattern in (r"flair", r"t2"):
        for i, (label, _) in enumerate(labels_counts):
            if re.search(pattern, label, re.I):
                return i
    return int(np.argmax([n for _, n in labels_counts]))


def dicom_to_scan(slices) -> Scan:
    slices = _expand_frames(slices)
    ds0 = slices[0]
    warnings = []
    if "ImageOrientationPatient" in ds0 and "ImagePositionPatient" in ds0:
        iop = np.array(ds0.ImageOrientationPatient, float)
        normal = np.cross(iop[:3], iop[3:])
        slices = sorted(slices, key=lambda d: float(np.dot(normal, np.array(d.ImagePositionPatient, float))))
        pos = np.array([np.array(d.ImagePositionPatient, float) for d in slices])
        step = (pos[-1] - pos[0]) / (len(slices) - 1) if len(slices) > 1 else \
            normal * float(ds0.get("SliceThickness", 1.0) or 1.0)
        ps = [float(v) for v in ds0.get("PixelSpacing", [1.0, 1.0])]
        m_lps = np.stack([step, iop[3:] * ps[0], iop[:3] * ps[1]], axis=1)  # axes: slice, row, col
        m = m_lps * np.array([[-1], [-1], [1]])                              # LPS -> RAS
        known = "PixelSpacing" in ds0
    else:
        slices = sorted(slices, key=lambda d: int(d.get("InstanceNumber", 0)))
        # unknown geometry: keep slices as stored (axis 0 = slices, rows and columns unflipped)
        m, known = np.array([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]), False
        warnings.append("This DICOM has no position information; slices are ordered by number.")
    arr = np.stack([d.pixel_array.astype(np.float32) * float(d.get("RescaleSlope", 1) or 1)
                    + float(d.get("RescaleIntercept", 0) or 0) for d in slices])
    if arr.ndim == 4:                       # colour DICOM: average the channels
        arr = arr.mean(-1)
    vol, spacing = orient(arr, m)
    return Scan(vol, spacing if known else None, "dicom", series_label(ds0), warnings)


def to_gray(rgb: np.ndarray, is_tif: bool) -> np.ndarray:
    """Pictures: grey stays grey; a 3-channel kaggle_3m .tif gives its FLAIR (middle) channel."""
    if rgb.ndim == 2:
        return rgb.astype(np.float32)
    rgb = rgb[..., :3].astype(np.float32)
    if np.mean(np.abs(rgb[..., 0] - rgb[..., 1]) + np.abs(rgb[..., 1] - rgb[..., 2])) < 2:
        return rgb[..., 0]
    if is_tif:
        return rgb[..., 1]
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def slice_number(name):
    nums = re.findall(r"\d+", os.path.basename(name))
    return int(nums[-1]) if nums else 0


def read_images(paths) -> Scan:
    from skimage.io import imread
    paths = sorted((p for p in paths if "_mask" not in os.path.basename(p)), key=slice_number)
    sl = [to_gray(imread(p), p.lower().endswith((".tif", ".tiff"))) for p in paths]
    if len({s.shape for s in sl}) > 1:
        raise ValueError("all images of a scan must have the same size")
    return Scan(np.stack(sl), None, "image", os.path.basename(paths[0]) if len(paths) == 1 else
                f"{len(paths)} images")


def read_scan(paths) -> list:
    """Any mix of files -> list of Scans (one per DICOM series, NIfTI file, or the images)."""
    paths = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += [os.path.join(r, f) for r, _, fs in os.walk(p) for f in fs]
        else:
            files.append(p)
    scans = [read_nifti(p) for p in files if p.lower().endswith((".nii", ".nii.gz"))]
    images = [p for p in files if p.lower().endswith(IMAGE_EXT)]
    if images:
        scans.append(read_images(images))
    others = [p for p in files if not p.lower().endswith((".nii", ".nii.gz") + IMAGE_EXT)]
    for sl in _dicom_series(others).values():
        scans.append(dicom_to_scan(sl))
    if not scans:
        raise ValueError("no MRI scan found (supported: DICOM, NIfTI .nii/.nii.gz, PNG/JPG/TIF)")
    return scans
