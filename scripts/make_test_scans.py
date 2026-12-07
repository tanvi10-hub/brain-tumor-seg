"""Write one synthetic head (with a tumor) in every format the app reads, to test the readers.

    python scripts/make_test_scans.py --out test_scans

test_scans/
  head.nii.gz                 NIfTI, RAS affine, 1 x 1 x 3 mm voxels
  dicom_axial/                FLAIR series, 16-bit with rescale slope, 512 x 512 at 0.5 mm,
                              files deliberately named out of order; plus a T1 series
  dicom_sagittal/             FLAIR acquired sagittally (must be resliced to axial)
  dicom.zip                   dicom_axial/ zipped
  dicom_multiframe.dcm        enhanced MR: the whole FLAIR series in one file, frames shuffled
  slice.png, slice.jpg        one axial slice as an ordinary picture
  truth.npz                   the expected axial volume and tumor mask (S,H,W)
Synthetic data only: not for reporting results.
"""
import argparse
import datetime
import os
import zipfile

import numpy as np


def make_head(s=24, n=256, dz=3.0, seed=0):
    """(S,H,W) axial FLAIR-like volume: rows anterior->posterior, cols patient right->left."""
    rng = np.random.default_rng(seed)
    z = (np.arange(s) - s / 2 + 0.5) * dz                       # mm, inferior -> superior
    y, x = np.mgrid[:n, :n] - n / 2 + 0.5                       # rows, cols in mm (1 mm pixels)
    vol = np.zeros((s, n, n), np.float32)
    tumor = np.zeros((s, n, n), bool)
    for k, zk in enumerate(z):
        r = np.sqrt(max(1 - (zk / 40) ** 2, 0.05))
        head = (x / (72 * r)) ** 2 + (y / (90 * r)) ** 2 < 1
        t = ((x - 28) ** 2 + (y + 20) ** 2 + (zk - 6) ** 2) < 20 ** 2   # patient's left, front
        d = ((x + 30) ** 2 + (y) ** 2) < 8 ** 2                           # small bright spot
        vol[k] = head * (80 + rng.normal(0, 12, head.shape)) + (head & t) * 110 + (head & d) * 70
        tumor[k] = head & t
    return np.clip(vol, 0, 255), tumor


def write_dicom(path, img, series_uid, desc, number, ipp, iop, spacing, thickness, slope=2.0,
                intercept=-100.0):
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = MRImageStorage, meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.SeriesInstanceUID, ds.StudyInstanceUID = "MR", series_uid, "1.2.3.4"
    ds.SeriesDescription, ds.InstanceNumber = desc, number
    ds.ImagePositionPatient = [float(v) for v in ipp]
    ds.ImageOrientationPatient = [float(v) for v in iop]
    ds.PixelSpacing, ds.SliceThickness = [float(spacing), float(spacing)], float(thickness)
    ds.Rows, ds.Columns = img.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
    ds.ContentDate = datetime.date.today().strftime("%Y%m%d")
    stored = np.clip(np.round((img - intercept) / slope), 0, 65535).astype(np.uint16)
    ds.PixelData = stored.tobytes()
    ds.save_as(path, enforce_file_format=True)


def write_multiframe(path, vol, frame_order, dz=3.0, slope=1.5):
    """Enhanced MR Image Storage: all frames in one file, geometry in functional groups."""
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    enhanced = "1.2.840.10008.5.1.4.1.1.4.1"
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = enhanced, generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = enhanced, meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.SeriesInstanceUID, ds.SeriesDescription = "MR", generate_uid(), "t2_tirm_tra_FLAIR"
    s, n, _ = vol.shape
    ds.NumberOfFrames, ds.Rows, ds.Columns = len(frame_order), n, n
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0

    def item(**kw):
        d = Dataset()
        for k, v in kw.items():
            setattr(d, k, v)
        return d
    shared = item(PlaneOrientationSequence=Sequence([item(ImageOrientationPatient=[1.0, 0, 0, 0, 1.0, 0])]),
                  PixelMeasuresSequence=Sequence([item(PixelSpacing=[1.0, 1.0], SliceThickness=dz)]),
                  PixelValueTransformationSequence=Sequence([item(RescaleSlope=slope, RescaleIntercept=0.0,
                                                                  RescaleType="US")]))
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    ds.PerFrameFunctionalGroupsSequence = Sequence([
        item(PlanePositionSequence=Sequence([item(ImagePositionPatient=[-127.5, -127.5, (k - s / 2 + 0.5) * dz])]))
        for k in frame_order])
    frames = [np.clip(np.round(vol[k] * 11.0 / slope), 0, 65535).astype(np.uint16) for k in frame_order]
    ds.PixelData = b"".join(f.tobytes() for f in frames)
    ds.save_as(path, enforce_file_format=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="test_scans")
    a = ap.parse_args()
    from pydicom.uid import generate_uid
    from scipy import ndimage as ndi
    import nibabel as nib
    from PIL import Image

    os.makedirs(a.out, exist_ok=True)
    vol, tumor = make_head()
    s, n, _ = vol.shape
    np.savez_compressed(os.path.join(a.out, "truth.npz"), volume=vol, tumor=tumor)

    # NIfTI: data[i, j, k] with i -> patient right (+x), j -> anterior (+y), k -> superior (+z)
    data = vol[:, ::-1, ::-1].transpose(2, 1, 0) * 7.0           # 7x: arbitrary scanner range
    nib.save(nib.Nifti1Image(data.astype(np.int16), np.diag([1.0, 1.0, 3.0, 1.0])),
             os.path.join(a.out, "head.nii.gz"))

    # axial DICOM, LPS: columns go to patient left (+x), rows to posterior (+y), z up
    d = os.path.join(a.out, "dicom_axial")
    os.makedirs(d, exist_ok=True)
    big = ndi.zoom(vol, (1, 2, 2), order=1) * 9.0                 # 512 x 512 at 0.5 mm
    uid, uid_t1 = generate_uid(), generate_uid()
    order = np.random.default_rng(1).permutation(s)
    for fileno, k in enumerate(order):
        ipp = [-128 + 0.25, -128 + 0.25, (k - s / 2 + 0.5) * 3.0]
        write_dicom(os.path.join(d, f"IM{fileno:04d}"), big[k], uid, "AX FLAIR", int(k + 1),
                    ipp, [1, 0, 0, 0, 1, 0], 0.5, 3.0)
        write_dicom(os.path.join(d, f"T1_{fileno:04d}.dcm"), 2000 - big[k] * 0.5, uid_t1,
                    "AX T1", int(k + 1), ipp, [1, 0, 0, 0, 1, 0], 0.5, 3.0)
    with zipfile.ZipFile(os.path.join(a.out, "dicom.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(d)):
            z.write(os.path.join(d, f), os.path.join("study", "dicom_axial", f))

    write_multiframe(os.path.join(a.out, "dicom_multiframe.dcm"), vol,
                     np.random.default_rng(2).permutation(s))

    # sagittal DICOM from a 1 mm isotropic copy: one image per left-right position
    iso = ndi.zoom(vol, (3, 1, 1), order=1)                       # (z, y, x) at 1 mm
    d = os.path.join(a.out, "dicom_sagittal")
    os.makedirs(d, exist_ok=True)
    uid_sag = generate_uid()
    for c in range(0, n, 2):                                      # every 2nd column: 2 mm apart
        # image rows: superior -> inferior (LPS z decreasing), columns: anterior -> posterior
        img = iso[::-1, :, c] * 9.0
        x_lps = -128 + 0.5 + c                                    # column c = patient right -> left
        ipp = [x_lps, -128 + 0.5, (iso.shape[0] - 1) / 2 + 0.5 - 0.5]
        write_dicom(os.path.join(d, f"SAG{c:04d}.dcm"), img, uid_sag, "SAG 3D FLAIR", c // 2 + 1,
                    ipp, [0, 1, 0, 0, 0, -1], 1.0, 2.0)

    k = int(np.argmax(tumor.sum(axis=(1, 2))))
    Image.fromarray(vol[k].astype(np.uint8)).save(os.path.join(a.out, "slice.png"))
    Image.fromarray(vol[k].astype(np.uint8)).convert("RGB").save(os.path.join(a.out, "slice.jpg"), quality=92)
    print(f"wrote test scans to {a.out}/ (tumor slice {k})")


if __name__ == "__main__":
    main()
