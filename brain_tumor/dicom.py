"""DICOM slices -> 8-bit grayscale, the same way in Python and in the browser
(web/js/dicom.js; the parity test compares them).

    stored values (pydicom; compressed syntaxes via pylibjpeg)
      -> value * RescaleSlope + RescaleIntercept
      -> the file's first window (WindowCenter / WindowWidth, VOILUTFunction
         LINEAR, LINEAR_EXACT or SIGMOID, as in DICOM PS3.3 C.11.2.1.2),
         or, without a window, the frame's own minimum..maximum
      -> inverted for MONOCHROME1
      -> floor(y + 0.5), clipped to 0..255

Multi-frame files give their middle frame unless `frame` is set. Colour
images (3 samples) are converted like any RGB image. Patient fields are
never read into the returned info.
"""
import os

import numpy as np
from PIL import Image

DICOM_EXTS = (".dcm", ".dicom")


def is_dicom(path):
    """True for a .dcm / .dicom name or the 'DICM' marker after the preamble."""
    if str(path).lower().endswith(DICOM_EXTS):
        return True
    try:
        with open(path, "rb") as f:
            head = f.read(132)
    except OSError:
        return False
    return len(head) == 132 and head[128:132] == b"DICM"


def apply_window(v, center, width, function="LINEAR"):
    """DICOM VOI window of float values -> [0, 255] floats."""
    v = np.asarray(v, dtype=np.float64)
    c, w = float(center), float(width)
    f = (function or "LINEAR").upper()
    if f == "SIGMOID":
        return 255.0 / (1.0 + np.exp(-4.0 * (v - c) / w))
    if f == "LINEAR_EXACT":
        y = ((v - c) / w + 0.5) * 255.0
        return np.where(v <= c - w / 2, 0.0, np.where(v > c + w / 2, 255.0, y))
    lo, hi = c - 0.5 - (w - 1) / 2, c - 0.5 + (w - 1) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        y = ((v - (c - 0.5)) / (w - 1) + 0.5) * 255.0
    return np.where(v <= lo, 0.0, np.where(v > hi, 255.0, y))


def _first(value):
    """First number of a DICOM DS value (single or multi-valued), or None."""
    if value is None:
        return None
    if not isinstance(value, (str, bytes, int, float)) and hasattr(value, "__getitem__"):
        if len(value) == 0:
            return None
        value = value[0]
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def to_gray_array(values, slope=1.0, intercept=0.0, window=None, function="LINEAR",
                  monochrome1=False):
    """Stored values (2-D) -> uint8 array, by the rules in the module docstring."""
    v = np.asarray(values, dtype=np.float64) * float(slope) + float(intercept)
    if window is not None:
        y = apply_window(v, window[0], window[1], function)
    else:
        mn, mx = float(v.min()), float(v.max())
        y = (v - mn) / (mx - mn) * 255.0 if mx > mn else np.zeros_like(v)
    if monochrome1:
        y = 255.0 - y
    return np.clip(np.floor(y + 0.5), 0, 255).astype(np.uint8)


def window_of(ds):
    """(center, width) of the first window, or None if absent or unusable."""
    c, w = _first(ds.get("WindowCenter")), _first(ds.get("WindowWidth"))
    if c is None or w is None:
        return None
    f = str(ds.get("VOILUTFunction", "LINEAR") or "LINEAR").upper()
    if (f == "LINEAR" and w < 1) or w <= 0:
        return None
    return (c, w)


def _read(path):
    """pydicom dataset; files without the meta header are read too (forced),
    their transfer syntax taken from how pydicom parsed them."""
    import pydicom  # optional dependency
    from pydicom.uid import ExplicitVRBigEndian, ExplicitVRLittleEndian, ImplicitVRLittleEndian

    ds = pydicom.dcmread(path, force=True)
    if "TransferSyntaxUID" not in ds.file_meta:
        implicit, little = ds.original_encoding
        ds.file_meta.TransferSyntaxUID = (ImplicitVRLittleEndian if implicit else
                                          ExplicitVRLittleEndian if little else ExplicitVRBigEndian)
    return ds


def dicom_to_gray(path, frame=None):
    """(PIL "L" image, info) for one frame of a DICOM file."""
    ds = _read(path)
    if "PixelData" not in ds or "Rows" not in ds:
        raise ValueError(f"{path} holds no image (no Pixel Data)")
    n = int(ds.get("NumberOfFrames", 1) or 1)
    k = n // 2 if frame is None else int(frame)
    if not 0 <= k < n:
        raise ValueError(f"frame {k} out of range: the file has {n} frame(s)")
    arr = ds.pixel_array
    if n > 1:
        arr = arr[k]
    spp = int(ds.get("SamplesPerPixel", 1))
    photometric = str(ds.get("PhotometricInterpretation", "MONOCHROME2"))
    info = {"frames": n, "frame": k, "modality": str(ds.get("Modality", "")),
            "series": str(ds.get("SeriesDescription", "")),
            "photometric": photometric, "rows": int(ds.Rows), "columns": int(ds.Columns),
            "transfer_syntax": str(ds.file_meta.get("TransferSyntaxUID", "")),
            "window": None, "colour": False}
    if spp == 3:
        if arr.dtype != np.uint8:
            raise ValueError("16-bit colour DICOM images are not supported")
        info["colour"] = True
        return Image.fromarray(np.ascontiguousarray(arr), "RGB").convert("L"), info
    win = window_of(ds)
    info["window"] = win
    g = to_gray_array(arr, ds.get("RescaleSlope", 1) or 1, ds.get("RescaleIntercept", 0) or 0,
                      win, str(ds.get("VOILUTFunction", "LINEAR") or "LINEAR"),
                      photometric == "MONOCHROME1")
    return Image.fromarray(g, "L"), info


def dicom_to_rgb(path, frame=None):
    """The frame as an RGB image when it is a colour DICOM, else None (for the
    colour check)."""
    ds = _read(path)
    if int(ds.get("SamplesPerPixel", 1)) != 3:
        return None
    n = int(ds.get("NumberOfFrames", 1) or 1)
    arr = ds.pixel_array
    if n > 1:
        arr = arr[n // 2 if frame is None else int(frame)]
    return Image.fromarray(np.ascontiguousarray(arr), "RGB")


__all__ = ["DICOM_EXTS", "is_dicom", "apply_window", "to_gray_array", "window_of",
           "dicom_to_gray", "dicom_to_rgb"]

if __name__ == "__main__":  # pragma: no cover
    import sys
    img, inf = dicom_to_gray(sys.argv[1])
    print(inf)
    img.save(os.path.splitext(sys.argv[1])[0] + "_gray.png")
