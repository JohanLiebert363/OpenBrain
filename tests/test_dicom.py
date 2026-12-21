import os

import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom")
from pydicom.data import get_testdata_file  # noqa: E402

from brain_tumor import dicom as D  # noqa: E402
from brain_tumor.data import load_grayscale  # noqa: E402


# Extra test files (pydicom-data) live on D:, never downloaded by the tests.
EXTRA = os.environ.get("OPENBRAIN_DICOM_TEST_DIR", "D:/OpenBrainData/dicom_test/pydicom_data")


def _mr():
    return get_testdata_file("MR_small.dcm", download=False)


def _extra(name):
    p = os.path.join(EXTRA, name)
    if not os.path.exists(p):
        pytest.skip(f"{name} not in {EXTRA}")
    return p


def test_window_linear_follows_dicom_standard():
    v = np.array([-100.0, 39.5, 40.0, 50.0, 60.5, 200.0])
    y = D.apply_window(v, center=50.0, width=21.0, function="LINEAR")
    # c - 0.5 = 49.5, (w - 1) / 2 = 10 -> 0 at <= 39.5, 255 above 59.5
    assert y[0] == 0 and y[1] == 0 and y[-1] == 255 and y[-2] == 255
    assert y[3] == pytest.approx(((50 - 49.5) / 20 + 0.5) * 255)


def test_window_linear_exact_and_sigmoid():
    v = np.array([40.0, 50.0, 60.0])
    assert D.apply_window(v, 50.0, 20.0, "LINEAR_EXACT")[1] == pytest.approx(127.5)
    s = D.apply_window(v, 50.0, 20.0, "SIGMOID")
    assert s[1] == pytest.approx(127.5) and s[0] < s[1] < s[2]


def test_mr_small_uses_its_window():
    img, info = D.dicom_to_gray(_mr())
    assert img.mode == "L" and img.size == (64, 64)
    assert info["window"] is not None and info["frames"] == 1
    assert info["modality"] == "MR"
    a = np.asarray(img)
    assert a.min() >= 0 and a.max() <= 255 and a.std() > 5


def test_patient_fields_never_returned():
    _, info = D.dicom_to_gray(_mr())
    for k in info:
        assert "patient" not in k.lower() and "name" not in k.lower()
    flat = " ".join(str(v) for v in info.values()).lower()
    ds = pydicom.dcmread(_mr())
    if str(ds.get("PatientName", "")).strip():
        assert str(ds.PatientName).lower() not in flat


def test_no_window_uses_min_max(tmp_path):
    ds = pydicom.dcmread(_mr())
    for kw in ("WindowCenter", "WindowWidth"):
        if kw in ds:
            delattr(ds, kw)
    p = tmp_path / "nowin.dcm"
    ds.save_as(p)
    img, info = D.dicom_to_gray(str(p))
    a = np.asarray(img)
    assert info["window"] is None and a.min() == 0 and a.max() == 255


def test_monochrome1_is_inverted(tmp_path):
    ds = pydicom.dcmread(_mr())
    base = np.asarray(D.dicom_to_gray(_mr())[0]).astype(int)
    ds.PhotometricInterpretation = "MONOCHROME1"
    p = tmp_path / "m1.dcm"
    ds.save_as(p)
    inv = np.asarray(D.dicom_to_gray(str(p))[0]).astype(int)
    assert np.array_equal(inv, 255 - base)


def test_rescale_is_applied(tmp_path):
    ds = pydicom.dcmread(_mr())
    for kw in ("WindowCenter", "WindowWidth"):
        if kw in ds:
            delattr(ds, kw)
    ds.RescaleSlope, ds.RescaleIntercept = -1, 0  # flips the order of values
    p = tmp_path / "rs.dcm"
    ds.save_as(p)
    flipped = np.asarray(D.dicom_to_gray(str(p))[0]).astype(int)
    for kw in ("RescaleSlope", "RescaleIntercept"):
        delattr(ds, kw)
    ds.save_as(p)
    plain = np.asarray(D.dicom_to_gray(str(p))[0]).astype(int)
    assert np.abs(flipped - (255 - plain)).max() <= 1


def test_multiframe_defaults_to_middle_frame():
    p = _extra("emri_small.dcm")
    _, info = D.dicom_to_gray(p)
    assert info["frames"] == 10 and info["frame"] == 5
    _, info0 = D.dicom_to_gray(p, frame=0)
    assert info0["frame"] == 0
    with pytest.raises(ValueError):
        D.dicom_to_gray(p, frame=10)


def test_is_dicom_by_content(tmp_path):
    p = tmp_path / "IM0001"  # scanner CDs often have files without an extension
    with open(_mr(), "rb") as src, open(p, "wb") as dst:
        dst.write(src.read())
    assert D.is_dicom(str(p)) and not D.is_dicom(__file__)


def test_load_grayscale_reads_dicom(tmp_path):
    p = tmp_path / "IM0001"
    with open(_mr(), "rb") as src, open(p, "wb") as dst:
        dst.write(src.read())
    assert np.array_equal(np.asarray(load_grayscale(str(p))),
                          np.asarray(D.dicom_to_gray(_mr())[0]))
    assert load_grayscale(_mr()).size == (64, 64)
