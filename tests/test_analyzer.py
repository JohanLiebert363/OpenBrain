import numpy as np
import pytest
import torch
from PIL import Image

from brain_tumor import trust
from brain_tumor.analyzer import Analyzer
from brain_tumor.data import load_grayscale
from brain_tumor.inference import load_trained, needs_standardize
from brain_tumor.model import build_model
from brain_tumor.subtype import SUBTYPES, build_subtype_model
from tests.conftest import make_image


def _ckpt(path, train_paths=()):
    torch.manual_seed(0)
    torch.save({"model_state": build_model(pretrained=False).state_dict(), "test_items": [],
                "train_items": [(p, 0) for p in train_paths],
                "config": {"threshold": 0.5}}, path)
    return str(path)


def _subtype_ckpt(path):
    torch.manual_seed(1)
    torch.save({"model_state": build_subtype_model(pretrained=False).state_dict(),
                "test_items": [], "class_names": SUBTYPES,
                "config": {"task": "subtype", "standardized": True}}, path)
    return str(path)


def _trust_for(ckpt_path, temperature=1.0, ood_threshold=1e9):
    det = trust.OODDetector(np.zeros((2, 512)), np.eye(512), ood_threshold)
    trust.save_trust(trust.Trust(temperature, det, {}), ckpt_path)


@pytest.fixture
def img_path(tmp_path):
    p = tmp_path / "scan.png"
    make_image(0, size=(120, 100)).save(p)
    return str(p)


def test_needs_standardize_moved_to_inference():
    assert needs_standardize({"train_items": [("tumor/x/a.jpg.png", 1)]})


def test_plain_analyzer_matches_old_pipeline(tmp_path, img_path):
    from brain_tumor.predict import predict_paths
    ck = _ckpt(tmp_path / "m.pt")
    an = Analyzer.from_checkpoint(ck, device="cpu", subtype_path=None)
    r = an.analyze_path(img_path)
    ref = predict_paths(load_trained(ck, "cpu"), [img_path])[0]
    assert r["tumor_prob"] == pytest.approx(ref["tumor_prob"], abs=1e-5)
    assert r["verdict"] == r["prediction"] == ref["prediction"]
    assert r["ood_distance"] is None and r["subtype"] is None


def test_trust_sidecar_is_loaded_and_temperature_applied(tmp_path, img_path):
    ck = _ckpt(tmp_path / "m.pt")
    raw = Analyzer.from_checkpoint(ck, device="cpu", subtype_path=None).analyze_path(img_path)
    _trust_for(ck, temperature=1000.0)
    an = Analyzer.from_checkpoint(ck, device="cpu", subtype_path=None)
    assert an.trust is not None
    r = an.analyze_path(img_path)
    assert r["raw_prob"] == pytest.approx(raw["tumor_prob"], abs=1e-6)
    assert r["tumor_prob"] == pytest.approx(0.5, abs=0.01)  # huge T -> 0.5
    assert r["verdict"] == "unsure"
    assert r["ood_distance"] is not None


def test_ood_flag(tmp_path, img_path):
    ck = _ckpt(tmp_path / "m.pt")
    _trust_for(ck, ood_threshold=0.0)
    r = Analyzer.from_checkpoint(ck, device="cpu", subtype_path=None).analyze_path(img_path)
    assert r["verdict"] == "not_mri"


def test_subtype_only_for_tumor_verdict(tmp_path, img_path):
    ck = _ckpt(tmp_path / "m.pt")
    sub = _subtype_ckpt(tmp_path / "subtype_clean.pt")
    an = Analyzer.from_checkpoint(ck, device="cpu", subtype_path=sub)
    yes = an.analyze_path(img_path, threshold=0.0)
    assert yes["verdict"] == "tumor"
    assert yes["subtype"] in SUBTYPES and 0 < yes["subtype_prob"] <= 1
    no = an.analyze_path(img_path, threshold=1.0)
    assert no["subtype"] is None


def test_subtype_auto_found_next_to_checkpoint(tmp_path):
    ck = _ckpt(tmp_path / "m.pt")
    _subtype_ckpt(tmp_path / "subtype_clean.pt")
    assert Analyzer.from_checkpoint(ck, device="cpu").subtype is not None


def test_subtype_input_is_cropped_even_for_raw_model(tmp_path, img_path, monkeypatch):
    import brain_tumor.analyzer as A
    ck = _ckpt(tmp_path / "m.pt")
    sub = _subtype_ckpt(tmp_path / "s.pt")
    calls = []
    real = A.standardize_gray
    monkeypatch.setattr(A, "standardize_gray", lambda g: calls.append(1) or real(g))
    an = Analyzer.from_checkpoint(ck, device="cpu", subtype_path=sub, crop=False)
    an.analyze_path(img_path, threshold=0.0)
    assert calls  # cropped for the subtype model only
    r = an.analyze_path(img_path, threshold=0.0)
    assert r["preprocess"] == "raw"


def test_analyze_gray_equals_analyze_path(tmp_path, img_path):
    ck = _ckpt(tmp_path / "m.pt", train_paths=["tumor/x/a.jpg.png"])
    an = Analyzer.from_checkpoint(ck, device="cpu", subtype_path=None)
    assert an.standardize
    a = an.analyze_path(img_path)
    b = an.analyze_gray(load_grayscale(img_path))
    assert a["tumor_prob"] == pytest.approx(b["tumor_prob"], abs=1e-6)
    assert a["preprocess"] == "cropped"


def _colour_photo(tmp_path):
    p = tmp_path / "photo.png"
    img = Image.new("RGB", (120, 100), (30, 140, 60))
    img.paste((220, 180, 20), (0, 0, 60, 100))
    img.save(p)
    return str(p)


def test_colourful_image_is_not_mri_even_without_trust(tmp_path):
    ck = _ckpt(tmp_path / "m.pt")
    r = Analyzer.from_checkpoint(ck, device="cpu", subtype_path=None).analyze_path(
        _colour_photo(tmp_path))
    assert r["verdict"] == "not_mri"
    assert r["colour_fraction"] > 0.9


def test_grayscale_scan_keeps_its_verdict(tmp_path, img_path):
    ck = _ckpt(tmp_path / "m.pt")
    r = Analyzer.from_checkpoint(ck, device="cpu", subtype_path=None).analyze_path(img_path)
    assert r["colour_fraction"] == 0.0
    assert r["verdict"] == r["prediction"]


def _seg_ckpt(path, threshold=-1.0):
    """Untrained outline model; threshold -1 marks every pixel as tumor."""
    from brain_tumor.segment import build_unet
    torch.save({"model_state": build_unet(pretrained=False).state_dict(),
                "config": {"task": "segment", "size": 64, "threshold": threshold}}, path)
    return str(path)


def test_outline_only_for_tumor_verdict(tmp_path, img_path):
    ck = _ckpt(tmp_path / "m.pt")
    an = Analyzer.from_checkpoint(ck, device="cpu", subtype_path=None,
                                  seg_path=_seg_ckpt(tmp_path / "s.pt"))
    yes = an.analyze_path(img_path, threshold=0.0)
    assert yes["verdict"] == "tumor"
    w, h = load_grayscale(img_path).size
    assert yes["tumor_mask"].shape == (h, w)
    assert yes["tumor_area_pct"] == pytest.approx(100.0)
    no = an.analyze_path(img_path, threshold=1.0)
    assert no["tumor_mask"] is None and no["tumor_area_pct"] is None


def test_outline_auto_found_next_to_checkpoint(tmp_path):
    ck = _ckpt(tmp_path / "m.pt")
    _seg_ckpt(tmp_path / "seg_clean.pt")
    assert Analyzer.from_checkpoint(ck, device="cpu").seg is not None
    assert Analyzer.from_checkpoint(ck, device="cpu", seg_path=None).seg is None


def test_analyze_path_reads_dicom(tmp_path):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.data import get_testdata_file
    from brain_tumor.dicom import dicom_to_gray
    src = get_testdata_file("MR_small.dcm", download=False)
    p = tmp_path / "IM0001"  # no extension, as on scanner CDs
    p.write_bytes(open(src, "rb").read())
    an = Analyzer.from_checkpoint(_ckpt(tmp_path / "m.pt"), device="cpu", subtype_path=None)
    r = an.analyze_path(str(p))
    assert r["colour_fraction"] == 0.0
    ref = an.analyze_gray(dicom_to_gray(src)[0])
    assert r["tumor_prob"] == pytest.approx(ref["tumor_prob"])
