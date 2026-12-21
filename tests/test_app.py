import sys

import numpy as np
import pytest
import torch
from PIL import Image

from brain_tumor.app import analyze, build_demo, build_parser, main
from brain_tumor.inference import load_trained
from brain_tumor.model import build_model
from tests.conftest import make_image, structured_array


def _tm(tmp_path, config=None):
    torch.manual_seed(0)
    model = build_model(pretrained=False)
    path = tmp_path / "model.pt"
    torch.save({"model_state": model.state_dict(), "test_items": [],
                "config": config or {}}, path)
    return load_trained(str(path), device="cpu")


def _check(result, tm):
    assert set(result) >= {"prob", "label", "overlay"}
    assert isinstance(result["prob"], float) and 0.0 <= result["prob"] <= 1.0
    expected = "tumor" if result["prob"] >= tm.threshold else "no_tumor"
    assert result["label"] == expected
    ov = result["overlay"]
    assert isinstance(ov, np.ndarray) and ov.dtype == np.uint8
    assert ov.shape == (224, 224, 3)


def test_analyze_grayscale(tmp_path):
    tm = _tm(tmp_path)
    _check(analyze(tm, make_image(0)), tm)


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "I;16"])
def test_analyze_other_modes_and_sizes(tmp_path, mode):
    tm = _tm(tmp_path, {"resize": "pad"})
    if mode == "I;16":
        img = Image.fromarray(structured_array(1, (80, 120)).astype(np.uint16) * 200)
    else:
        img = make_image(1, size=(80, 120)).convert(mode)
    _check(analyze(tm, img), tm)


def test_analyze_matches_gray_input_for_rgb_copy(tmp_path):
    tm = _tm(tmp_path)
    gray = make_image(2)
    a = analyze(tm, gray)
    b = analyze(tm, gray.convert("RGB"))
    assert abs(a["prob"] - b["prob"]) < 1e-6


def test_analyze_uses_checkpoint_threshold(tmp_path):
    tm = _tm(tmp_path, {"threshold": 0.0})
    assert analyze(tm, make_image(3))["label"] == "tumor"
    tm = _tm(tmp_path, {"threshold": 1.0})
    r = analyze(tm, make_image(3))
    assert r["label"] == ("tumor" if r["prob"] >= 1.0 else "no_tumor")


def test_analyze_rejects_missing_image(tmp_path):
    with pytest.raises(ValueError, match="image"):
        analyze(_tm(tmp_path), None)


def test_analyze_does_not_need_gradio(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "gradio", None)
    tm = _tm(tmp_path)
    _check(analyze(tm, make_image(4)), tm)


def test_build_demo_without_gradio_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "gradio", None)
    with pytest.raises(ImportError, match="requirements-extra.txt"):
        build_demo(_tm(tmp_path))


def test_cli_defaults_are_local_and_private():
    args = build_parser().parse_args(["--checkpoint", "c.pt"])
    assert args.host == "127.0.0.1"
    assert args.port == 7860
    assert args.share is False


def test_main_reports_errors(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        main(["--checkpoint", str(tmp_path / "missing.pt")])
    monkeypatch.setitem(sys.modules, "gradio", None)
    model = build_model(pretrained=False)
    ckpt = tmp_path / "m.pt"
    torch.save({"model_state": model.state_dict(), "test_items": []}, ckpt)
    with pytest.raises(SystemExit):
        main(["--checkpoint", str(ckpt)])
    assert "requirements-extra.txt" in capsys.readouterr().err


def test_build_demo_with_gradio(tmp_path):
    gr = pytest.importorskip("gradio")
    demo = build_demo(_tm(tmp_path))
    assert isinstance(demo, gr.Blocks)


def test_analyze_matches_file_pipeline_for_transparent_image(tmp_path):
    from brain_tumor.inference import predict_items
    tm = _tm(tmp_path)
    rgba = make_image(5).convert("RGBA")
    alpha = np.full((96, 96), 255, np.uint8)
    alpha[:, :40] = 0  # transparent strip must be treated as black, as in training
    rgba.putalpha(Image.fromarray(alpha))
    path = tmp_path / "t.png"
    rgba.save(path)
    (file_prob,), _ = predict_items(tm, [(str(path), 0)])
    assert abs(analyze(tm, rgba)["prob"] - file_prob) < 1e-6


def test_analyze_crops_for_cropped_checkpoint(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "clean.pt"
    torch.save({"model_state": build_model(pretrained=False).state_dict(), "test_items": [],
                "train_items": [("tumor/x/a.jpg.png", 1)], "config": {}}, path)
    tm = load_trained(str(path), device="cpu")
    r = analyze(tm, make_image(5, size=(120, 100)))
    assert r["preprocess"] == "cropped"
    _check(r, tm)


def test_analyze_raw_checkpoint_not_cropped(tmp_path):
    r = analyze(_tm(tmp_path), make_image(5))
    assert r["preprocess"] == "raw"


def test_analyze_reports_verdict_with_analyzer(tmp_path):
    from brain_tumor.analyzer import Analyzer
    tm = _tm(tmp_path)
    r = analyze(Analyzer(tm, False), make_image(6))
    assert r["verdict"] in ("tumor", "no_tumor")


def test_main_checkpoint_defaults_to_resolved(monkeypatch):
    p = build_parser()
    assert p.parse_args([]).checkpoint is None


def test_analyze_flags_colour_photo_as_not_mri(tmp_path):
    from PIL import Image
    from brain_tumor.analyzer import Analyzer
    import torch
    from brain_tumor.model import build_model
    ck = tmp_path / "m.pt"
    torch.save({"model_state": build_model(pretrained=False).state_dict(), "test_items": [],
                "train_items": [], "config": {"threshold": 0.5}}, ck)
    an = Analyzer.from_checkpoint(str(ck), device="cpu", subtype_path=None)
    photo = Image.new("RGB", (120, 100), (30, 140, 60))
    r = analyze(an, photo)
    assert r["verdict"] == "not_mri"


def test_analyze_returns_outline_image_for_tumor(tmp_path):
    from brain_tumor.analyzer import Analyzer
    from brain_tumor.segment import build_unet
    ck, sp = tmp_path / "m.pt", tmp_path / "s.pt"
    torch.save({"model_state": build_model(pretrained=False).state_dict(), "test_items": [],
                "train_items": [], "config": {"threshold": 0.0}}, ck)  # always tumor
    torch.save({"model_state": build_unet(pretrained=False).state_dict(),
                "config": {"task": "segment", "size": 64, "threshold": -1.0}}, sp)
    an = Analyzer.from_checkpoint(str(ck), device="cpu", subtype_path=None, seg_path=str(sp))
    r = analyze(an, make_image(0, size=(90, 80)))
    assert r["verdict"] == "tumor"
    assert r["outline"].dtype == np.uint8 and r["outline"].shape[2] == 3
    assert r["outline"].shape[:2] == r["tumor_mask"].shape
    an.seg = None
    assert analyze(an, make_image(0, size=(90, 80)))["outline"] is None
