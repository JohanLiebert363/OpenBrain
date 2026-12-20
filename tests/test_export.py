import json
import sys

import pytest
import torch

from brain_tumor.data import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from brain_tumor.export import (
    ProbabilityModel,
    export_checkpoint,
    load_exported,
    main,
    sidecar_path,
    verify_outputs,
)
from brain_tumor.inference import load_trained
from brain_tumor.model import build_model
from brain_tumor.predict import DISCLAIMER


def _ckpt(tmp_path, config=None):
    torch.manual_seed(0)
    model = build_model(pretrained=False)
    path = tmp_path / "model.pt"
    torch.save({"model_state": model.state_dict(), "test_items": [],
                "config": config or {}}, path)
    return str(path)


def test_probability_model_outputs_softmax():
    torch.manual_seed(0)
    base = build_model(pretrained=False).eval()
    wrapped = ProbabilityModel(base).eval()
    x = torch.rand(3, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.no_grad():
        probs = wrapped(x)
        expected = torch.softmax(base(x), dim=1)
    assert probs.shape == (3, 2)
    assert torch.allclose(probs, expected)
    assert torch.allclose(probs.sum(1), torch.ones(3), atol=1e-6)


@pytest.mark.parametrize("fmt,suffix", [("torchscript", "ts"), ("pt2", "pt2")])
def test_export_roundtrip_matches_eager(tmp_path, fmt, suffix):
    ckpt = _ckpt(tmp_path, {"arch": "resnet18", "resize": "pad", "threshold": 0.3})
    out = tmp_path / "exp" / f"model.{suffix}"
    meta = export_checkpoint(ckpt, str(out), fmt=fmt)
    assert out.is_file()
    assert meta["verification"]["passed"] is True
    assert meta["verification"]["max_abs_diff"] <= 1e-5

    side = json.loads(open(sidecar_path(str(out)), encoding="utf-8").read())
    assert side["format"] == fmt
    assert (side["arch"], side["resize"], side["threshold"]) == ("resnet18", "pad", 0.3)
    assert side["class_names"] == ["no_tumor", "tumor"]
    assert side["input_shape"] == ["N", 3, IMAGE_SIZE, IMAGE_SIZE]
    assert side["normalization"] == {"mean": IMAGENET_MEAN, "std": IMAGENET_STD}
    assert side["output"]["shape"] == ["N", 2]
    assert side["disclaimer"] == DISCLAIMER

    # independent check: reload and compare to the eager wrapped model on a
    # batch size different from the one used when exporting
    eager = ProbabilityModel(load_trained(ckpt, device="cpu").model).eval()
    runner = load_exported(str(out), fmt)
    x = torch.randn(5, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.no_grad():
        got, want = runner(x), eager(x)
    assert got.shape == (5, 2)
    assert torch.allclose(got, want, atol=1e-5)


def test_verify_outputs_detects_mismatch():
    torch.manual_seed(0)
    a = ProbabilityModel(build_model(pretrained=False)).eval()
    torch.manual_seed(1)
    b = ProbabilityModel(build_model(pretrained=False)).eval()
    x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert verify_outputs(a, a, x)["passed"]
    with pytest.raises(RuntimeError, match="differ"):
        verify_outputs(a, b, x)


def test_onnx_missing_dependency_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnx", None)
    ckpt = _ckpt(tmp_path)
    with pytest.raises(ImportError, match="requirements-extra.txt"):
        export_checkpoint(ckpt, str(tmp_path / "m.onnx"), fmt="onnx")
    assert not (tmp_path / "m.onnx").exists()
    assert not (tmp_path / "m.onnx.json").exists()


def test_onnx_export(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ckpt = _ckpt(tmp_path)
    out = tmp_path / "m.onnx"
    meta = export_checkpoint(ckpt, str(out), fmt="onnx")
    assert out.is_file()
    v = meta["verification"]
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        assert v["passed"] is None and "onnxruntime" in v["note"]
    else:
        assert v["passed"] is True and v["max_abs_diff"] <= 1e-5


def test_unknown_format_rejected(tmp_path):
    with pytest.raises(ValueError, match="format"):
        export_checkpoint(_ckpt(tmp_path), str(tmp_path / "m.x"), fmt="tflite")


def test_main_infers_format_and_reports_errors(tmp_path, monkeypatch, capsys):
    ckpt = _ckpt(tmp_path)
    out = tmp_path / "m.ts"
    main(["--checkpoint", ckpt, "--out", str(out)])
    stdout = capsys.readouterr().out
    assert out.is_file() and DISCLAIMER in stdout
    assert json.loads((tmp_path / "m.ts.json").read_text())["format"] == "torchscript"

    with pytest.raises(SystemExit):
        main(["--checkpoint", str(tmp_path / "missing.pt"), "--out", str(out)])
    monkeypatch.setitem(sys.modules, "onnx", None)
    with pytest.raises(SystemExit):
        main(["--checkpoint", ckpt, "--out", str(tmp_path / "m.onnx")])
    assert "requirements-extra.txt" in capsys.readouterr().err
