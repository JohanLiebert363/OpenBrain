import json

import numpy as np
import pytest
import torch

from brain_tumor import trust as T
from brain_tumor import web_export as W
from brain_tumor.gradcam import grad_cam
from brain_tumor.model import build_model
from brain_tumor.segment import build_unet
from brain_tumor.subtype import build_subtype_model


def _model(seed=0):
    torch.manual_seed(seed)
    m = build_model(pretrained=False).eval()
    # non-trivial BN statistics, so eval-mode BN matters
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.1, 0.1)
            mod.running_var.uniform_(0.5, 1.5)
    return m


def _ood(f=512, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(f, f)) / np.sqrt(f)
    prec = a @ a.T + np.eye(f)
    return T.OODDetector(rng.normal(size=(2, f)) * 0.1, prec, 5.0)


def test_classifier_wrapper_matches_python_pipeline():
    m, det = _model(), _ood()
    web = W.ClassifierWeb(m, temperature=1.7, ood=det).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        raw, cal, dist, cam = web(x)
    logits, feats = T.logits_and_features(m, x)
    assert raw.numpy() == pytest.approx(T.calibrated_prob(logits, 1.0), abs=1e-5)
    assert cal.numpy() == pytest.approx(T.calibrated_prob(logits, 1.7), abs=1e-5)
    assert dist.numpy() == pytest.approx(det.distance(feats), rel=1e-4)
    for i in range(2):
        ref = grad_cam(m, x[i], target_class=1)
        assert np.abs(cam[i].numpy() - ref).max() < 1e-4


def test_subtype_and_seg_wrappers():
    torch.manual_seed(0)
    sub = build_subtype_model(pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        p = W.SubtypeWeb(sub).eval()(x)
        assert p.numpy() == pytest.approx(torch.softmax(sub(x), 1).numpy(), abs=1e-6)
    net = build_unet(pretrained=False).eval()
    y = torch.randn(1, 3, 64, 64)
    assert W.SegWeb(net).eval()(y).detach().numpy() == pytest.approx(
        torch.sigmoid(net(y)).detach().numpy(), abs=1e-6)


def test_onnx_export_matches_torch(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    web = W.ClassifierWeb(_model(), 1.3, _ood()).eval()
    path = str(tmp_path / "c.onnx")
    W.export_onnx(web, torch.zeros(1, 3, 224, 224), path,
                  ["raw_prob", "cal_prob", "ood_distance", "cam"])
    x = torch.randn(1, 3, 224, 224)
    want = [t.detach().numpy() for t in web(x)]
    got = ort.InferenceSession(path).run(None, {"input": x.numpy()})
    for w, g in zip(want, got):
        assert np.abs(w - g).max() < 1e-3 * max(1.0, np.abs(w).max())


def test_meta_json_fields(tmp_path):
    meta = W.build_meta(threshold=0.5, temperature=1.9, ood_threshold=40.0,
                        standardize=True, subtype_names=["glioma", "meningioma", "pituitary"],
                        seg_size=256, seg_threshold=0.3)
    s = json.dumps(meta)
    for key in ("threshold", "temperature", "ood_threshold", "unsure_low", "unsure_high",
                "colour_max", "chroma_min", "standardize", "subtype_names", "seg_size",
                "seg_threshold", "imagenet_mean", "imagenet_std", "crop_size"):
        assert key in meta, key
    assert json.loads(s)["colour_max"] == T.COLOUR_MAX
