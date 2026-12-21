import numpy as np
import pytest
import torch

from brain_tumor import trust
from brain_tumor.inference import load_trained
from brain_tumor.model import build_model
from tests.conftest import make_image


def test_fit_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.integers(0, 2, n)
    # true margin ~ N(+-1.5, 1); the "model" reports it 4x too large
    margin = np.where(y == 1, 1.5, -1.5) + rng.normal(0, 1, n)
    # make labels consistent with the true calibrated probability
    y = (rng.random(n) < 1 / (1 + np.exp(-margin))).astype(int)
    logits = np.stack([np.zeros(n), 4 * margin], axis=1)
    t = trust.fit_temperature(logits, y)
    assert 3.0 < t < 5.0


def test_fit_temperature_already_calibrated_is_about_one():
    rng = np.random.default_rng(1)
    n = 4000
    m = rng.normal(0, 2, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-m))).astype(int)
    t = trust.fit_temperature(np.stack([np.zeros(n), m], 1), y)
    assert 0.8 < t < 1.25


def test_calibrated_prob_softens():
    logits = np.array([[0.0, 8.0]])
    assert trust.calibrated_prob(logits, 1.0)[0] > 0.999
    assert 0.8 < trust.calibrated_prob(logits, 4.0)[0] < 0.9


def test_mahalanobis_flags_far_points():
    rng = np.random.default_rng(2)
    feats = rng.normal(0, 1, (600, 16))
    labels = rng.integers(0, 2, 600)
    det = trust.fit_ood(feats[:400], labels[:400], feats[400:], quantile=0.99)
    near = det.distance(rng.normal(0, 1, (50, 16)))
    far = det.distance(rng.normal(8, 1, (50, 16)))
    assert (near > det.threshold).mean() < 0.1
    assert (far > det.threshold).all()


def test_verdict_rules():
    assert trust.verdict(0.95, 0.5, ood=False) == "tumor"
    assert trust.verdict(0.05, 0.5, ood=False) == "no_tumor"
    assert trust.verdict(0.6, 0.5, ood=False) == "unsure"
    assert trust.verdict(0.3, 0.5, ood=False) == "unsure"
    assert trust.verdict(0.99, 0.5, ood=True) == "not_mri"


def test_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    det = trust.fit_ood(rng.normal(0, 1, (100, 8)), rng.integers(0, 2, 100),
                        rng.normal(0, 1, (40, 8)))
    t = trust.Trust(temperature=2.5, ood=det, report={"ece_before": 0.1})
    ck = tmp_path / "m.pt"
    ck.write_bytes(b"")
    trust.save_trust(t, str(ck))
    back = trust.load_trust(str(ck))
    assert back.temperature == 2.5
    assert back.ood.threshold == pytest.approx(det.threshold)
    x = rng.normal(0, 1, (5, 8))
    assert np.allclose(back.ood.distance(x), det.distance(x))
    assert back.report["ece_before"] == 0.1
    assert trust.load_trust(str(tmp_path / "other.pt")) is None


def test_logits_and_features_shapes(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "m.pt"
    torch.save({"model_state": build_model(pretrained=False).state_dict(), "test_items": [], "config": {}}, path)
    tm = load_trained(str(path), "cpu")
    x = torch.randn(3, 3, 224, 224)
    logits, feats = trust.logits_and_features(tm.model, x)
    assert logits.shape == (3, 2) and feats.shape == (3, 512)
    probs = torch.softmax(tm.model(x), 1)[:, 1].detach().numpy()
    assert np.allclose(trust.calibrated_prob(logits, 1.0), probs, atol=1e-5)


def test_colour_fraction_gray_and_rgb():
    from PIL import Image
    gray = Image.new("L", (50, 50), 120)
    assert trust.colour_fraction(gray) == 0.0
    assert trust.colour_fraction(gray.convert("RGB")) == 0.0  # gray stored as RGB
    img = Image.new("RGB", (100, 100), (90, 90, 90))
    img.paste((200, 40, 40), (0, 0, 100, 25))  # a quarter clearly red
    assert trust.colour_fraction(img) == pytest.approx(0.25, abs=0.02)


def test_colour_fraction_ignores_faint_jpeg_tint():
    from PIL import Image
    img = Image.new("RGB", (64, 64), (100, 104, 98))  # chroma 6: compression noise
    assert trust.colour_fraction(img) == 0.0


def test_verdict_colourful_is_not_mri():
    assert trust.verdict(0.99, 0.5, False, colourful=True) == "not_mri"
    assert trust.verdict(0.99, 0.5, False, colourful=False) == "tumor"
