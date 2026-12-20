import pytest
import torch

from brain_tumor.inference import (
    apply_threshold,
    load_trained,
    predict_items,
    tumor_probs_batch,
)
from brain_tumor.model import ARCHS, build_model, checkpoint_arch
from tests.conftest import make_image


@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_every_arch_has_two_outputs_and_layer4(arch):
    model = build_model(pretrained=False, arch=arch).eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 2)
    assert hasattr(model, "layer4") and model.fc.out_features == 2


def test_unknown_arch_raises():
    with pytest.raises(ValueError, match="arch must be one of"):
        build_model(pretrained=False, arch="vgg11")


def test_checkpoint_arch_defaults_to_resnet18_for_old_checkpoints():
    assert checkpoint_arch({}) == "resnet18"
    assert checkpoint_arch({"config": {"arch": "resnet50"}}) == "resnet50"


def test_apply_threshold_is_inclusive():
    assert apply_threshold([0.1, 0.5, 0.49, 0.9], 0.5) == [0, 1, 0, 1]
    assert apply_threshold([0.1, 0.5, 0.9], 0.2) == [0, 1, 1]


def test_tta_averages_with_horizontal_flip():
    torch.manual_seed(0)
    model = build_model(pretrained=False).eval()
    x = torch.rand(2, 3, 64, 64)
    plain = tumor_probs_batch(model, x)
    flipped = tumor_probs_batch(model, torch.flip(x, dims=[3]))
    tta = tumor_probs_batch(model, x, tta=True)
    assert torch.allclose(tta, (plain + flipped) / 2, atol=1e-6)
    assert ((tta >= 0) & (tta <= 1)).all()


def _save_ckpt(tmp_path, config):
    model = build_model(pretrained=False, arch=config.get("arch", "resnet18"))
    path = tmp_path / "m.pt"
    torch.save({"model_state": model.state_dict(), "test_items": [],
                "config": config}, path)
    return path


def test_load_trained_reads_stored_settings(tmp_path):
    path = _save_ckpt(tmp_path, {"arch": "resnet34", "resize": "pad",
                                 "threshold": 0.3})
    tm = load_trained(str(path), device="cpu")
    assert (tm.arch, tm.resize, tm.threshold) == ("resnet34", "pad", 0.3)
    assert not tm.model.training


def test_load_trained_defaults_for_old_checkpoint(tmp_path):
    tm = load_trained(str(_save_ckpt(tmp_path, {})), device="cpu")
    assert (tm.arch, tm.resize, tm.threshold) == ("resnet18", "stretch", 0.5)
    assert tm.class_names == ["no_tumor", "tumor"]


def test_load_trained_rejects_bad_threshold(tmp_path):
    with pytest.raises(ValueError, match="threshold"):
        load_trained(str(_save_ckpt(tmp_path, {"threshold": 1.5})), device="cpu")


def test_predict_items_keeps_order_and_labels(tmp_path):
    tm = load_trained(str(_save_ckpt(tmp_path, {})), device="cpu")
    items = []
    for i, label in enumerate([1, 0, 1]):
        p = tmp_path / f"i{i}.png"
        make_image(i).save(p)
        items.append((str(p), label))
    probs, labels = predict_items(tm, items, batch_size=2)
    assert labels == [1, 0, 1] and len(probs) == 3
    assert all(0.0 <= p <= 1.0 for p in probs)
