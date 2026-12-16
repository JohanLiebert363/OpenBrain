import os

import numpy as np
import pytest
import torch

from brain_tumor.gradcam import grad_cam, save_overlay
from brain_tumor.model import build_model
from brain_tumor.train import train
from tests.conftest import make_image


def test_gradcam_shape_and_range():
    model = build_model(pretrained=False)
    torch.manual_seed(0)
    cam = grad_cam(model, torch.randn(3, 224, 224))
    assert isinstance(cam, np.ndarray)
    assert cam.dtype == np.float32
    assert cam.shape == (224, 224)
    assert cam.min() >= 0.0 and cam.max() <= 1.0
    assert cam.max() > 0.0
    cam4 = grad_cam(model, torch.randn(1, 3, 224, 224), target_class=0)
    assert cam4.shape == (224, 224)


def test_gradcam_does_not_leave_hooks_registered():
    model = build_model(pretrained=False)
    flags = [p.requires_grad for p in model.parameters()]
    grad_cam(model, torch.randn(3, 224, 224))
    assert len(model.layer4._forward_hooks) == 0
    assert len(model.layer4._backward_hooks) == 0
    with pytest.raises(Exception):
        grad_cam(model, torch.randn(3, 224, 224), target_class=5)
    assert len(model.layer4._forward_hooks) == 0
    assert len(model.layer4._backward_hooks) == 0
    assert flags == [p.requires_grad for p in model.parameters()]


def test_save_overlay_writes_png(tmp_path):
    root = tmp_path / "data"
    for cls, base in (("tumor", 0), ("no_tumor", 1000)):
        d = root / cls
        d.mkdir(parents=True)
        for i in range(12):
            make_image(base + i).save(d / f"img{i}.png")
    ckpt = tmp_path / "best.pt"
    train(str(root), str(ckpt), epochs=1, batch_size=4, pretrained=False, device="cpu")
    out = tmp_path / "sub" / "overlay.png"
    save_overlay(str(root / "tumor" / "img0.png"), str(ckpt), str(out))
    assert out.exists() and os.path.getsize(out) > 0


def _root(tmp_path):
    root = tmp_path / "data"
    for cls, base in (("tumor", 0), ("no_tumor", 1000)):
        d = root / cls
        d.mkdir(parents=True)
        for i in range(12):
            make_image(base + i, size=(80, 120)).save(d / f"img{i}.png")
    return root


def test_save_overlay_with_pad_checkpoint(tmp_path):
    root = _root(tmp_path)
    ckpt = tmp_path / "pad.pt"
    train(str(root), str(ckpt), epochs=1, batch_size=4, pretrained=False,
          device="cpu", resize="pad", strategy="staged", head_epochs=1)
    out = tmp_path / "o.png"
    save_overlay(str(root / "tumor" / "img0.png"), str(ckpt), str(out))
    assert out.stat().st_size > 0


def test_save_overlay_with_old_checkpoint_format(tmp_path):
    root = _root(tmp_path)
    new = tmp_path / "new.pt"
    train(str(root), str(new), epochs=1, batch_size=4, pretrained=False, device="cpu")
    c = torch.load(new, weights_only=True)
    torch.save({k: c[k] for k in ("model_state", "test_items", "class_names")},
               tmp_path / "old.pt")
    out = tmp_path / "o.png"
    save_overlay(str(root / "tumor" / "img0.png"), str(tmp_path / "old.pt"), str(out))
    assert out.stat().st_size > 0
