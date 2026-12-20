import os

import numpy as np
import pytest
import torch

from brain_tumor.gradcam import grad_cam, save_overlay
from brain_tumor.model import build_model
from brain_tumor.train import train
from tests.conftest import make_image


def test_gradcam_shape_and_range():
    torch.manual_seed(0)  # seed before building: init must not depend on test order
    model = build_model(pretrained=False)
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


def _arch_ckpt(tmp_path, arch, threshold=None, resize="stretch", name="m.pt"):
    torch.manual_seed(0)
    model = build_model(pretrained=False, arch=arch)
    config = {"arch": arch, "resize": resize}
    if threshold is not None:
        config["threshold"] = threshold
    path = tmp_path / name
    torch.save({"model_state": model.state_dict(), "test_items": [],
                "class_names": ["no_tumor", "tumor"], "config": config}, path)
    return path


def test_save_overlay_with_resnet34_checkpoint(tmp_path):
    img = tmp_path / "x.png"
    make_image(3, size=(80, 120)).save(img)
    ckpt = _arch_ckpt(tmp_path, "resnet34", resize="pad")
    out = tmp_path / "o.png"
    info = save_overlay(str(img), str(ckpt), str(out))
    assert out.stat().st_size > 0
    assert info["arch"] == "resnet34"
    assert 0.0 <= info["tumor_prob"] <= 1.0


def test_save_overlay_prediction_uses_checkpoint_threshold(tmp_path):
    img = tmp_path / "x.png"
    make_image(4).save(img)
    low = save_overlay(str(img), str(_arch_ckpt(tmp_path, "resnet18", 0.0, name="a.pt")),
                       str(tmp_path / "a.png"))
    high = save_overlay(str(img), str(_arch_ckpt(tmp_path, "resnet18", 1.0, name="b.pt")),
                        str(tmp_path / "b.png"))
    assert low["threshold"] == 0.0 and low["predicted_class"] == "tumor"
    assert high["threshold"] == 1.0
    assert high["predicted_class"] == ("tumor" if high["tumor_prob"] >= 1.0 else "no_tumor")
    assert low["tumor_prob"] == pytest.approx(high["tumor_prob"])
    assert f"P(tumor) {low['tumor_prob']:.2f}" in low["title"]
    assert low["title"].startswith("tumor")


def test_save_overlay_side_by_side_is_wider(tmp_path):
    from PIL import Image

    img = tmp_path / "x.png"
    make_image(5).save(img)
    ckpt = _arch_ckpt(tmp_path, "resnet18")
    single, double = tmp_path / "single.png", tmp_path / "double.png"
    save_overlay(str(img), str(ckpt), str(single))
    save_overlay(str(img), str(ckpt), str(double), side_by_side=True)
    with Image.open(single) as a, Image.open(double) as b:
        assert b.size[0] > 1.5 * a.size[0]


def test_gradcam_cli_side_by_side(tmp_path, capsys):
    from brain_tumor.gradcam import main

    img = tmp_path / "x.png"
    make_image(6).save(img)
    ckpt = _arch_ckpt(tmp_path, "resnet18")
    out = tmp_path / "cli.png"
    main(["--image", str(img), "--checkpoint", str(ckpt), "--out", str(out),
          "--side_by_side"])
    assert out.stat().st_size > 0
    assert "saved overlay" in capsys.readouterr().out


def test_gradcam_cli_missing_checkpoint_is_clean_error(tmp_path):
    from brain_tumor.gradcam import main

    img = tmp_path / "x.png"
    make_image(7).save(img)
    with pytest.raises(SystemExit) as e:
        main(["--image", str(img), "--checkpoint", str(tmp_path / "nope.pt"),
              "--out", str(tmp_path / "o.png")])
    assert e.value.code == 2


def test_gradcam_works_with_frozen_backbone():
    from brain_tumor.model import set_trainable

    torch.manual_seed(0)
    model = build_model(pretrained=False)
    set_trainable(model, "head")
    image = torch.randn(3, 224, 224)
    cam = grad_cam(model, image)
    assert cam.shape == (224, 224) and cam.max() > 0.0
    assert not image.requires_grad and image.grad is None
    assert not any(p.requires_grad for n, p in model.named_parameters()
                   if not n.startswith("fc."))


def test_gradcam_cli_corrupt_image_is_clean_error(tmp_path):
    from brain_tumor.gradcam import main

    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    ckpt = _arch_ckpt(tmp_path, "resnet18")
    with pytest.raises(SystemExit) as e:
        main(["--image", str(bad), "--checkpoint", str(ckpt),
              "--out", str(tmp_path / "o.png")])
    assert e.value.code == 2


def test_gradcam_cli_state_dict_mismatch_is_clean_error(tmp_path):
    from brain_tumor.gradcam import main

    img = tmp_path / "x.png"
    make_image(8).save(img)
    path = tmp_path / "wrong.pt"
    torch.save({"model_state": build_model(pretrained=False).state_dict(),
                "test_items": [], "config": {"arch": "resnet34"}}, path)
    with pytest.raises(SystemExit) as e:
        main(["--image", str(img), "--checkpoint", str(path),
              "--out", str(tmp_path / "o.png")])
    assert e.value.code == 2
