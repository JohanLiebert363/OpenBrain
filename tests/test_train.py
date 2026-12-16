import torch

from brain_tumor.train import train
from tests.conftest import make_image


def _make_root(tmp_path, n=12):
    root = tmp_path / "data"
    for cls, base in (("tumor", 0), ("no_tumor", 1000)):
        d = root / cls
        d.mkdir(parents=True)
        for i in range(n):
            make_image(base + i).save(d / f"img{i}.png")
    return root


def _run(root, out, seed=42):
    return train(
        str(root), str(out), epochs=1, batch_size=4, seed=seed,
        pretrained=False, device="cpu",
    )


def test_train_runs_one_epoch_on_synthetic_data(tmp_path):
    root = _make_root(tmp_path)
    out = tmp_path / "ckpt" / "best.pt"
    result = _run(root, out)
    assert out.exists()
    assert "val_loss" in result
    ckpt = torch.load(out, weights_only=False)
    assert ckpt["class_names"] == ["no_tumor", "tumor"]
    assert ckpt["seed"] == 42
    assert ckpt["test_items"]
    path, label = ckpt["test_items"][0]
    assert "\\" not in path and not path.startswith("/") and ":" not in path
    assert (root / path).exists()


def test_same_seed_gives_same_split(tmp_path):
    root = _make_root(tmp_path)
    _run(root, tmp_path / "a.pt")
    _run(root, tmp_path / "b.pt")
    a = torch.load(tmp_path / "a.pt", weights_only=False)
    b = torch.load(tmp_path / "b.pt", weights_only=False)
    assert a["test_items"] == b["test_items"]
    assert a["val_items"] == b["val_items"]
    assert a["train_items"] == b["train_items"]


def test_train_rejects_zero_epochs(tmp_path):
    import pytest
    root = _make_root(tmp_path)
    with pytest.raises(ValueError, match="epochs"):
        train(str(root), str(tmp_path / "o.pt"), epochs=0, pretrained=False, device="cpu")


def test_train_with_nested_images_stores_relative_subfolder_paths(tmp_path):
    root = _make_root(tmp_path)
    for cls in ("tumor", "no_tumor"):
        sub = root / cls / "patient01"
        sub.mkdir()
        for f in sorted((root / cls).glob("img*.png"))[:6]:
            f.rename(sub / f.name)
    out = tmp_path / "best.pt"
    _run(root, out)
    ckpt = torch.load(out, weights_only=False)
    rels = [r for r, _ in ckpt["train_items"] + ckpt["val_items"] + ckpt["test_items"]]
    assert len(rels) == 24
    assert any("/patient01/" in r for r in rels)
    from brain_tumor.evaluate import evaluate
    assert evaluate(str(out), str(root), device="cpu")["n_test"] == len(ckpt["test_items"])
