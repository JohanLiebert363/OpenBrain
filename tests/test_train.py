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


# ---------------------------------------------------------------------------
# Training-loop improvements: scheduler, early stopping, clipping, history.
# ---------------------------------------------------------------------------
import json

import pytest

import brain_tumor.train as train_mod


def _patch_val_losses(monkeypatch, losses):
    """Replace validation with a scripted sequence of losses (accuracy 0.5)."""
    seq = iter(losses)
    monkeypatch.setattr(
        train_mod, "_evaluate",
        lambda model, loader, criterion, device: {
            "loss": next(seq), "acc": 0.5, "tumor_recall": 0.5,
            "false_negatives": 1})


def test_early_stopping_stops_after_patience_epochs_without_improvement(
        tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _patch_val_losses(monkeypatch, [1.0] + [1.0 + 0.1 * i for i in range(1, 50)])
    out = tmp_path / "best.pt"
    result = train(str(root), str(out), epochs=50, batch_size=4, patience=5,
                   pretrained=False, device="cpu")
    assert result["best_epoch"] == 1
    assert result["epochs_run"] == 6  # best epoch + 5 epochs without improvement
    assert result["stopped_early"] is True
    ckpt = torch.load(out, weights_only=True)
    assert ckpt["best_epoch"] == 1


def test_no_early_stop_when_val_loss_keeps_improving(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _patch_val_losses(monkeypatch, [1.0 - 0.1 * i for i in range(4)])
    result = train(str(root), str(tmp_path / "best.pt"), epochs=4, batch_size=4,
                   patience=2, pretrained=False, device="cpu")
    assert result["epochs_run"] == 4
    assert result["stopped_early"] is False
    assert result["best_epoch"] == 4


def test_lr_is_reduced_when_val_loss_plateaus(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    _patch_val_losses(monkeypatch, [1.0] * 20)
    result = train(str(root), str(tmp_path / "best.pt"), epochs=20, batch_size=4,
                   lr=1e-3, patience=5, pretrained=False, device="cpu")
    with open(result["history_path"]) as f:
        lrs = [row["lr"] for row in json.load(f)]
    assert lrs[0] == pytest.approx(1e-3)
    assert lrs[-1] < lrs[0]


def test_history_is_saved_with_loss_and_accuracy_per_epoch(tmp_path):
    root = _make_root(tmp_path)
    out = tmp_path / "ckpt" / "best.pt"
    result = train(str(root), str(out), epochs=2, batch_size=4,
                   pretrained=False, device="cpu")
    hist_path = tmp_path / "ckpt" / "best_history.json"
    assert result["history_path"] == str(hist_path)
    with open(hist_path) as f:
        history = json.load(f)
    assert [row["epoch"] for row in history] == [1, 2]
    for row in history:
        assert {"epoch", "stage", "train_loss", "train_acc", "val_loss",
                "val_acc", "val_tumor_recall", "val_false_negatives",
                "lr", "backbone_lr"} == set(row)
        assert 0.0 <= row["train_acc"] <= 1.0 and 0.0 <= row["val_acc"] <= 1.0
    curves = tmp_path / "ckpt" / "best_curves.png"
    assert curves.exists() and curves.stat().st_size > 0


def test_checkpoint_keeps_split_and_records_training_config(tmp_path):
    root = _make_root(tmp_path)
    out = tmp_path / "best.pt"
    train(str(root), str(out), epochs=1, batch_size=4, pretrained=False,
          device="cpu")
    ckpt = torch.load(out, weights_only=True)
    for key in ("model_state", "train_items", "val_items", "test_items",
                "seed", "class_names", "best_epoch", "best_val_loss", "config"):
        assert key in ckpt
    cfg = ckpt["config"]
    assert cfg["weight_decay"] == pytest.approx(1e-4)
    assert cfg["batch_size"] == 4
    assert cfg["patience"] == 5
    assert cfg["max_grad_norm"] == pytest.approx(1.0)
    assert cfg["val_frac"] == pytest.approx(0.15)
    assert cfg["test_frac"] == pytest.approx(0.15)


def test_optimizer_is_adamw_with_weight_decay_1e4(tmp_path, monkeypatch):
    seen = {}
    real = torch.optim.AdamW

    def spy(params, **kw):
        seen.update(kw)
        return real(params, **kw)

    monkeypatch.setattr(train_mod.torch.optim, "AdamW", spy)
    train(str(_make_root(tmp_path)), str(tmp_path / "b.pt"), epochs=1,
          batch_size=4, pretrained=False, device="cpu")
    assert seen["weight_decay"] == pytest.approx(1e-4)


def test_gradients_are_clipped_every_step(tmp_path, monkeypatch):
    calls = []
    real = train_mod.clip_grad_norm_

    def spy(params, max_norm, *a, **kw):
        calls.append(max_norm)
        return real(params, max_norm, *a, **kw)

    monkeypatch.setattr(train_mod, "clip_grad_norm_", spy)
    train(str(_make_root(tmp_path)), str(tmp_path / "b.pt"), epochs=1,
          batch_size=4, pretrained=False, device="cpu")
    assert calls and all(m == pytest.approx(1.0) for m in calls)


def test_test_split_is_never_loaded_during_training(tmp_path, monkeypatch):
    loaded = []
    real = train_mod.MRIDataset

    class Spy(real):
        def __init__(self, items, transform):
            loaded.extend(p for p, _ in items)
            super().__init__(items, transform)

    monkeypatch.setattr(train_mod, "MRIDataset", Spy)
    root = _make_root(tmp_path)
    out = tmp_path / "b.pt"
    train(str(root), str(out), epochs=2, batch_size=4, pretrained=False,
          device="cpu")
    ckpt = torch.load(out, weights_only=True)
    test_paths = {str(root / r) for r, _ in ckpt["test_items"]}
    loaded = {str(p) for p in loaded}
    assert test_paths and not (test_paths & loaded)


def test_cli_defaults_and_new_flags():
    p = train_mod.build_parser()
    a = p.parse_args(["--data_dir", "d", "--out", "o.pt"])
    assert a.batch_size == 16
    assert a.weight_decay == pytest.approx(1e-4)
    assert a.patience == 5
    assert a.max_grad_norm == pytest.approx(1.0)
    old = p.parse_args(["--data_dir", "d", "--out", "o.pt", "--epochs", "3",
                        "--batch_size", "8", "--lr", "1e-3", "--seed", "1",
                        "--no_pretrained"])
    assert (old.epochs, old.batch_size, old.lr, old.seed, old.no_pretrained) == \
        (3, 8, 1e-3, 1, True)


def test_train_function_default_batch_size_is_16():
    import inspect
    sig = inspect.signature(train)
    assert sig.parameters["batch_size"].default == 16
    assert sig.parameters["patience"].default == 5
    assert sig.parameters["weight_decay"].default == pytest.approx(1e-4)
