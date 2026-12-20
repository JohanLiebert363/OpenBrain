"""Two-stage training, experiment config, split seed and history."""
import json

import pytest
import torch

import brain_tumor.train as train_mod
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


def _quick(root, out, **kw):
    args = dict(epochs=1, batch_size=4, pretrained=False, device="cpu")
    args.update(kw)
    return train(str(root), str(out), **args)


def test_staged_strategy_runs_head_then_layer4_stage(tmp_path):
    root = _make_root(tmp_path)
    res = _quick(root, tmp_path / "s.pt", strategy="staged", head_epochs=2, epochs=1)
    with open(res["history_path"]) as f:
        stages = [r["stage"] for r in json.load(f)]
    assert stages == ["head", "head", "layer4"]


def test_staged_uses_separate_learning_rates(tmp_path, monkeypatch):
    calls = []
    real = torch.optim.AdamW

    def spy(params, **kw):
        groups = list(params)
        if groups and isinstance(groups[0], dict):
            calls.append(sorted(g["lr"] for g in groups))
        else:
            calls.append([kw["lr"]])
        return real(groups, **kw)

    monkeypatch.setattr(train_mod.torch.optim, "AdamW", spy)
    _quick(_make_root(tmp_path), tmp_path / "s.pt", strategy="staged",
           head_epochs=1, epochs=1, head_lr=1e-3, lr=1e-4, backbone_lr=1e-5)
    assert calls[0] == [pytest.approx(1e-3)]               # stage 1: head only
    assert calls[1] == [pytest.approx(1e-5), pytest.approx(1e-4)]  # layer4, head


def test_staged_head_stage_does_not_change_backbone(tmp_path, monkeypatch):
    seen = {}
    real_set = train_mod.set_trainable

    def spy(model, stage):
        if stage == "layer4":  # entering stage 2: backbone must be pretrained-as-loaded
            seen["conv1"] = model.conv1.weight.detach().clone()
        return real_set(model, stage)

    monkeypatch.setattr(train_mod, "set_trainable", spy)
    torch.manual_seed(123)
    from brain_tumor.model import build_model
    reference = build_model(pretrained=False).conv1.weight.detach().clone()
    monkeypatch.setattr(train_mod, "build_model",
                        lambda pretrained, arch="resnet18": _seeded_model(pretrained, arch))
    _quick(_make_root(tmp_path), tmp_path / "s.pt", strategy="staged",
           head_epochs=2, epochs=1)
    assert torch.equal(seen["conv1"], reference)


def _seeded_model(pretrained, arch="resnet18"):
    from brain_tumor.model import build_model
    torch.manual_seed(123)
    return build_model(pretrained=pretrained, arch=arch)


def test_checkpoint_records_full_experiment_config(tmp_path):
    out = tmp_path / "c.pt"
    _quick(_make_root(tmp_path), out, strategy="staged", resize="pad",
           augment="conservative", head_epochs=1, split_seed=7, seed=3)
    ckpt = torch.load(out, weights_only=True)
    cfg = ckpt["config"]
    for key, val in {"strategy": "staged", "resize": "pad",
                     "augment": "conservative", "head_epochs": 1,
                     "split_seed": 7, "seed": 3}.items():
        assert cfg[key] == val
    for key in ("head_lr", "backbone_lr", "lr", "weight_decay", "patience",
                "max_grad_norm", "near_dup_hash_bits", "near_dup_corr"):
        assert key in cfg
    assert cfg["cross_split_duplicates"] == 0


def test_split_seed_keeps_split_fixed_across_training_seeds(tmp_path):
    root = _make_root(tmp_path)
    _quick(root, tmp_path / "a.pt", seed=1, split_seed=42)
    _quick(root, tmp_path / "b.pt", seed=2, split_seed=42)
    a = torch.load(tmp_path / "a.pt", weights_only=True)
    b = torch.load(tmp_path / "b.pt", weights_only=True)
    assert a["test_items"] == b["test_items"] and a["val_items"] == b["val_items"]


def test_history_rows_include_validation_recall_and_false_negatives(tmp_path):
    res = _quick(_make_root(tmp_path), tmp_path / "h.pt", epochs=2)
    with open(res["history_path"]) as f:
        rows = json.load(f)
    for r in rows:
        assert set(r) == {"epoch", "stage", "train_loss", "train_acc", "val_loss",
                          "val_acc", "val_tumor_recall", "val_false_negatives",
                          "lr", "backbone_lr"}
        assert r["stage"] == "full"


def test_invalid_strategy_raises(tmp_path):
    with pytest.raises(ValueError, match="strategy"):
        _quick(_make_root(tmp_path), tmp_path / "x.pt", strategy="partial")


def test_cli_new_flags_and_compatible_defaults():
    p = train_mod.build_parser()
    a = p.parse_args(["--data_dir", "d", "--out", "o.pt"])
    assert (a.strategy, a.resize, a.augment) == ("full", "stretch", "current")
    assert a.split_seed is None
    b = p.parse_args(["--data_dir", "d", "--out", "o.pt", "--strategy", "staged",
                      "--resize", "pad", "--augment", "conservative",
                      "--head_epochs", "4", "--head_lr", "2e-3",
                      "--backbone_lr", "3e-5", "--split_seed", "9"])
    assert (b.strategy, b.resize, b.augment, b.head_epochs, b.head_lr,
            b.backbone_lr, b.split_seed) == ("staged", "pad", "conservative", 4,
                                             2e-3, 3e-5, 9)


def test_history_learning_rates_per_stage(tmp_path):
    root = _make_root(tmp_path)
    full = _quick(root, tmp_path / "f.pt", epochs=1, lr=2e-4)
    staged = _quick(root, tmp_path / "s.pt", strategy="staged", head_epochs=1,
                    epochs=1, head_lr=1e-3, lr=1e-4, backbone_lr=1e-5)
    with open(full["history_path"]) as f:
        (row,) = json.load(f)
    assert row["lr"] == pytest.approx(2e-4) and row["backbone_lr"] == pytest.approx(2e-4)
    with open(staged["history_path"]) as f:
        head, l4 = json.load(f)
    assert head["lr"] == pytest.approx(1e-3) and head["backbone_lr"] == 0.0
    assert l4["lr"] == pytest.approx(1e-4) and l4["backbone_lr"] == pytest.approx(1e-5)
