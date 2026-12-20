"""Experiment runner: selection uses validation only; test is reported after."""
import json

import brain_tumor.experiments as exp
from tests.conftest import make_image


def _make_root(tmp_path, n=12):
    root = tmp_path / "data"
    for cls, base in (("tumor", 0), ("no_tumor", 1000)):
        d = root / cls
        d.mkdir(parents=True)
        for i in range(n):
            make_image(base + i).save(d / f"img{i}.png")
    return root


CONFIGS = {
    "baseline_full": {"strategy": "full", "resize": "stretch", "augment": "current"},
    "staged_pad": {"strategy": "staged", "resize": "pad", "augment": "conservative",
                   "head_epochs": 1},
}


def _run(tmp_path, monkeypatch, evaluate_test):
    calls = []
    real = exp.evaluate
    monkeypatch.setattr(exp, "evaluate",
                        lambda ckpt, data_dir, device=None: calls.append(ckpt) or real(ckpt, data_dir, device))
    summary = exp.run_experiments(
        str(_make_root(tmp_path)), str(tmp_path / "runs"), CONFIGS, seeds=[0, 1],
        split_seed=42, evaluate_test=evaluate_test, baseline="baseline_full",
        epochs=1, batch_size=4, pretrained=False, device="cpu")
    return summary, calls


def test_selection_uses_validation_only_and_never_touches_test(tmp_path, monkeypatch):
    summary, calls = _run(tmp_path, monkeypatch, evaluate_test=False)
    assert calls == []
    assert "test_report" not in summary

    def keys(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield k
                yield from keys(v)
        elif isinstance(obj, list):
            for v in obj:
                yield from keys(v)

    assert not [k for k in keys(summary["configs"]) if "test" in k.lower()]
    means = {n: c["val_loss_mean"] for n, c in summary["configs"].items()}
    assert summary["selected"] == min(means, key=means.get)
    for c in summary["configs"].values():
        assert len(c["runs"]) == 2
        for key in ("val_loss_mean", "val_loss_std", "val_acc_mean",
                    "val_tumor_recall_mean", "val_false_negatives_mean"):
            assert key in c
    with open(tmp_path / "runs" / "summary.json") as f:
        assert json.load(f)["selected"] == summary["selected"]


def test_all_runs_share_one_split(tmp_path, monkeypatch):
    import torch
    _run(tmp_path, monkeypatch, evaluate_test=False)
    splits = {tuple(map(tuple, torch.load(p, weights_only=True)["test_items"]))
              for p in (tmp_path / "runs").rglob("*.pt")}
    assert len(splits) == 1


def test_test_report_covers_selected_and_baseline_with_false_negatives(tmp_path, monkeypatch):
    summary, calls = _run(tmp_path, monkeypatch, evaluate_test=True)
    report = summary["test_report"]
    assert set(report) == {summary["selected"], "baseline_full"}
    for r in report.values():
        for key in ("accuracy_mean", "tumor_recall_mean", "tumor_precision_mean",
                    "false_negatives_mean", "false_negatives_per_seed", "n_test"):
            assert key in r
    assert summary["selected_before_test"] is True


def test_duplicate_seeds_are_rejected(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="unique"):
        exp.run_experiments(str(tmp_path), str(tmp_path / "out"), seeds=(0, 0))
