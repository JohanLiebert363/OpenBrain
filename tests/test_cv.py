"""Duplicate-aware stratified k-fold cross-validation (brain_tumor.cv)."""
import json
import math
import os
import shutil

import pytest
import torch

import brain_tumor.cv as cv_mod
import brain_tumor.train as train_mod
from brain_tumor.cv import cross_validate, fold_metrics, make_folds
from brain_tumor.data import near_duplicate_groups, scan_dataset
from tests.conftest import make_image

DUP_NAMES = {"img0.png", "copy_a.png", "copy_b.png"}


def _make_root(tmp_path, n=9, copies=True):
    """n distinct images per class; tumor/img0 has two exact copies, so one
    near-duplicate group of 3 must stay in one fold."""
    root = tmp_path / "data"
    for cls, base in (("tumor", 0), ("no_tumor", 1000)):
        d = root / cls
        d.mkdir(parents=True)
        for i in range(n):
            make_image(base + i).save(d / f"img{i}.png")
    if copies:
        for name in ("copy_a.png", "copy_b.png"):
            shutil.copy(root / "tumor" / "img0.png", root / "tumor" / name)
    return root


def _key(item):
    return (str(item[0]), int(item[1]))


def _is_dup(key):
    return key[1] == 1 and os.path.basename(key[0]) in DUP_NAMES


# ---------------------------------------------------------------------------
# make_folds: pure fold assignment
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [2, 3, 4])
def test_folds_partition_items_keep_groups_and_stratify(tmp_path, k):
    root = _make_root(tmp_path)
    items = scan_dataset(str(root))
    folds = make_folds(items, k, seed=0)
    assert len(folds) == k
    flat = [_key(it) for f in folds for it in f]
    assert sorted(flat) == sorted(_key(it) for it in items)  # each item exactly once
    assert len(flat) == len(set(flat))
    fold_of = {_key(it): i for i, f in enumerate(folds) for it in f}
    for g in near_duplicate_groups(items):
        assert len({fold_of[_key(it)] for it in g}) == 1
    dups = [key for key in fold_of if _is_dup(key)]
    assert len(dups) == 3 and len({fold_of[d] for d in dups}) == 1
    for f in folds:
        assert {l for _, l in f} == {0, 1}  # stratified: both classes per fold
    for label in (0, 1):
        counts = [sum(1 for _, l in f if l == label) for f in folds]
        assert max(counts) - min(counts) <= 3  # largest group has 3 images


def test_folds_are_deterministic_for_a_seed(tmp_path):
    items = scan_dataset(str(_make_root(tmp_path)))
    assert make_folds(items, 3, seed=7) == make_folds(items, 3, seed=7)
    assert any(make_folds(items, 3, seed=s) != make_folds(items, 3, seed=7)
               for s in range(8))


def test_folds_reject_bad_k(tmp_path):
    items = scan_dataset(str(_make_root(tmp_path, n=3, copies=False)))
    with pytest.raises(ValueError, match="folds must be >= 2"):
        make_folds(items, 1, seed=0)
    with pytest.raises(ValueError, match="near-duplicate group"):
        make_folds(items, 4, seed=0)  # only 3 groups per class
    assert len(make_folds(items, 3, seed=0)) == 3


# ---------------------------------------------------------------------------
# fold_metrics: hand-computed
# ---------------------------------------------------------------------------
def test_fold_metrics_hand_computed():
    probs = [0.9, 0.6, 0.4, 0.2]
    labels = [1, 0, 1, 0]
    m = fold_metrics(probs, labels, 0.5)
    # pred 1 1 0 0 -> TP=1 FP=1 FN=1 TN=1
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["tumor_recall"] == pytest.approx(0.5)
    assert m["tumor_precision"] == pytest.approx(0.5)
    assert m["false_negatives"] == 1 and m["false_positives"] == 1
    # AUC: positive/negative pairs (0.9>0.6, 0.9>0.2, 0.4<0.6, 0.4>0.2) = 3/4
    assert m["roc_auc"] == pytest.approx(0.75)
    # unweighted cross-entropy of P(true class): 0.9, 0.4, 0.4, 0.8
    expected_loss = -(math.log(0.9) + math.log(0.4) + math.log(0.4)
                      + math.log(0.8)) / 4
    assert m["loss"] == pytest.approx(expected_loss)
    assert m["n"] == 4 and m["n_tumor"] == 2


def test_fold_metrics_single_class_has_no_auc():
    m = fold_metrics([0.9, 0.7], [1, 1], 0.8)
    assert m["roc_auc"] is None
    assert m["tumor_recall"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# cross_validate end to end (tiny data, 1 epoch, no pretrained weights)
# ---------------------------------------------------------------------------
def test_cross_validate_end_to_end(tmp_path):
    root = _make_root(tmp_path)
    out = tmp_path / "cv"
    summary = cross_validate(str(root), str(out), folds=3, seed=1, epochs=1,
                             batch_size=4, pretrained=False, device="cpu",
                             threshold_strategy="youden")
    with open(out / "cv_summary.json") as f:
        on_disk = json.load(f)
    assert on_disk == json.loads(json.dumps(summary))
    assert summary["folds"] == 3 and len(summary["per_fold"]) == 3
    assert summary["train_options"]["threshold_strategy"] == "youden"

    all_items = {_key(it) for it in scan_dataset(str(root))}
    held_out = []
    for k, fold in enumerate(summary["per_fold"]):
        assert fold["fold"] == k
        ckpt = torch.load(fold["checkpoint"], weights_only=True)
        tr = {(str(root / r), l) for r, l in ckpt["train_items"]}
        va = {(str(root / r), l) for r, l in ckpt["val_items"]}
        te = {(str(root / r), l) for r, l in ckpt["test_items"]}
        # the held-out fold is the checkpoint's "test" split
        assert tr and va and te
        assert not (tr & va) and not (tr & te) and not (va & te)
        assert tr | va | te == all_items
        assert ckpt["config"]["explicit_splits"] is True
        assert ckpt["config"]["cross_split_duplicates"] == 0
        assert ckpt["config"]["threshold_strategy"] == "youden"
        assert fold["threshold"] == pytest.approx(ckpt["config"]["threshold"])
        heldout = {(str(root / r), l) for r, l in fold["heldout_items"]}
        assert heldout == te
        assert fold["n_heldout"] == len(te)
        assert fold["n_train"] == len(tr) and fold["n_inner_val"] == len(va)
        held_out.extend(heldout)
        # the duplicate group sits entirely in one part
        sides = {name for name, part in (("tr", tr), ("va", va), ("te", te))
                 for key in part if _is_dup(key)}
        assert len(sides) == 1
        for key in ("accuracy", "tumor_recall", "tumor_precision"):
            assert 0.0 <= fold[key] <= 1.0
        assert fold["loss"] >= 0.0
    # every item held out exactly once
    assert sorted(held_out) == sorted(all_items)
    for key in ("loss", "accuracy", "tumor_recall", "tumor_precision", "roc_auc"):
        stats = summary["metrics"][key]
        assert set(stats) == {"mean", "std", "n_folds"}
        assert stats["n_folds"] >= 1
        assert stats["std"] >= 0.0


def test_cross_validate_never_loads_heldout_fold_in_training(tmp_path, monkeypatch):
    """Spy per fold: the datasets train() builds hold only that fold's
    inner train/val items."""
    calls = []
    real_train = cv_mod.train

    def spy_train(data_dir, out_path, splits=None, **kw):
        built = []
        real = train_mod.MRIDataset

        class Spy(real):
            def __init__(self, items, transform):
                built.extend(str(p) for p, _ in items)
                super().__init__(items, transform)

        monkeypatch.setattr(train_mod, "MRIDataset", Spy)
        try:
            return real_train(data_dir, out_path, splits=splits, **kw)
        finally:
            monkeypatch.setattr(train_mod, "MRIDataset", real)
            calls.append((splits, built))

    monkeypatch.setattr(cv_mod, "train", spy_train)
    root = _make_root(tmp_path, n=6, copies=False)
    cross_validate(str(root), str(tmp_path / "cv"), folds=2, seed=0, epochs=1,
                   batch_size=4, pretrained=False, device="cpu",
                   threshold_strategy="target_recall")
    assert len(calls) == 2
    for (tr, va, te), built in calls:
        assert set(built) <= {p for p, _ in tr + va}
        assert not set(built) & {p for p, _ in te}


def test_cross_validate_rejects_bad_arguments(tmp_path):
    with pytest.raises(ValueError, match="folds must be >= 2"):
        cross_validate(str(tmp_path), str(tmp_path / "o"), folds=1)
    with pytest.raises(ValueError, match="split"):
        cross_validate(str(tmp_path), str(tmp_path / "o"), folds=2, split_seed=3)
    with pytest.raises(ValueError, match="split"):
        cross_validate(str(tmp_path), str(tmp_path / "o"), folds=2, splits=None)


def test_cli_parses_and_passes_options(monkeypatch):
    seen = {}

    def fake(data_dir, out_dir, **kw):
        seen.update(kw, data_dir=data_dir, out_dir=out_dir)
        return {"per_fold": [], "metrics": {}}

    monkeypatch.setattr(cv_mod, "cross_validate", fake)
    monkeypatch.setattr(cv_mod, "_print_summary", lambda summary: None)
    cv_mod.main(["--data_dir", "D", "--out_dir", "O", "--folds", "4", "--seed", "3",
                 "--arch", "resnet34", "--strategy", "staged", "--resize", "pad",
                 "--augment", "none", "--epochs", "2", "--lr", "0.001",
                 "--batch_size", "8", "--patience", "3", "--no_pretrained",
                 "--threshold_strategy", "target_recall", "--target_recall", "0.9"])
    assert seen == {"data_dir": "D", "out_dir": "O", "folds": 4, "seed": 3,
                    "arch": "resnet34", "strategy": "staged", "resize": "pad",
                    "augment": "none", "epochs": 2, "lr": 0.001, "batch_size": 8,
                    "patience": 3, "pretrained": False,
                    "threshold_strategy": "target_recall", "target_recall": 0.9,
                    "head_epochs": 10, "head_lr": 1e-3, "backbone_lr": 1e-5,
                    "weight_decay": 1e-4}


def test_cli_reports_value_errors_via_parser(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cv_mod.main(["--data_dir", str(tmp_path), "--out_dir", str(tmp_path / "o"),
                     "--folds", "1"])
    assert "folds must be >= 2" in capsys.readouterr().err
