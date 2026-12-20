"""train(): --arch, validation-tuned decision threshold and explicit splits."""
import shutil

import numpy as np
import pytest
import torch

import brain_tumor.train as train_mod
from brain_tumor.inference import load_trained, predict_items
from brain_tumor.train import (
    THRESHOLD_STRATEGIES,
    build_parser,
    choose_threshold,
    threshold_metrics,
    train,
)
from tests.conftest import make_image

# ---------------------------------------------------------------------------
# choose_threshold: pure function, hand-computed cases.
#
# probs   0.9 0.8 0.7 0.6 0.4 0.3 0.2 0.1
# labels   1   1   0   1   0   1   0   0      (4 tumors, 4 non-tumors)
#
# threshold t -> predicted tumor iff p >= t
#   t    TP FP  TPR   FPR   TPR-FPR
#  0.9   1  0  0.25  0.00   0.25
#  0.8   2  0  0.50  0.00   0.50
#  0.7   2  1  0.50  0.25   0.25
#  0.6   3  1  0.75  0.25   0.50
#  0.4   3  2  0.75  0.50   0.25
#  0.3   4  2  1.00  0.50   0.50
#  0.2   4  3  1.00  0.75   0.25
#  0.1   4  4  1.00  1.00   0.00
# ---------------------------------------------------------------------------
PROBS = [0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1]
LABELS = [1, 1, 0, 1, 0, 1, 0, 0]


def test_strategies_constant():
    assert THRESHOLD_STRATEGIES == ("fixed", "target_recall", "youden")


def test_fixed_is_always_half():
    assert choose_threshold(PROBS, LABELS, "fixed", 0.95) == 0.5
    assert choose_threshold([0.99, 0.98], [0, 0], "fixed", 0.95) == 0.5


@pytest.mark.parametrize("target, expected", [
    (1.0, 0.3),    # all 4 tumors need p >= t
    (0.76, 0.3),   # 3/4 = 0.75 < 0.76, so 4/4 needed
    (0.75, 0.6),   # 3/4 at t=0.6 (0.7 gives only 2/4)
    (0.5, 0.8),    # 2/4 at t=0.8
    (0.26, 0.8),
    (0.25, 0.9),   # 1/4 at the highest probability
    (0.01, 0.9),
])
def test_target_recall_picks_highest_threshold_meeting_target(target, expected):
    t = choose_threshold(PROBS, LABELS, "target_recall", target)
    assert t == pytest.approx(expected)
    assert threshold_metrics(PROBS, LABELS, t)["recall"] >= target


def test_target_recall_is_order_independent():
    order = [5, 2, 7, 0, 3, 6, 1, 4]
    probs = [PROBS[i] for i in order]
    labels = [LABELS[i] for i in order]
    assert choose_threshold(probs, labels, "target_recall", 0.75) == pytest.approx(0.6)


def test_target_recall_with_tied_probabilities():
    # every candidate is 0.5; 0.5 gives recall 1
    assert choose_threshold([0.5, 0.5, 0.5], [1, 0, 1], "target_recall", 1.0) == 0.5
    # tumors tied at 0.7, a non-tumor above: 0.7 is the highest with recall 1
    assert choose_threshold([0.9, 0.7, 0.7, 0.2], [0, 1, 1, 0],
                            "target_recall", 1.0) == pytest.approx(0.7)


def test_target_recall_without_tumors_falls_back_to_half():
    assert choose_threshold([0.9, 0.2], [0, 0], "target_recall", 0.95) == 0.5


def test_youden_maximises_tpr_minus_fpr_ties_go_to_higher_threshold():
    # J = 0.5 at t = 0.8, 0.6 and 0.3 -> the highest, 0.8
    assert choose_threshold(PROBS, LABELS, "youden", 0.95) == pytest.approx(0.8)


def test_youden_perfect_separation_and_unique_maximum():
    assert choose_threshold([0.9, 0.8, 0.3, 0.2], [1, 1, 0, 0],
                            "youden", 0.95) == pytest.approx(0.8)
    # probs 0.9(0) 0.7(1) 0.6(1) 0.4(0) 0.35(1) 0.1(0); P=3, N=3
    # t=0.9 J=-1/3; 0.7 J=1/3-1/3=0; 0.6 J=2/3-1/3=1/3; 0.4 J=2/3-2/3=0;
    # 0.35 J=1-2/3=1/3; 0.1 J=0  -> tie 0.6 / 0.35 -> 0.6
    assert choose_threshold([0.9, 0.7, 0.6, 0.4, 0.35, 0.1], [0, 1, 1, 0, 1, 0],
                            "youden", 0.95) == pytest.approx(0.6)


def test_youden_single_class_falls_back_to_half():
    assert choose_threshold([0.9, 0.2], [0, 0], "youden", 0.95) == 0.5
    assert choose_threshold([0.9, 0.2], [1, 1], "youden", 0.95) == 0.5


def test_choose_threshold_accepts_numpy_and_torch():
    assert choose_threshold(np.array(PROBS), np.array(LABELS),
                            "target_recall", 0.75) == pytest.approx(0.6)
    t = choose_threshold(torch.tensor(PROBS), torch.tensor(LABELS), "youden", 0.95)
    assert isinstance(t, float) and t == pytest.approx(0.8)


def test_choose_threshold_rejects_bad_arguments():
    with pytest.raises(ValueError, match="threshold_strategy"):
        choose_threshold(PROBS, LABELS, "best", 0.95)
    for bad in (0.0, -0.1, 1.01, float("nan")):
        with pytest.raises(ValueError, match="target_recall"):
            choose_threshold(PROBS, LABELS, "target_recall", bad)
    with pytest.raises(ValueError, match="same length"):
        choose_threshold([0.1, 0.2], [1], "youden", 0.95)


def test_threshold_metrics_hand_computed():
    m = threshold_metrics(PROBS, LABELS, 0.6)   # TP=3 FP=1 FN=1
    assert m["recall"] == pytest.approx(0.75)
    assert m["precision"] == pytest.approx(0.75)
    m = threshold_metrics(PROBS, LABELS, 0.95)  # nothing predicted tumor
    assert m == {"recall": 0.0, "precision": 0.0}
    m = threshold_metrics([0.9], [0], 0.5)      # no tumors at all
    assert m == {"recall": 0.0, "precision": 0.0}


# ---------------------------------------------------------------------------
# train() integration (tiny synthetic data, pretrained=False, CPU)
# ---------------------------------------------------------------------------
def _make_root(tmp_path, n=12):
    root = tmp_path / "data"
    for cls, base in (("tumor", 0), ("no_tumor", 1000)):
        d = root / cls
        d.mkdir(parents=True)
        for i in range(n):
            make_image(base + i).save(d / f"img{i}.png")
    return root


def _train(root, out, **kw):
    kw = {"epochs": 1, "batch_size": 4, "pretrained": False, "device": "cpu", **kw}
    return train(str(root), str(out), **kw)


def test_default_records_resnet18_and_fixed_half_threshold(tmp_path):
    root = _make_root(tmp_path)
    out = tmp_path / "best.pt"
    res = _train(root, out)
    ckpt = torch.load(out, weights_only=True)
    cfg = ckpt["config"]
    assert cfg["arch"] == "resnet18"
    assert cfg["threshold_strategy"] == "fixed"
    assert cfg["threshold"] == 0.5
    assert cfg["target_recall"] == pytest.approx(0.95)
    assert res["threshold"] == 0.5 and res["threshold_strategy"] == "fixed"
    assert 0.0 <= res["val_recall_at_threshold"] <= 1.0
    assert 0.0 <= res["val_precision_at_threshold"] <= 1.0
    # everything else of the checkpoint is still there after the re-save
    for key in ("model_state", "train_items", "val_items", "test_items",
                "seed", "class_names", "best_epoch", "best_val_loss"):
        assert key in ckpt
    assert load_trained(str(out), device="cpu").threshold == 0.5


def test_arch_is_built_and_recorded(tmp_path, monkeypatch):
    seen = []
    real = train_mod.build_model

    def spy(pretrained=True, arch="resnet18"):
        seen.append(arch)
        return real(pretrained=pretrained, arch=arch)

    monkeypatch.setattr(train_mod, "build_model", spy)
    root = _make_root(tmp_path)
    out = tmp_path / "r34.pt"
    _train(root, out, arch="resnet34")
    assert seen and set(seen) == {"resnet34"}
    assert torch.load(out, weights_only=True)["config"]["arch"] == "resnet34"
    assert load_trained(str(out), device="cpu").arch == "resnet34"


def test_staged_strategy_works_with_another_arch(tmp_path):
    root = _make_root(tmp_path)
    out = tmp_path / "s34.pt"
    res = _train(root, out, arch="resnet34", strategy="staged", head_epochs=1)
    assert res["epochs_run"] == 2
    assert torch.load(out, weights_only=True)["config"]["arch"] == "resnet34"


@pytest.mark.parametrize("strategy", ["target_recall", "youden"])
def test_tuned_threshold_matches_choose_threshold_on_val_only(tmp_path, strategy):
    root = _make_root(tmp_path)
    out = tmp_path / f"{strategy}.pt"
    res = _train(root, out, threshold_strategy=strategy, target_recall=0.9)
    ckpt = torch.load(out, weights_only=True)
    cfg = ckpt["config"]
    assert cfg["threshold_strategy"] == strategy
    assert cfg["target_recall"] == pytest.approx(0.9)
    assert cfg["threshold"] == pytest.approx(res["threshold"])

    tm = load_trained(str(out), device="cpu")
    val_items = [(str(root / r), l) for r, l in ckpt["val_items"]]
    probs, labels = predict_items(tm, val_items)
    expected = choose_threshold(probs, labels, strategy, 0.9)
    assert res["threshold"] == pytest.approx(expected, abs=1e-6)
    assert tm.threshold == pytest.approx(expected, abs=1e-6)
    m = threshold_metrics(probs, labels, res["threshold"])
    assert res["val_recall_at_threshold"] == pytest.approx(m["recall"])
    assert res["val_precision_at_threshold"] == pytest.approx(m["precision"])
    if strategy == "target_recall" and any(labels):
        assert res["val_recall_at_threshold"] >= 0.9


def test_threshold_tuning_never_loads_the_test_split(tmp_path, monkeypatch):
    loaded = []
    real = train_mod.MRIDataset

    class Spy(real):
        def __init__(self, items, transform):
            loaded.extend(p for p, _ in items)
            super().__init__(items, transform)

    monkeypatch.setattr(train_mod, "MRIDataset", Spy)
    root = _make_root(tmp_path)
    out = tmp_path / "b.pt"
    _train(root, out, threshold_strategy="target_recall")
    ckpt = torch.load(out, weights_only=True)
    test_paths = {str(root / r) for r, _ in ckpt["test_items"]}
    assert test_paths and not (test_paths & {str(p) for p in loaded})


@pytest.mark.parametrize("kw, match", [
    ({"arch": "vgg16"}, "arch"),
    ({"threshold_strategy": "best"}, "threshold_strategy"),
    ({"target_recall": 0.0}, "target_recall"),
    ({"target_recall": 1.5}, "target_recall"),
])
def test_train_rejects_bad_new_arguments(tmp_path, kw, match):
    with pytest.raises(ValueError, match=match):
        _train(tmp_path / "missing", tmp_path / "o.pt", **kw)


def test_cli_new_flags_and_defaults():
    p = build_parser()
    a = p.parse_args(["--data_dir", "d", "--out", "o.pt"])
    assert a.arch == "resnet18"
    assert a.threshold_strategy == "fixed"
    assert a.target_recall == pytest.approx(0.95)
    a = p.parse_args(["--data_dir", "d", "--out", "o.pt", "--arch", "resnet50",
                      "--threshold_strategy", "youden", "--target_recall", "0.9"])
    assert (a.arch, a.threshold_strategy, a.target_recall) == ("resnet50", "youden", 0.9)
    with pytest.raises(SystemExit):
        p.parse_args(["--data_dir", "d", "--out", "o.pt", "--arch", "vgg16"])


def test_cli_rejects_bad_target_recall_via_parser_error(tmp_path, capsys):
    with pytest.raises(SystemExit):
        train_mod.main(["--data_dir", str(tmp_path), "--out", str(tmp_path / "o.pt"),
                        "--target_recall", "2"])
    assert "target_recall" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# explicit splits
# ---------------------------------------------------------------------------
def _abs_items(root, cls, label, idx):
    return [(str(root / cls / f"img{i}.png"), label) for i in idx]


def test_explicit_splits_are_used_as_given(tmp_path):
    root = _make_root(tmp_path)
    tr = _abs_items(root, "tumor", 1, range(8)) + _abs_items(root, "no_tumor", 0, range(8))
    va = _abs_items(root, "tumor", 1, [8, 9]) + _abs_items(root, "no_tumor", 0, [8, 9])
    te = _abs_items(root, "tumor", 1, [10, 11]) + _abs_items(root, "no_tumor", 0, [10, 11])
    out = tmp_path / "b.pt"
    _train(root, out, splits=(tr, va, te))
    ckpt = torch.load(out, weights_only=True)
    assert sorted(ckpt["train_items"]) == sorted(train_mod._relative(tr, str(root)))
    assert sorted(ckpt["val_items"]) == sorted(train_mod._relative(va, str(root)))
    assert sorted(ckpt["test_items"]) == sorted(train_mod._relative(te, str(root)))
    assert ckpt["config"]["explicit_splits"] is True


def test_explicit_splits_still_run_the_duplicate_audit(tmp_path):
    root = _make_root(tmp_path)
    shutil.copy(root / "tumor" / "img0.png", root / "tumor" / "copy.png")
    tr = _abs_items(root, "tumor", 1, range(8)) + _abs_items(root, "no_tumor", 0, range(8))
    va = _abs_items(root, "tumor", 1, [8, 9]) + _abs_items(root, "no_tumor", 0, [8, 9])
    te = [(str(root / "tumor" / "copy.png"), 1)] + _abs_items(root, "no_tumor", 0, [10])
    with pytest.raises(RuntimeError, match="near-duplicate"):
        _train(root, tmp_path / "b.pt", splits=(tr, va, te))


def test_explicit_splits_reject_empty_train_or_val(tmp_path):
    root = _make_root(tmp_path)
    tr = _abs_items(root, "tumor", 1, range(4))
    with pytest.raises(ValueError, match="val"):
        _train(root, tmp_path / "b.pt", splits=(tr, [], []))
    with pytest.raises(ValueError, match="train"):
        _train(root, tmp_path / "b.pt", splits=([], tr, []))
    with pytest.raises(ValueError, match="splits"):
        _train(root, tmp_path / "b.pt", splits=(tr, tr))


def test_explicit_splits_reject_a_single_image_train_split(tmp_path):
    # drop_last would leave zero batches (and BatchNorm needs > 1 sample)
    root = _make_root(tmp_path)
    tr = _abs_items(root, "tumor", 1, [0])
    va = _abs_items(root, "tumor", 1, [8]) + _abs_items(root, "no_tumor", 0, [8])
    with pytest.raises(ValueError, match="train split"):
        _train(root, tmp_path / "b.pt", splits=(tr, va, []))


# ---------------------------------------------------------------------------
# class-weighted loss is aggregated as a dataset-level weighted mean
# ---------------------------------------------------------------------------
def _weighted_setup(n=40):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 5, generator=g)
    y = torch.tensor([1] * 9 + [0] * (n - 9))[torch.randperm(n, generator=g)]
    model = torch.nn.Linear(5, 2)
    torch.nn.init.normal_(model.weight, generator=g)
    weight = torch.tensor([0.6, 3.0])
    return x, y, model, weight


@pytest.mark.parametrize("batch_size", [1, 3, 8, 16, 40])
def test_val_loss_is_batch_size_independent_weighted_mean(batch_size):
    from torch.utils.data import DataLoader, TensorDataset
    x, y, model, weight = _weighted_setup()
    criterion = torch.nn.CrossEntropyLoss(weight=weight)
    with torch.no_grad():
        full = criterion(model(x), y).item()  # sum(w_i l_i) / sum(w_i)
    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)
    val = train_mod._evaluate(model, loader, criterion, "cpu")
    assert val["loss"] == pytest.approx(full, rel=1e-5)


def test_weighted_loss_sum_helper_matches_reduction_sum():
    x, y, model, weight = _weighted_setup()
    criterion = torch.nn.CrossEntropyLoss(weight=weight)
    with torch.no_grad():
        logits = model(x)
        loss = criterion(logits, y)
    total, w = train_mod._weighted_loss_parts(loss, y, criterion)
    expected = torch.nn.CrossEntropyLoss(weight=weight, reduction="sum")(logits, y)
    assert total == pytest.approx(expected.item(), rel=1e-5)
    assert w == pytest.approx(weight[y].sum().item())
    unweighted = torch.nn.CrossEntropyLoss()
    total, w = train_mod._weighted_loss_parts(unweighted(logits, y), y, unweighted)
    assert w == len(y)
