import json

import pytest
import torch

from brain_tumor.ensemble import check_same_split, ensemble, main, roc_auc
from brain_tumor.inference import load_trained, predict_items
from brain_tumor.model import build_model
from tests.conftest import make_image

METRIC_KEYS = ("confusion_matrix", "false_negatives", "false_positives",
               "tumor_recall", "tumor_precision", "accuracy", "roc_auc")


def _data(tmp_path, n=3):
    """tmp_path/data with n tumor and n no_tumor images; returns (root, rel items)."""
    root = tmp_path / "data"
    items = []
    for cls, label, base in (("tumor", 1, 0), ("no_tumor", 0, 500)):
        (root / cls).mkdir(parents=True)
        for i in range(n):
            make_image(base + i, size=(80, 120)).save(root / cls / f"img{i}.png")
            items.append((f"{cls}/img{i}.png", label))
    return root, items


def _ckpt(tmp_path, name, test_items, arch="resnet18", resize="stretch",
          val_items=None, seed=0, threshold=None):
    torch.manual_seed(seed)
    model = build_model(pretrained=False, arch=arch)
    config = {"arch": arch, "resize": resize}
    if threshold is not None:
        config["threshold"] = threshold
    ckpt = {"model_state": model.state_dict(), "test_items": list(test_items),
            "class_names": ["no_tumor", "tumor"], "config": config}
    if val_items is not None:
        ckpt["val_items"] = list(val_items)
    path = tmp_path / name
    torch.save(ckpt, path)
    return str(path)


def test_roc_auc_values_and_single_class():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert roc_auc([1, 1], [0.3, 0.9]) is None
    assert roc_auc([0, 0], [0.3, 0.9]) is None


def test_ensemble_averages_member_probabilities(tmp_path):
    root, items = _data(tmp_path)
    a = _ckpt(tmp_path, "a.pt", items, seed=0)
    b = _ckpt(tmp_path, "b.pt", items, seed=1)
    res = ensemble([a, b], str(root), device="cpu")
    assert res["n_test"] == len(items) and res["threshold"] == 0.5
    assert len(res["members"]) == 2
    for block in [res["ensemble"]] + res["members"]:
        for k in METRIC_KEYS:
            assert k in block
    expected = []
    for path in (a, b):
        tm = load_trained(path, device="cpu")
        full = [(str(root / rel), lab) for rel, lab in items]
        expected.append(predict_items(tm, full)[0])
    for pred, pa, pb in zip(res["predictions"], *expected):
        assert pred["member_probs"] == pytest.approx([pa, pb], abs=1e-6)
        assert pred["prob"] == pytest.approx((pa + pb) / 2, abs=1e-6)
        assert pred["predicted"] == int(pred["prob"] >= 0.5)
    assert [p["label"] for p in res["predictions"]] == [lab for _, lab in items]


def test_ensemble_mixed_arch_and_resize(tmp_path):
    root, items = _data(tmp_path, n=2)
    a = _ckpt(tmp_path, "a.pt", items, arch="resnet18", resize="stretch")
    b = _ckpt(tmp_path, "b.pt", items, arch="resnet34", resize="pad", seed=1)
    res = ensemble([a, b], str(root), device="cpu", tta=True)
    assert [m["arch"] for m in res["members"]] == ["resnet18", "resnet34"]
    assert [m["resize"] for m in res["members"]] == ["stretch", "pad"]
    assert res["tta"] is True


def test_ensemble_threshold_applies_to_ensemble_and_members(tmp_path):
    root, items = _data(tmp_path, n=2)
    a = _ckpt(tmp_path, "a.pt", items, threshold=0.9)
    b = _ckpt(tmp_path, "b.pt", items, seed=1)
    res = ensemble([a, b], str(root), device="cpu", threshold=0.0)
    for block in [res["ensemble"]] + res["members"]:
        assert block["false_negatives"] == 0 and block["tumor_recall"] == 1.0
    assert res["members"][0]["checkpoint_threshold"] == 0.9
    assert res["members"][1]["checkpoint_threshold"] == 0.5


def test_ensemble_rejects_different_test_splits(tmp_path):
    root, items = _data(tmp_path)
    a = _ckpt(tmp_path, "a.pt", items)
    b = _ckpt(tmp_path, "b.pt", items[1:])
    with pytest.raises(ValueError, match="test split"):
        ensemble([a, b], str(root), device="cpu")


def test_ensemble_accepts_same_test_split_in_other_order(tmp_path):
    root, items = _data(tmp_path, n=2)
    a = _ckpt(tmp_path, "a.pt", items)
    b = _ckpt(tmp_path, "b.pt", list(reversed(items)))
    res = ensemble([a, b], str(root), device="cpu")
    assert res["n_test"] == len(items)


def test_ensemble_rejects_different_val_splits(tmp_path):
    root, items = _data(tmp_path, n=2)
    a = _ckpt(tmp_path, "a.pt", items, val_items=[("tumor/v0.png", 1)])
    b = _ckpt(tmp_path, "b.pt", items, val_items=[("tumor/v1.png", 1)])
    with pytest.raises(ValueError, match="validation split"):
        ensemble([a, b], str(root), device="cpu")


def test_check_same_split_ignores_val_when_not_stored_everywhere():
    t = [("tumor/a.png", 1)]
    check_same_split([{"test_items": t, "val_items": [("x.png", 0)]},
                      {"test_items": t}], ["a.pt", "b.pt"])


def test_ensemble_needs_two_distinct_checkpoints(tmp_path):
    root, items = _data(tmp_path, n=1)
    a = _ckpt(tmp_path, "a.pt", items)
    with pytest.raises(ValueError, match="at least 2"):
        ensemble([a], str(root), device="cpu")
    with pytest.raises(ValueError, match="more than once"):
        ensemble([a, a], str(root), device="cpu")


def test_ensemble_rejects_bad_threshold(tmp_path):
    root, items = _data(tmp_path, n=1)
    a = _ckpt(tmp_path, "a.pt", items)
    b = _ckpt(tmp_path, "b.pt", items, seed=1)
    with pytest.raises(ValueError, match="threshold"):
        ensemble([a, b], str(root), device="cpu", threshold=1.5)


def test_ensemble_missing_images(tmp_path):
    root, items = _data(tmp_path, n=2)
    items = items + [("tumor/gone1.png", 1), ("tumor/gone2.png", 1)]
    a = _ckpt(tmp_path, "a.pt", items)
    b = _ckpt(tmp_path, "b.pt", items, seed=1)
    with pytest.raises(FileNotFoundError, match="2 of 6 test images missing"):
        ensemble([a, b], str(root), device="cpu")


def test_ensemble_cli_writes_json(tmp_path, capsys):
    root, items = _data(tmp_path, n=2)
    a = _ckpt(tmp_path, "a.pt", items)
    b = _ckpt(tmp_path, "b.pt", items, seed=1)
    out = tmp_path / "res" / "ens.json"
    main(["--checkpoints", a, b, "--data_dir", str(root), "--tta",
          "--threshold", "0.4", "--json", str(out)])
    res = json.loads(out.read_text())
    assert res["threshold"] == 0.4 and res["tta"] is True
    assert len(res["members"]) == 2 and "roc_auc" in res["ensemble"]
    printed = capsys.readouterr().out
    assert "ensemble" in printed and "a.pt" in printed


def test_ensemble_cli_clean_error_on_split_mismatch(tmp_path):
    root, items = _data(tmp_path, n=2)
    a = _ckpt(tmp_path, "a.pt", items)
    b = _ckpt(tmp_path, "b.pt", items[:1])
    with pytest.raises(SystemExit) as e:
        main(["--checkpoints", a, b, "--data_dir", str(root)])
    assert e.value.code == 2


def test_ensemble_cli_clean_error_on_corrupt_image(tmp_path):
    root, items = _data(tmp_path, n=2)
    (root / "tumor" / "img0.png").write_bytes(b"not an image")
    a = _ckpt(tmp_path, "a.pt", items)
    b = _ckpt(tmp_path, "b.pt", items, seed=1)
    with pytest.raises(SystemExit) as e:
        main(["--checkpoints", a, b, "--data_dir", str(root)])
    assert e.value.code == 2


def test_ensemble_cli_clean_error_on_state_dict_mismatch(tmp_path):
    root, items = _data(tmp_path, n=2)
    a = _ckpt(tmp_path, "a.pt", items)
    bad = tmp_path / "bad.pt"
    torch.save({"model_state": build_model(pretrained=False).state_dict(),
                "test_items": items, "config": {"arch": "resnet34"}}, bad)
    with pytest.raises(SystemExit) as e:
        main(["--checkpoints", a, str(bad), "--data_dir", str(root)])
    assert e.value.code == 2
