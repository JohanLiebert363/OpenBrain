import os

import pytest
import torch

from brain_tumor.evaluate import compute_metrics, evaluate
from brain_tumor.model import load_checkpoint
from brain_tumor.train import train
from tests.conftest import make_image


def test_compute_metrics_known_values():
    m = compute_metrics([1, 1, 0, 0], [1, 0, 0, 0])
    assert m["tumor_recall"] == 0.5
    assert m["tumor_precision"] == 1.0
    assert m["accuracy"] == 0.75
    assert m["confusion_matrix"] == [[2, 0], [1, 1]]


def test_compute_metrics_no_predicted_tumor_does_not_divide_by_zero():
    m = compute_metrics([1, 1, 0, 0], [0, 0, 0, 0])
    assert m["tumor_precision"] == 0.0
    assert m["tumor_recall"] == 0.0
    assert m["accuracy"] == 0.5


def test_compute_metrics_single_class_still_2x2():
    m = compute_metrics([0, 0], [0, 0])
    assert m["confusion_matrix"] == [[2, 0], [0, 0]]


def _make_root(tmp_path, n=12):
    root = tmp_path / "data"
    for cls, base in (("tumor", 0), ("no_tumor", 1000)):
        d = root / cls
        d.mkdir(parents=True)
        for i in range(n):
            make_image(base + i).save(d / f"img{i}.png")
    return root


def test_evaluate_after_train_saves_confusion_matrix(tmp_path, capsys):
    root = _make_root(tmp_path)
    ckpt = tmp_path / "best.pt"
    train(str(root), str(ckpt), epochs=1, batch_size=4, pretrained=False, device="cpu")
    res = evaluate(str(ckpt), str(root), device="cpu")
    for k in ("confusion_matrix", "tumor_recall", "tumor_precision", "accuracy",
              "n_test", "confusion_matrix_path"):
        assert k in res
    assert res["n_test"] > 0
    assert res["confusion_matrix_path"] == str(tmp_path / "best_confusion_matrix.png")
    assert os.path.exists(res["confusion_matrix_path"])
    assert "recall" in capsys.readouterr().out.lower()


def test_evaluate_missing_files_gives_clear_error(tmp_path):
    root = _make_root(tmp_path)
    ckpt = tmp_path / "best.pt"
    train(str(root), str(ckpt), epochs=1, batch_size=4, pretrained=False, device="cpu")
    with pytest.raises(FileNotFoundError, match="missing"):
        evaluate(str(ckpt), str(tmp_path / "elsewhere"), device="cpu")


def test_load_checkpoint_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(str(tmp_path / "nope.pt"))


def test_load_checkpoint_missing_key_raises(tmp_path):
    p = tmp_path / "bad.pt"
    torch.save({"test_items": []}, p)
    with pytest.raises(ValueError, match="model_state"):
        load_checkpoint(str(p))


def test_main_missing_checkpoint_exits_with_message(tmp_path, capsys):
    from brain_tumor.evaluate import main
    with pytest.raises(SystemExit) as exc:
        main(["--checkpoint", str(tmp_path / "nope.pt"), "--data_dir", str(tmp_path)])
    assert exc.value.code != 0
    assert "checkpoint not found" in capsys.readouterr().err


def test_compute_metrics_reports_false_negatives_and_positives():
    m = compute_metrics([1, 1, 1, 0, 0], [1, 0, 0, 1, 0])
    assert m["false_negatives"] == 2
    assert m["false_positives"] == 1


def test_evaluate_prints_false_negatives(tmp_path, capsys):
    root = _make_root(tmp_path)
    ckpt = tmp_path / "best.pt"
    train(str(root), str(ckpt), epochs=1, batch_size=4, pretrained=False, device="cpu")
    capsys.readouterr()
    res = evaluate(str(ckpt), str(root), device="cpu")
    out = capsys.readouterr().out
    assert "False negatives (missed tumors)" in out
    assert res["false_negatives"] == res["confusion_matrix"][1][0]


def test_evaluate_uses_the_checkpoints_resize_mode(tmp_path, monkeypatch):
    # evaluate loads images through the shared inference module
    import brain_tumor.inference as inf
    root = _make_root(tmp_path)
    ckpt = tmp_path / "pad.pt"
    train(str(root), str(ckpt), epochs=1, batch_size=4, pretrained=False,
          device="cpu", resize="pad")
    seen = []
    real = inf.build_transforms
    monkeypatch.setattr(inf, "build_transforms",
                        lambda train, **kw: seen.append(kw) or real(train, **kw))
    evaluate(str(ckpt), str(root), device="cpu")
    assert seen and seen[0].get("resize") == "pad"


def test_old_checkpoint_without_config_still_evaluates(tmp_path):
    root = _make_root(tmp_path)
    new = tmp_path / "new.pt"
    train(str(root), str(new), epochs=1, batch_size=4, pretrained=False, device="cpu")
    c = torch.load(new, weights_only=True)
    old = {k: c[k] for k in ("model_state", "test_items", "val_items",
                             "train_items", "seed", "class_names")}
    torch.save(old, tmp_path / "old.pt")
    res = evaluate(str(tmp_path / "old.pt"), str(root), device="cpu")
    assert res["n_test"] == len(old["test_items"])


# ---- v0.2: probabilities, threshold, AUC, CIs, calibration, JSON ------------

import csv  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402

import brain_tumor.evaluate as ev  # noqa: E402


def test_compute_metrics_adds_specificity_npv_f1():
    # TP=2 FN=1 FP=1 TN=3
    m = compute_metrics([1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0])
    assert m["specificity"] == pytest.approx(3 / 4)
    assert m["npv"] == pytest.approx(3 / 4)
    assert m["f1"] == pytest.approx(4 / 6)


def test_compute_metrics_new_keys_zero_when_undefined():
    m = compute_metrics([1, 1], [1, 1])
    assert m["specificity"] == 0.0 and m["npv"] == 0.0
    assert m["f1"] == 1.0


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One small trained checkpoint shared by the tests below (copy it before
    writing outputs next to it)."""
    tmp = tmp_path_factory.mktemp("ev")
    root = _make_root(tmp)
    ckpt = tmp / "best.pt"
    train(str(root), str(ckpt), epochs=1, batch_size=4, pretrained=False, device="cpu")
    return root, ckpt


def _copy_ckpt(trained, tmp_path, name="best.pt", edit=None):
    root, ckpt = trained
    dst = tmp_path / name
    if edit is None:
        shutil.copy(ckpt, dst)
    else:
        c = torch.load(ckpt, weights_only=True)
        edit(c)
        torch.save(c, dst)
    return root, dst


def _fake_probs(monkeypatch, probs_for):
    """Replace model inference: probs_for(items) -> list of P(tumor)."""
    seen = {}

    def fake(tm, items, tta=False, batch_size=32):
        seen["tta"] = tta
        return list(probs_for(items)), [int(lbl) for _, lbl in items]
    monkeypatch.setattr(ev, "predict_items", fake)
    return seen


def test_evaluate_reports_new_metrics_plots_and_json(trained, tmp_path, capsys):
    root, ckpt = _copy_ckpt(trained, tmp_path)
    res = evaluate(str(ckpt), str(root), device="cpu", n_boot=200)
    for k in ("specificity", "npv", "f1", "threshold", "tta", "roc_auc", "pr_auc",
              "brier", "ece", "confidence_intervals", "calibration_bins",
              "roc_curve_path", "pr_curve_path", "calibration_path", "json_path"):
        assert k in res, k
    assert res["threshold"] == 0.5 and res["tta"] is False
    base = str(tmp_path / "best")
    assert res["roc_curve_path"] == base + "_roc.png"
    assert res["pr_curve_path"] == base + "_pr.png"
    assert res["calibration_path"] == base + "_calibration.png"
    assert res["json_path"] == base + "_metrics.json"
    for k in ("confusion_matrix_path", "roc_curve_path", "pr_curve_path",
              "calibration_path", "json_path"):
        assert os.path.exists(res[k]), k
    with open(res["json_path"]) as f:
        saved = json.load(f)
    assert saved == json.loads(json.dumps(res))
    boot = res["confidence_intervals"]["bootstrap"]
    assert boot["n_boot"] == 200
    assert set(boot["metrics"]) >= {"accuracy", "tumor_recall", "tumor_precision",
                                    "specificity", "roc_auc"}
    assert "tumor_recall" in res["confidence_intervals"]["wilson"]
    out = capsys.readouterr().out
    assert "95% CI" in out and "ROC AUC" in out and "ECE" in out


def test_evaluate_json_is_strict_and_has_no_numpy_types(trained, tmp_path):
    root, ckpt = _copy_ckpt(trained, tmp_path)
    out = tmp_path / "m" / "metrics.json"
    res = evaluate(str(ckpt), str(root), device="cpu", n_boot=50, json_path=str(out))
    assert res["json_path"] == str(out)
    json.dumps(res, allow_nan=False)   # raises on NaN / numpy scalars

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        else:
            assert v is None or type(v) in (bool, int, float, str), type(v)
    walk(res)


def test_threshold_override_changes_predictions(trained, tmp_path, monkeypatch):
    root, ckpt = _copy_ckpt(trained, tmp_path)
    _fake_probs(monkeypatch, lambda items: [0.4] * len(items))
    low = evaluate(str(ckpt), str(root), device="cpu", n_boot=0, threshold=0.3)
    assert low["threshold"] == 0.3
    assert low["false_negatives"] == 0 and low["tumor_recall"] == 1.0
    default = evaluate(str(ckpt), str(root), device="cpu", n_boot=0)
    assert default["threshold"] == 0.5
    assert default["tumor_recall"] == 0.0


def test_threshold_is_inclusive(trained, tmp_path, monkeypatch):
    root, ckpt = _copy_ckpt(trained, tmp_path)
    _fake_probs(monkeypatch, lambda items: [0.5] * len(items))
    res = evaluate(str(ckpt), str(root), device="cpu", n_boot=0)
    assert res["false_negatives"] == 0


def test_default_threshold_comes_from_checkpoint(trained, tmp_path, monkeypatch):
    root, ckpt = _copy_ckpt(
        trained, tmp_path, "t.pt",
        edit=lambda c: c.setdefault("config", {}).update(threshold=0.25))
    _fake_probs(monkeypatch, lambda items: [0.3] * len(items))
    res = evaluate(str(ckpt), str(root), device="cpu", n_boot=0)
    assert res["threshold"] == 0.25
    assert res["false_negatives"] == 0


def test_invalid_threshold_rejected(trained, tmp_path):
    root, ckpt = _copy_ckpt(trained, tmp_path)
    with pytest.raises(ValueError, match="threshold"):
        evaluate(str(ckpt), str(root), device="cpu", threshold=1.5)


def test_tta_is_passed_to_inference(trained, tmp_path, monkeypatch):
    root, ckpt = _copy_ckpt(trained, tmp_path)
    seen = _fake_probs(monkeypatch, lambda items: [0.7] * len(items))
    res = evaluate(str(ckpt), str(root), device="cpu", n_boot=0, tta=True)
    assert seen["tta"] is True and res["tta"] is True


def test_tta_runs_for_real(trained, tmp_path):
    root, ckpt = _copy_ckpt(trained, tmp_path)
    res = evaluate(str(ckpt), str(root), device="cpu", n_boot=0, tta=True)
    assert res["tta"] is True and 0.0 <= res["brier"] <= 1.0


def test_n_boot_zero_disables_bootstrap_but_keeps_wilson(trained, tmp_path, capsys):
    root, ckpt = _copy_ckpt(trained, tmp_path)
    res = evaluate(str(ckpt), str(root), device="cpu", n_boot=0)
    assert res["confidence_intervals"]["bootstrap"] is None
    assert res["confidence_intervals"]["wilson"]["accuracy"]["n"] == res["n_test"]
    assert "bootstrap disabled" in capsys.readouterr().out


def test_perfect_separation_gives_auc_one(trained, tmp_path, monkeypatch):
    root, ckpt = _copy_ckpt(trained, tmp_path)
    _fake_probs(monkeypatch, lambda items: [0.9 if lbl == 1 else 0.1 for _, lbl in items])
    res = evaluate(str(ckpt), str(root), device="cpu", n_boot=100)
    assert res["roc_auc"] == 1.0 and res["pr_auc"] == 1.0
    assert res["accuracy"] == 1.0
    assert res["brier"] == pytest.approx(0.01)
    assert res["ece"] == pytest.approx(0.1)


def test_single_class_test_set_skips_roc_and_pr(trained, tmp_path, monkeypatch, capsys):
    def only_tumors(c):
        c["test_items"] = [it for it in c["test_items"] if int(it[1]) == 1]
    root, ckpt = _copy_ckpt(trained, tmp_path, "one.pt", edit=only_tumors)
    _fake_probs(monkeypatch, lambda items: [0.8] * len(items))
    res = evaluate(str(ckpt), str(root), device="cpu", n_boot=50)
    assert res["roc_auc"] is None and res["pr_auc"] is None
    assert res["roc_curve_path"] is None and res["pr_curve_path"] is None
    assert os.path.exists(res["calibration_path"])
    assert res["confidence_intervals"]["bootstrap"]["metrics"]["roc_auc"]["n_used"] == 0
    assert "n/a" in capsys.readouterr().out


def test_small_test_set_note(trained, tmp_path, capsys):
    root, ckpt = _copy_ckpt(trained, tmp_path)
    res = evaluate(str(ckpt), str(root), device="cpu", n_boot=0)
    assert res["n_test"] < 100
    assert "small test set" in capsys.readouterr().out.lower()


def test_missed_tumors_listed_first_and_csv(trained, tmp_path, monkeypatch, capsys):
    root, ckpt = _copy_ckpt(trained, tmp_path)
    # every tumor gets a distinct low probability -> all are false negatives
    _fake_probs(monkeypatch, lambda items: [
        0.01 * (i + 1) if lbl == 1 else 0.05 for i, (_, lbl) in enumerate(items)])
    csv_path = tmp_path / "per_image.csv"
    res = evaluate(str(ckpt), str(root), device="cpu", n_boot=0,
                   per_image_csv=str(csv_path))
    assert res["per_image_csv_path"] == str(csv_path)
    n_tumor = sum(res["confusion_matrix"][1])
    assert res["false_negatives"] == n_tumor > 0
    missed = res["missed_tumors"]
    assert [m["prob"] for m in missed] == sorted(m["prob"] for m in missed)
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["path", "label", "prob", "pred"]
    assert len(rows) == res["n_test"]
    head = rows[:n_tumor]
    assert all(r["label"] == "1" and r["pred"] == "0" for r in head)
    assert [float(r["prob"]) for r in head] == sorted(float(r["prob"]) for r in head)
    out = capsys.readouterr().out
    assert out.index("Missed tumors") < out.index("Tumor recall")


def test_main_writes_json_and_accepts_new_flags(trained, tmp_path, capsys):
    root, ckpt = _copy_ckpt(trained, tmp_path)
    ev.main(["--checkpoint", str(ckpt), "--data_dir", str(root), "--threshold", "0.4",
             "--tta", "--n_boot", "20", "--per_image_csv", str(tmp_path / "p.csv")])
    with open(tmp_path / "best_metrics.json") as f:
        saved = json.load(f)
    assert saved["threshold"] == 0.4 and saved["tta"] is True
    assert saved["confidence_intervals"]["bootstrap"]["n_boot"] == 20
    assert os.path.exists(tmp_path / "p.csv")


@pytest.mark.parametrize("args, msg", [(["--threshold", "1.5"], "threshold"),
                                       (["--n_boot", "-1"], "n_boot")])
def test_main_rejects_bad_values(trained, tmp_path, capsys, args, msg):
    root, ckpt = _copy_ckpt(trained, tmp_path)
    with pytest.raises(SystemExit) as exc:
        ev.main(["--checkpoint", str(ckpt), "--data_dir", str(root)] + args)
    assert exc.value.code != 0
    assert msg in capsys.readouterr().err


def test_main_corrupt_test_image_exits_with_message(trained, tmp_path, capsys):
    src_root, ckpt = _copy_ckpt(trained, tmp_path)
    root = tmp_path / "data_copy"
    shutil.copytree(src_root, root)
    rel = torch.load(ckpt, weights_only=True)["test_items"][0][0]
    with open(root / rel, "wb") as f:
        f.write(b"not an image")
    with pytest.raises(SystemExit) as exc:
        ev.main(["--checkpoint", str(ckpt), "--data_dir", str(root), "--n_boot", "0"])
    assert exc.value.code != 0
    err = capsys.readouterr().err
    assert "could not read" in err.lower()
    assert "Traceback" not in err


def test_main_mismatched_checkpoint_exits_with_message(trained, tmp_path, capsys):
    def break_weights(c):
        c["model_state"] = {k: v for k, v in c["model_state"].items()
                            if not k.startswith("fc.")}
    root, ckpt = _copy_ckpt(trained, tmp_path, "bad.pt", edit=break_weights)
    with pytest.raises(SystemExit) as exc:
        ev.main(["--checkpoint", str(ckpt), "--data_dir", str(root), "--n_boot", "0"])
    assert exc.value.code != 0
    assert "does not match" in capsys.readouterr().err
