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
    import brain_tumor.evaluate as ev
    root = _make_root(tmp_path)
    ckpt = tmp_path / "pad.pt"
    train(str(root), str(ckpt), epochs=1, batch_size=4, pretrained=False,
          device="cpu", resize="pad")
    seen = []
    real = ev.build_transforms
    monkeypatch.setattr(ev, "build_transforms",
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
