import csv

import pytest
import torch

from brain_tumor.model import build_model
from brain_tumor.predict import (
    CSV_COLUMNS,
    DISCLAIMER,
    collect_images,
    main,
    predict_paths,
)
from brain_tumor.inference import load_trained
from tests.conftest import make_image


def _ckpt(tmp_path, config=None):
    torch.manual_seed(0)
    model = build_model(pretrained=False)
    path = tmp_path / "model.pt"
    torch.save({"model_state": model.state_dict(), "test_items": [],
                "config": config or {}}, path)
    return str(path)


@pytest.fixture
def image_dir(tmp_path):
    root = tmp_path / "scans"
    (root / "b_patient").mkdir(parents=True)
    (root / ".hidden_dir").mkdir()
    make_image(1).save(root / "z.png")
    make_image(2).save(root / "a.png")
    make_image(3).save(root / "b_patient" / "c.png")
    make_image(4).save(root / ".hidden.png")
    make_image(5).save(root / ".hidden_dir" / "x.png")
    (root / "broken.png").write_bytes(b"not an image")
    return root


def test_collect_images_recursive_sorted_skips_hidden_and_unreadable(image_dir):
    with pytest.warns(UserWarning, match="broken.png"):
        paths = collect_images(str(image_dir))
    rel = [p[len(str(image_dir)) + 1:].replace("\\", "/") for p in paths]
    assert rel == ["a.png", "b_patient/c.png", "z.png"]
    with pytest.warns(UserWarning):
        assert collect_images(str(image_dir)) == paths  # deterministic


def test_collect_images_single_file(tmp_path):
    p = tmp_path / "one.png"
    make_image(0).save(p)
    assert collect_images(str(p)) == [str(p)]


def test_collect_images_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        collect_images(str(tmp_path / "nope"))


def test_collect_images_refuses_when_no_images(tmp_path):
    (tmp_path / "notes.txt").write_text("hello")
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="no readable images"):
        collect_images(str(tmp_path))
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no readable images"):
        collect_images(str(empty))


def test_predict_paths_uses_checkpoint_threshold_and_override(tmp_path):
    paths = []
    for i in range(3):
        p = tmp_path / f"i{i}.png"
        make_image(i).save(p)
        paths.append(str(p))
    tm = load_trained(_ckpt(tmp_path, {"threshold": 0.0}), device="cpu")
    rows = predict_paths(tm, paths, batch_size=2)
    assert [r["path"] for r in rows] == paths
    assert all(r["prediction"] == "tumor" and r["threshold"] == 0.0 for r in rows)
    assert all(0.0 <= r["tumor_prob"] <= 1.0 for r in rows)

    rows = predict_paths(tm, paths, threshold=1.0, tta=True)
    for r in rows:
        assert r["threshold"] == 1.0
        assert r["prediction"] == ("tumor" if r["tumor_prob"] >= 1.0 else "no_tumor")


def test_predict_paths_rejects_bad_threshold(tmp_path):
    p = tmp_path / "i.png"
    make_image(0).save(p)
    tm = load_trained(_ckpt(tmp_path), device="cpu")
    with pytest.raises(ValueError, match="threshold"):
        predict_paths(tm, [str(p)], threshold=1.5)


def test_main_writes_csv_and_prints_disclaimer(tmp_path, image_dir, capsys):
    ckpt = _ckpt(tmp_path)
    out = tmp_path / "out" / "preds.csv"
    with pytest.warns(UserWarning):
        main(["--checkpoint", ckpt, "--input", str(image_dir),
              "--out_csv", str(out), "--batch_size", "2"])
    stdout = capsys.readouterr().out
    assert DISCLAIMER in stdout
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == CSV_COLUMNS
    assert len(rows) == 3
    assert all(r["disclaimer"] == DISCLAIMER for r in rows)
    assert all(r["prediction"] in ("tumor", "no_tumor") for r in rows)
    assert all(float(r["threshold"]) == 0.5 for r in rows)
    for r in rows:
        assert r["path"] in stdout


def test_main_errors_are_reported_by_argparse(tmp_path, capsys):
    ckpt = _ckpt(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit):
        main(["--checkpoint", ckpt, "--input", str(empty)])
    assert "no readable images" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--checkpoint", str(tmp_path / "missing.pt"), "--input", str(empty)])
    with pytest.raises(SystemExit):
        main(["--checkpoint", ckpt, "--input", str(empty), "--batch_size", "0"])
