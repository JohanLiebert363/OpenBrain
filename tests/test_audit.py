"""Shortcut audit (brain_tumor.audit) and per-source metrics (brain_tumor.source_eval)."""
import numpy as np
import pytest
from PIL import Image

from brain_tumor import audit as A
from brain_tumor import source_eval as SE


# ------------------------------------------------------------- baselines

def test_baseline_detects_planted_size_shortcut():
    rng = np.random.default_rng(0)
    n = 80
    y = np.array([0, 1] * (n // 2))
    w = np.where(y == 1, 300, 240) + rng.integers(-5, 6, n)
    h = np.where(y == 1, 240, 300) + rng.integers(-5, 6, n)
    X = np.c_[w, h, w / h]
    res = A.baseline_auc(X, y, groups=np.arange(n))
    assert res["auc"] > 0.95 and res["accuracy"] > 0.9


def test_baseline_on_constant_features_is_exactly_chance_and_flagged():
    y = np.array([0, 1] * 30)
    X = np.tile([224.0, 224.0, 1.0], (60, 1))
    res = A.baseline_auc(X, y, groups=np.arange(60))
    assert res["auc"] == 0.5
    assert res["constant_features"] is True


def test_baseline_keeps_duplicate_groups_in_one_fold():
    # every image has an identical twin with the same label; features are
    # pure noise, so only a fold leak could make them predictive
    rng = np.random.default_rng(1)
    base = rng.normal(size=(40, 3))
    X = np.repeat(base, 2, axis=0)
    y = np.repeat(np.array([0, 1] * 20), 2)
    groups = np.repeat(np.arange(40), 2)
    res = A.baseline_auc(X, y, groups=groups)
    assert res["auc"] < 0.75


def test_baseline_reports_none_for_single_class():
    res = A.baseline_auc(np.zeros((10, 2)), np.ones(10, int), groups=np.arange(10))
    assert res["auc"] is None


# --------------------------------------------------------- association

def test_cramers_v_perfect_confounding_is_one():
    src = ["a"] * 10 + ["b"] * 10
    lab = [0] * 10 + [1] * 10
    assert A.cramers_v(src, lab) == pytest.approx(1.0)


def test_cramers_v_independent_is_zero():
    src = ["a", "a", "b", "b"] * 5
    lab = [0, 1, 0, 1] * 5
    assert A.cramers_v(src, lab) == pytest.approx(0.0, abs=1e-9)


# ------------------------------------------------------------- features

def _gradient(h=96, w=128):
    yy, xx = np.mgrid[:h, :w]
    return ((xx * 1.5 + yy) % 256).astype(np.uint8)


def test_jpeg_blockiness_higher_for_low_quality_jpeg(tmp_path):
    g = _gradient()
    rng = np.random.default_rng(0)
    g = np.clip(g + rng.normal(0, 6, g.shape), 0, 255).astype(np.uint8)
    Image.fromarray(g).save(tmp_path / "a.png")
    Image.fromarray(g).save(tmp_path / "a.jpg", quality=15)
    b_png = A.image_features(tmp_path / "a.png")["jpeg_blockiness"]
    b_jpg = A.image_features(tmp_path / "a.jpg")["jpeg_blockiness"]
    assert b_jpg > b_png


def test_image_features_reports_file_properties(tmp_path):
    Image.fromarray(_gradient(), "L").convert("RGB").save(tmp_path / "x.jpg")
    f = A.image_features(tmp_path / "x.jpg")
    assert f["format"] == "JPEG" and f["mode"] == "RGB"
    assert (f["width"], f["height"]) == (128, 96)
    assert f["aspect"] == pytest.approx(128 / 96)
    assert f["file_size"] > 0
    for k in ("border_mean", "background_frac", "fg_mean", "content_aspect", "mask_frac"):
        assert k in f


# ---------------------------------------------------------- per-source

def _rows():
    # source s1: 2 tumors (1 caught), 2 no_tumor (1 false alarm); s2: tumors only
    return [
        {"path": "data\\tumor\\s1\\a.png", "label": "1", "prob": "0.9", "pred": "1"},
        {"path": "data/tumor/s1/b.png", "label": "1", "prob": "0.2", "pred": "0"},
        {"path": "data/no_tumor/s1/c.png", "label": "0", "prob": "0.7", "pred": "1"},
        {"path": "data/no_tumor/s1/d.png", "label": "0", "prob": "0.1", "pred": "0"},
        {"path": "data/tumor/s2/e.png", "label": "1", "prob": "0.8", "pred": "1"},
    ]


def test_source_of_reads_folder_after_class():
    assert SE.source_of("data_mix\\tumor\\br35h\\x.png") == "br35h"
    assert SE.source_of("data/no_tumor/kaggle253/y.jpg.png") == "kaggle253"
    assert SE.source_of("data/tumor/figshare_sartaj_glioma/z.jpg") == "figshare_sartaj"
    assert SE.source_of("data/tumor/z.jpg") == "(none)"


def test_per_source_metrics_known_values():
    res = SE.per_source_metrics(_rows())
    s1 = res["s1"]
    assert (s1["n"], s1["n_tumor"], s1["n_no_tumor"]) == (4, 2, 2)
    assert s1["recall"] == 0.5 and s1["specificity"] == 0.5
    assert s1["precision"] == 0.5 and s1["f1"] == 0.5 and s1["accuracy"] == 0.5
    assert s1["roc_auc"] == pytest.approx(0.75)
    assert s1["confusion_matrix"] == [[1, 1], [1, 1]]
    assert res["ALL"]["n"] == 5


def test_per_source_metrics_single_class_source_has_no_auc_or_specificity():
    s2 = SE.per_source_metrics(_rows())["s2"]
    assert s2["recall"] == 1.0
    assert s2["specificity"] is None and s2["roc_auc"] is None
    assert s2["binary_evaluable"] is False
