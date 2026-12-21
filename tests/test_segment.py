import csv

import numpy as np
import pytest
import torch
from PIL import Image

from brain_tumor import segment as S


def _seg_root(tmp_path, n_per_fold=3, folds=(1, 2, 3)):
    """Synthetic figshare_seg layout: a bright disc = tumor, one patient per fold."""
    root = tmp_path / "seg"
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    rng = np.random.default_rng(0)
    rows, sid = [], 0
    for fold in folds:
        for _ in range(n_per_fold):
            sid += 1
            img = rng.integers(20, 60, (64, 64)).astype(np.uint8)
            yy, xx = np.mgrid[:64, :64]
            cy, cx = rng.integers(16, 48, 2)
            m = (yy - cy) ** 2 + (xx - cx) ** 2 < 64
            img[m] = 220
            Image.fromarray(img, "L").save(root / "images" / f"{sid}.png")
            Image.fromarray((m * 255).astype(np.uint8), "L").save(root / "masks" / f"{sid}.png")
            rows.append({"id": sid, "pid": f"p{fold}", "label": "glioma", "fold": fold})
    with open(root / "meta.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "pid", "label", "fold"])
        w.writeheader()
        w.writerows(rows)
    return str(root)


def test_unet_output_shape():
    net = S.build_unet(pretrained=False).eval()
    with torch.no_grad():
        out = net(torch.zeros(2, 3, 128, 128))
    assert out.shape == (2, 1, 128, 128)


def test_dice_scores():
    a = np.zeros((10, 10), bool)
    a[2:5, 2:5] = True
    b = np.zeros((10, 10), bool)
    b[6:9, 6:9] = True
    assert S.dice(a, a) == pytest.approx(1.0)
    assert S.dice(a, b) == pytest.approx(0.0)
    assert S.dice(np.zeros_like(a), np.zeros_like(a)) == 1.0
    assert S.iou(a, a) == pytest.approx(1.0)


def test_split_is_patient_disjoint(tmp_path):
    rows = S.read_meta(_seg_root(tmp_path))
    sp = S.split_by_fold(rows, test_fold=1, val_fold=2)
    pids = {k: {r["pid"] for r in v} for k, v in sp.items()}
    assert pids["test"] == {"p1"} and pids["val"] == {"p2"} and pids["train"] == {"p3"}


def test_dataset_pairs_image_and_mask(tmp_path):
    root = _seg_root(tmp_path)
    ds = S.SegDataset(root, S.read_meta(root), size=64, train=False)
    x, y = ds[0]
    assert x.shape == (3, 64, 64) and y.shape == (1, 64, 64)
    assert set(torch.unique(y).tolist()) <= {0.0, 1.0} and y.sum() > 0


def test_train_writes_checkpoint_and_refuses_overwrite(tmp_path):
    root = _seg_root(tmp_path)
    out = str(tmp_path / "seg.pt")
    rep = S.train_segmenter(root, out, epochs=1, batch_size=2, size=64,
                            pretrained=False, device="cpu", log=lambda *_: None)
    assert {"test_dice_mean", "n_test", "by_type"} <= set(rep)
    sm = S.load_segmenter(out, "cpu")
    assert sm.size == 64
    with pytest.raises(FileExistsError):
        S.train_segmenter(root, out, epochs=1, size=64, pretrained=False, device="cpu")


def test_predict_mask_returns_original_size(tmp_path):
    net = S.build_unet(pretrained=False).eval()
    sm = S.Segmenter(net, torch.device("cpu"), size=64, threshold=0.5)
    m = S.predict_mask(sm, Image.new("L", (90, 70), 50))
    assert m.shape == (70, 90) and m.dtype == bool
