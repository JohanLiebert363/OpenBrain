import numpy as np
import pytest
import torch
from PIL import Image

from brain_tumor.data import (
    MRIDataset,
    build_transforms,
    class_weights,
    scan_dataset,
    split_dataset,
)
from conftest import make_image, structured_array


def test_scan_labels(dataset_root):
    items = scan_dataset(str(dataset_root))
    assert len(items) == 12
    assert {l for _, l in items} == {0, 1}
    assert all(("no_tumor" in p) == (l == 0) for p, l in items)


def test_scan_skips_corrupt_file(dataset_root):
    bad = dataset_root / "tumor" / "broken.png"
    bad.write_bytes(b"this is not an image")
    (dataset_root / "no_tumor" / "notes.txt").write_text("hello")
    with pytest.warns(UserWarning) as rec:
        items = scan_dataset(str(dataset_root))
    msgs = " ".join(str(w.message) for w in rec)
    assert "broken.png" in msgs and "notes.txt" in msgs
    assert len(items) == 12
    assert not any(p.endswith("broken.png") for p, _ in items)


def test_scan_missing_root_raises_valueerror(tmp_path):
    missing = tmp_path / "nope"
    with pytest.raises(ValueError, match="nope"):
        scan_dataset(str(missing))


def test_scan_empty_class_folder_raises_valueerror(dataset_root):
    for f in (dataset_root / "tumor").iterdir():
        f.unlink()
    with pytest.raises(ValueError, match="tumor"):
        scan_dataset(str(dataset_root))


def test_scan_missing_class_folder_raises_valueerror(dataset_root):
    import shutil

    shutil.rmtree(dataset_root / "no_tumor")
    with pytest.raises(ValueError, match="no_tumor"):
        scan_dataset(str(dataset_root))


def test_split_keeps_duplicates_together(tmp_path):
    items = []
    for i in range(30):
        p = tmp_path / f"a{i}.png"
        make_image(i).save(p)
        items.append((str(p), i % 2))
    img = make_image(1000)
    orig, copy, small = tmp_path / "d_orig.png", tmp_path / "d_copy.png", tmp_path / "d_small.png"
    img.save(orig)
    img.save(copy)
    img.resize((48, 48)).save(small)
    dups = [(str(orig), 1), (str(copy), 1), (str(small), 1)]
    items += dups
    for seed in range(5):
        splits = split_dataset(items, 0.2, 0.2, seed)
        homes = [i for i, s in enumerate(splits) for d in dups if d in s]
        assert len(homes) == 3 and len(set(homes)) == 1
        assert sum(len(s) for s in splits) == len(items)


def test_split_deterministic_and_disjoint(tmp_path):
    items = []
    for i in range(20):
        p = tmp_path / f"a{i}.png"
        make_image(i).save(p)
        items.append((str(p), i % 2))
    a = split_dataset(items, 0.2, 0.2, 7)
    assert a == split_dataset(items, 0.2, 0.2, 7)
    paths = [p for s in a for p, _ in s]
    assert len(paths) == len(set(paths)) == 20


def test_split_sizes_roughly_match_fractions(tmp_path):
    items = []
    for i in range(50):
        p = tmp_path / f"a{i}.png"
        make_image(i).save(p)
        items.append((str(p), i % 2))
    train, val, test = split_dataset(items, 0.2, 0.2, 0)
    assert abs(len(val) - 10) <= 3
    assert abs(len(test) - 10) <= 3
    assert len(train) + len(val) + len(test) == 50


@pytest.mark.parametrize("kind", ["rgb", "rgba", "gray16", "int32", "nonsquare", "tiny"])
def test_dataset_returns_3x224x224(tmp_path, kind):
    arr = structured_array(5, (120, 80) if kind == "nonsquare" else (96, 96))
    if kind == "rgb":
        img = Image.fromarray(np.stack([arr] * 3, -1), "RGB")
    elif kind == "rgba":
        img = Image.fromarray(np.stack([arr] * 3 + [np.full_like(arr, 255)], -1), "RGBA")
    elif kind == "gray16":
        img = Image.fromarray(arr.astype(np.uint16) * 200)
    elif kind == "int32":
        img = Image.fromarray(arr.astype(np.int32) * 200).convert("I")
    elif kind == "tiny":
        img = Image.fromarray(arr[:10, :10], "L")
    else:
        img = Image.fromarray(arr, "L")
    p = tmp_path / ("x.tiff" if kind == "int32" else "x.png")
    img.save(p)
    for train in (False, True):
        ds = MRIDataset([(str(p), 1)], build_transforms(train))
        x, y = ds[0]
        assert x.shape == (3, 224, 224) and x.dtype == torch.float32
        assert y == 1
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        raw = x * std + mean  # undo normalization: channels must be replicas
        assert torch.allclose(raw[0], raw[1], atol=1e-5)
        assert torch.allclose(raw[1], raw[2], atol=1e-5)


def test_16bit_is_scaled_not_clipped(tmp_path):
    arr = (structured_array(3).astype(np.uint16) * 250)  # values up to ~63750
    p = tmp_path / "x.png"
    Image.fromarray(arr).save(p)
    x, _ = MRIDataset([(str(p), 0)], build_transforms(False))[0]
    # clipping would saturate almost everything at 255; scaling keeps variation
    assert x[0].std() > 0.3


def test_class_weights_use_only_given_items():
    items = [("a", 0)] * 90 + [("b", 1)] * 10
    w = class_weights(items)
    assert w.shape == (2,)
    assert torch.allclose(w, torch.tensor([100 / 180, 100 / 20]))
    w2 = class_weights([("a", 0)] * 5 + [("b", 1)] * 5)
    assert torch.allclose(w2, torch.tensor([1.0, 1.0]))


def test_class_weights_missing_class_is_finite():
    w = class_weights([("a", 0)] * 4)
    assert torch.isfinite(w).all()


def _write(tmp_path, n, label, base):
    items = []
    for i in range(n):
        p = tmp_path / f"l{label}_{i}.png"
        make_image(base + i).save(p)
        items.append((str(p), label))
    return items


def test_split_imbalanced_has_both_classes_in_val_and_test(tmp_path):
    items = _write(tmp_path, 20, 0, 0) + _write(tmp_path, 4, 1, 500)
    for seed in range(5):
        train, val, test = split_dataset(items, 0.2, 0.2, seed)
        for part in (train, val, test):
            assert {l for _, l in part} == {0, 1}
        assert len(train) + len(val) + len(test) == 24


@pytest.mark.parametrize("v,t", [(-0.1, 0.2), (0.2, -0.1), (0.5, 0.5), (0.7, 0.4)])
def test_split_invalid_fractions_raise(tmp_path, v, t):
    items = _write(tmp_path, 4, 0, 0) + _write(tmp_path, 4, 1, 50)
    with pytest.raises(ValueError, match="fractions"):
        split_dataset(items, v, t, 0)


def test_split_empty_split_raises(tmp_path):
    items = _write(tmp_path, 1, 0, 0)
    with pytest.raises(ValueError, match="empty"):
        split_dataset(items, 0.2, 0.2, 0)


def test_split_warns_when_class_missing_from_split(tmp_path):
    items = _write(tmp_path, 10, 0, 0) + _write(tmp_path, 1, 1, 500)
    with pytest.warns(UserWarning, match="lacks one of the two classes"):
        split_dataset(items, 0.2, 0.2, 0)


def test_flat_images_are_not_grouped_together(tmp_path):
    items = []
    for i in range(12):
        p = tmp_path / f"flat{i}.png"
        Image.new("L", (32, 32), 10 * i).save(p)
        items.append((str(p), i % 2))
    splits = [split_dataset(items, 0.25, 0.25, s) for s in range(4)]
    for train, val, test in splits:
        assert len(val) >= 2 and len(test) >= 2 and len(train) >= 2
        assert max(len(train), len(val), len(test)) < 12


def test_scan_dataset_finds_nested_images(tmp_path):
    from tests.conftest import make_image
    n = 0
    for cls, label in (("tumor", 1), ("no_tumor", 0)):
        d = tmp_path / cls
        (d / "patient01").mkdir(parents=True)
        (d / ".hidden").mkdir()
        make_image(n).save(d / "top.png")
        make_image(n + 1).save(d / "patient01" / "a.png")
        make_image(n + 2).save(d / ".hidden" / "skip.png")
        n += 10
    items = scan_dataset(str(tmp_path))
    assert len(items) == 4
    for path, label in items:
        assert ("tumor" in path.replace("no_tumor", "")) == (label == 1)
    assert sum(1 for p, _ in items if "patient01" in p) == 2


def test_transforms_are_picklable():
    import pickle
    pickle.dumps(build_transforms(train=True))


def _train_steps():
    return build_transforms(train=True).transforms


def test_train_augmentation_is_conservative():
    from torchvision import transforms as T
    steps = _train_steps()
    kinds = {type(s) for s in steps}
    # nothing that can crop away a lesion, flip vertically or distort anatomy
    for banned in (T.RandomResizedCrop, T.RandomCrop, T.RandomVerticalFlip,
                   T.ElasticTransform, T.RandomPerspective, T.RandomErasing):
        assert banned not in kinds
    affine = next(s for s in steps if isinstance(s, T.RandomAffine))
    assert max(abs(d) for d in affine.degrees) <= 10
    assert max(affine.translate) <= 0.05
    assert affine.scale[0] >= 0.9 and affine.scale[1] <= 1.1
    jitter = next(s for s in steps if isinstance(s, T.ColorJitter))
    assert jitter.brightness[1] <= 1.15 and jitter.contrast[1] <= 1.15
    assert jitter.saturation is None and jitter.hue is None


def test_train_augmentation_keeps_shape_and_grayscale_channels(tmp_path):
    import torch
    p = tmp_path / "x.png"
    make_image(3).save(p)
    ds = MRIDataset([(str(p), 1)], build_transforms(train=True))
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    for _ in range(5):
        x, _ = ds[0]
        assert x.shape == (3, 224, 224)
        raw = x * std + mean
        assert torch.allclose(raw[0], raw[1], atol=1e-5)
        assert torch.allclose(raw[1], raw[2], atol=1e-5)


def test_eval_transform_is_deterministic(tmp_path):
    import torch
    p = tmp_path / "x.png"
    make_image(4).save(p)
    ds = MRIDataset([(str(p), 0)], build_transforms(train=False))
    assert torch.equal(ds[0][0], ds[0][0])
