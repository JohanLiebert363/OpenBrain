"""Near-duplicate grouping: exact and near copies never straddle splits."""
import io

from PIL import Image, ImageEnhance

from brain_tumor.data import (
    find_cross_split_duplicates,
    near_duplicate_groups,
    split_dataset,
)
from tests.conftest import make_image


def _distinct(tmp_path, n, label_of=lambda i: i % 2, prefix="a"):
    items = []
    for i in range(n):
        p = tmp_path / f"{prefix}{i}.png"
        make_image(i).save(p)
        items.append((str(p), label_of(i)))
    return items


def _near_copies(tmp_path, seed=5000):
    img = make_image(seed, size=(128, 128))
    paths = {"orig": tmp_path / "n_orig.png", "bright": tmp_path / "n_bright.png",
             "contrast": tmp_path / "n_contrast.png", "small": tmp_path / "n_small.png",
             "jpeg": tmp_path / "n_jpeg.jpg"}
    img.save(paths["orig"])
    ImageEnhance.Brightness(img).enhance(1.1).save(paths["bright"])
    ImageEnhance.Contrast(img).enhance(1.1).save(paths["contrast"])
    img.resize((64, 64)).save(paths["small"])
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=60)
    paths["jpeg"].write_bytes(buf.getvalue())
    return [(str(p), 1) for p in paths.values()]


def test_near_copies_form_one_group_and_distinct_images_stay_separate(tmp_path):
    distinct = _distinct(tmp_path, 20)
    copies = _near_copies(tmp_path)
    groups = near_duplicate_groups(distinct + copies)
    copy_paths = {p for p, _ in copies}
    homes = [g for g in groups if copy_paths & {p for p, _ in g}]
    assert len(homes) == 1 and {p for p, _ in homes[0]} == copy_paths
    assert len(groups) == 21


def test_near_copies_always_land_in_one_split(tmp_path):
    items = _distinct(tmp_path, 40) + _near_copies(tmp_path)
    copy_paths = {p for p, _ in items[-5:]}
    for seed in range(6):
        splits = split_dataset(items, 0.2, 0.2, seed)
        homes = {i for i, s in enumerate(splits) for p, _ in s if p in copy_paths}
        assert len(homes) == 1


def test_split_has_no_cross_split_duplicates(tmp_path):
    items = _distinct(tmp_path, 40) + _near_copies(tmp_path) + _near_copies(tmp_path, 6000)
    for seed in range(4):
        train, val, test = split_dataset(items, 0.2, 0.2, seed)
        assert find_cross_split_duplicates({"train": train, "val": val, "test": test}) == []


def test_audit_reports_a_planted_leak(tmp_path):
    distinct = _distinct(tmp_path, 6)
    copies = _near_copies(tmp_path)
    leaks = find_cross_split_duplicates({"train": distinct + copies[:1],
                                         "test": copies[1:2]})
    assert len(leaks) == 1
    (pa, sa, pb, sb) = leaks[0]
    assert {sa, sb} == {"train", "test"}
    assert {pa, pb} == {copies[0][0], copies[1][0]}


def test_flat_images_are_never_near_duplicates(tmp_path):
    items = []
    for i in range(6):
        p = tmp_path / f"flat{i}.png"
        Image.new("L", (32, 32), 20 * i).save(p)
        items.append((str(p), 0))
    assert len(near_duplicate_groups(items)) == 6


def _block_image(direction, seed=0):
    """Same coarse 8x8 block layout, different structure inside each block."""
    import numpy as np
    rng = np.random.default_rng(seed)
    blocks = np.where(rng.random((8, 8)) < 0.5, 60.0, 190.0)
    img = np.kron(blocks, np.ones((16, 16)))
    ramp = np.linspace(-40, 40, 16)
    tile = np.tile(ramp, (16, 1)) if direction == "h" else np.tile(ramp[:, None], (1, 16))
    img = img + np.tile(tile, (8, 8))
    return Image.fromarray(np.clip(img, 0, 255).astype("uint8"), "L")


def test_images_sharing_only_a_coarse_average_hash_are_not_grouped(tmp_path):
    from brain_tumor.data import average_hash
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    _block_image("h").save(a)
    _block_image("v").save(b)
    assert average_hash(str(a)) == average_hash(str(b))  # precondition
    groups = near_duplicate_groups([(str(a), 0), (str(b), 1)])
    assert len(groups) == 2


def test_split_keeps_given_groups_together_even_when_images_differ(tmp_path):
    # groups found elsewhere (e.g. on brain-cropped copies) must be honoured
    # although these images are not near-duplicates of each other
    from brain_tumor.data import split_dataset
    items = _distinct(tmp_path, 40)
    groups = [items[i:i + 4] for i in range(0, 40, 4)]
    for seed in range(5):
        train, val, test = split_dataset(items, 0.2, 0.2, seed, groups=groups)
        where = {p: n for n, part in (("train", train), ("val", val), ("test", test))
                 for p, _ in part}
        for g in groups:
            assert len({where[p] for p, _ in g}) == 1
        assert sorted(train + val + test) == sorted(items)


def test_split_rejects_groups_that_do_not_cover_the_items(tmp_path):
    import pytest
    from brain_tumor.data import split_dataset
    items = _distinct(tmp_path, 10)
    with pytest.raises(ValueError):
        split_dataset(items, 0.2, 0.2, 0, groups=[items[:5]])
