import numpy as np
import pytest
from PIL import Image


def structured_array(seed, size=(96, 96)):
    """Random blobs + noise so different seeds give different average hashes."""
    rng = np.random.default_rng(seed)
    h, w = size
    arr = rng.normal(80, 20, (h, w))
    for _ in range(6):
        cy, cx = rng.integers(0, h), rng.integers(0, w)
        r = int(rng.integers(8, 30))
        yy, xx = np.ogrid[:h, :w]
        arr[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] += rng.uniform(60, 150)
    return np.clip(arr, 0, 255).astype(np.uint8)


def make_image(seed, size=(96, 96)):
    return Image.fromarray(structured_array(seed, size), "L")


@pytest.fixture
def dataset_root(tmp_path):
    """tmp_path/tumor and tmp_path/no_tumor, 6 distinct images each."""
    for cls, base in (("tumor", 0), ("no_tumor", 100)):
        d = tmp_path / cls
        d.mkdir()
        for i in range(6):
            make_image(base + i).save(d / f"img{i}.png")
    return tmp_path
