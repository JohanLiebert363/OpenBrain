"""Resize modes (stretch vs aspect-preserving pad) and augmentation presets."""
import pickle

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms as T

from brain_tumor.data import MRIDataset, ResizePad, build_transforms, resize_for_display
from tests.conftest import make_image


def test_resize_pad_keeps_aspect_ratio_and_pads_with_black():
    img = Image.new("L", (200, 100), 255)  # wide, all white
    out = np.asarray(ResizePad(224)(img))
    assert out.shape == (224, 224)
    rows_with_content = np.where(out.max(axis=1) > 0)[0]
    # 200x100 -> 224x112, centred vertically: rows 56..167 are image, rest padding
    assert rows_with_content.min() == 56 and rows_with_content.max() == 167
    assert out[:56].max() == 0 and out[168:].max() == 0
    assert out[56:168].min() == 255


def test_resize_pad_tall_image_pads_left_and_right():
    out = np.asarray(ResizePad(224)(Image.new("L", (50, 100), 255)))
    cols = np.where(out.max(axis=0) > 0)[0]
    assert cols.min() == 56 and cols.max() == 167


def test_resize_pad_square_image_has_no_padding():
    out = np.asarray(ResizePad(224)(Image.new("L", (90, 90), 255)))
    assert out.min() == 255


def test_resize_pad_works_on_rgb():
    out = ResizePad(224)(Image.new("RGB", (300, 120), (200, 200, 200)))
    assert out.size == (224, 224) and out.mode == "RGB"
    assert out.getpixel((0, 0)) == (0, 0, 0)


@pytest.mark.parametrize("resize", ["stretch", "pad"])
@pytest.mark.parametrize("size", [(96, 96), (160, 90), (70, 150)])
@pytest.mark.parametrize("train", [True, False])
def test_both_resize_modes_give_3x224x224(tmp_path, resize, size, train):
    p = tmp_path / "x.png"
    make_image(1, size=size[::-1]).save(p)
    x, _ = MRIDataset([(str(p), 1)], build_transforms(train, resize=resize))[0]
    assert x.shape == (3, 224, 224)


def test_stretch_and_pad_differ_only_for_non_square(tmp_path):
    wide = tmp_path / "wide.png"
    make_image(2, size=(90, 160)).save(wide)
    a, _ = MRIDataset([(str(wide), 0)], build_transforms(False, resize="stretch"))[0]
    b, _ = MRIDataset([(str(wide), 0)], build_transforms(False, resize="pad"))[0]
    assert not torch.allclose(a, b)


def test_default_transforms_unchanged_for_old_checkpoints():
    default = build_transforms(False)
    explicit = build_transforms(False, resize="stretch")
    assert [type(s) for s in default.transforms] == [type(s) for s in explicit.transforms]
    assert any(isinstance(s, T.Resize) for s in default.transforms)


def test_resize_for_display_matches_model_geometry():
    img = Image.new("L", (200, 100), 255)
    assert resize_for_display(img, "stretch").size == (224, 224)
    padded = np.asarray(resize_for_display(img, "pad"))
    assert padded[:56].max() == 0 and padded[56:168].min() == 255


def test_invalid_modes_raise():
    with pytest.raises(ValueError, match="resize"):
        build_transforms(False, resize="crop")
    with pytest.raises(ValueError, match="augment"):
        build_transforms(True, augment="heavy")


def _random_steps(augment):
    return [s for s in build_transforms(True, augment=augment).transforms
            if isinstance(s, (T.RandomAffine, T.RandomRotation, T.RandomHorizontalFlip,
                              T.ColorJitter))]


def test_conservative_augmentation_is_milder_than_current():
    cons = _random_steps("conservative")
    kinds = {type(s) for s in cons}
    assert kinds == {T.RandomRotation, T.RandomHorizontalFlip}
    rot = next(s for s in cons if isinstance(s, T.RandomRotation))
    assert max(abs(d) for d in rot.degrees) <= 5
    cur = {type(s) for s in _random_steps("current")}
    assert {T.RandomAffine, T.ColorJitter} <= cur


def test_no_augmentation_preset_and_eval_have_no_random_steps():
    assert _random_steps("none") == []
    for aug in ("none", "conservative", "current"):
        eval_steps = build_transforms(False, augment=aug).transforms
        assert not any(isinstance(s, (T.RandomAffine, T.RandomRotation,
                                      T.RandomHorizontalFlip, T.ColorJitter))
                       for s in eval_steps)


def test_all_presets_are_picklable():
    for resize in ("stretch", "pad"):
        for aug in ("none", "conservative", "current"):
            pickle.dumps(build_transforms(True, resize=resize, augment=aug))


def test_signed_integer_image_keeps_contrast(tmp_path):
    from brain_tumor.data import load_grayscale
    arr = np.full((20, 20), -500, dtype=np.int32)
    arr[5:10, 5:10] = -100
    p = tmp_path / "signed.tif"
    Image.fromarray(arr, "I").save(p)
    out = np.asarray(load_grayscale(str(p)))
    assert out[0, 0] == 0 and out[7, 7] == 255


def test_float_image_with_negatives_is_min_max_scaled(tmp_path):
    from brain_tumor.data import load_grayscale
    arr = np.full((10, 10), -1.0, dtype=np.float32)
    arr[0, 1], arr[0, 2] = 0.0, 1.0
    p = tmp_path / "f.tif"
    Image.fromarray(arr, "F").save(p)
    out = np.asarray(load_grayscale(str(p)))
    assert (out[0, 0], out[0, 2]) == (0, 255)
    assert 126 <= out[0, 1] <= 128  # 0.0 is the midpoint of [-1, 1]


@pytest.mark.parametrize("mode", ["RGBA", "LA"])
def test_transparent_pixels_become_black(tmp_path, mode):
    from brain_tumor.data import load_grayscale
    im = Image.new("RGBA", (10, 10), (255, 255, 255, 0))  # transparent white
    im.paste((200, 200, 200, 255), (2, 2, 6, 6))           # opaque grey square
    p = tmp_path / "a.png"
    im.convert(mode).save(p)
    out = np.asarray(load_grayscale(str(p)))
    assert out[0, 0] == 0
    assert out[3, 3] == 200


def test_constant_negative_image_does_not_crash(tmp_path):
    from brain_tumor.data import load_grayscale
    p = tmp_path / "c.tif"
    Image.fromarray(np.full((8, 8), -7, dtype=np.int32), "I").save(p)
    assert np.asarray(load_grayscale(str(p))).max() == 0
