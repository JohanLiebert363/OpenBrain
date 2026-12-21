"""Brain cropping / image standardisation (brain_tumor.standardize)."""
import csv
import hashlib
import os

import numpy as np
import pytest
from PIL import Image

from brain_tumor import standardize as S
from brain_tumor.data import scan_dataset


def brain_like(h=200, w=300, cx=None, cy=None, ry=70, rx=90, bg=0, lesion=True,
               text=False, seed=0):
    """Synthetic axial slice: textured ellipse 'brain' with a bright 'skull'
    ring, optional lesion near the brain's edge, optional corner text block."""
    rng = np.random.default_rng(seed)
    cx = w // 2 if cx is None else cx
    cy = h // 2 if cy is None else cy
    yy, xx = np.ogrid[:h, :w]
    r = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
    a = np.full((h, w), float(bg))
    a[r <= 1.0] = 200.0                                    # skull
    a[r <= 0.85] = 110 + rng.normal(0, 12, (h, w))[r <= 0.85]   # tissue
    if lesion:
        ly, lx = cy, cx + int(rx * 0.7)
        a[(yy - ly) ** 2 + (xx - lx) ** 2 <= 8 ** 2] = 250.0
    if text:
        a[3:12, 3:30] = 255.0 if bg < 128 else 0.0
    return np.clip(a, 0, 255).astype(np.uint8)


def save(arr, path, mode="L"):
    Image.fromarray(arr, "L").convert(mode).save(path)
    return path


# ---------------------------------------------------------------- pad / mask

def test_pad_to_square_keeps_aspect_and_centres_content():
    img = Image.fromarray(np.full((20, 40), 255, np.uint8), "L")
    out = S.pad_to_square(img)
    a = np.asarray(out)
    assert out.size == (40, 40)
    assert a[10:30].min() == 255          # content rows 10..29, centred
    assert a[:10].max() == 0 and a[30:].max() == 0


def test_pad_to_square_leaves_square_unchanged():
    img = Image.fromarray(np.full((30, 30), 7, np.uint8), "L")
    assert np.array_equal(np.asarray(S.pad_to_square(img)), np.asarray(img))


def test_brain_mask_covers_brain_and_excludes_corner_text():
    a = brain_like(text=True)
    mask, info = S.brain_mask(a)
    assert mask is not None
    yy, xx = np.ogrid[:a.shape[0], :a.shape[1]]
    inside = ((yy - 100) / 70) ** 2 + ((xx - 150) / 90) ** 2 <= 1.0
    assert mask[inside].mean() > 0.99      # whole head kept, lesion included
    assert not mask[3:12, 3:30].any()      # annotation text dropped


def test_brain_mask_keeps_thin_scalp_ring_next_to_the_head():
    # 2-px bright scalp line just outside the skull, separated by a dark gap:
    # the opening removes it, but it is anatomy attached to the head
    a = brain_like(h=400, w=500, ry=140, rx=180, lesion=False)
    yy, xx = np.ogrid[:400, :500]
    r = np.sqrt(((yy - 200) / 140.0) ** 2 + ((xx - 250) / 180.0) ** 2)
    ring = (r > 1.05) & (r < 1.065)
    a[ring] = 220
    mask, _ = S.brain_mask(a)
    assert mask[ring].mean() > 0.95


def test_brain_mask_ignores_thin_frame_far_from_the_head():
    a = brain_like(h=400, w=500, ry=100, rx=120, lesion=False)
    a[5:8, 5:495] = 255
    a[392:395, 5:495] = 255
    a[5:395, 5:8] = 255
    a[5:395, 492:495] = 255
    mask, _ = S.brain_mask(a)
    x0, y0, x1, y1 = S.mask_bbox(mask)
    assert x0 > 60 and y0 > 60 and x1 < 440 and y1 < 340


def test_brain_mask_handles_white_background():
    a = brain_like(bg=255)
    mask, info = S.brain_mask(a)
    assert mask is not None
    assert info["background_level"] > 200
    assert mask[100, 150] and not mask[2, 2]


@pytest.mark.parametrize("value", [0, 255, 90])
def test_brain_mask_on_constant_image_returns_none(value):
    mask, info = S.brain_mask(np.full((64, 64), value, np.uint8))
    assert mask is None
    assert info["reason"]


def test_mask_bbox_adds_margin_and_clips_to_image():
    m = np.zeros((100, 100), bool)
    m[40:60, 0:30] = True
    x0, y0, x1, y1 = S.mask_bbox(m, margin=5)
    assert (x0, y0, x1, y1) == (0, 35, 35, 65)


# -------------------------------------------------------------- standardise

def test_standardize_gives_224_rgb_with_equal_channels(tmp_path):
    p = save(brain_like(), tmp_path / "a.png")
    out, info = S.standardize_image(p)
    a = np.asarray(out)
    assert out.mode == "RGB" and out.size == (224, 224)
    assert np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2])
    assert info["status"] == "ok"


def test_standardize_crops_off_centre_brain_to_fill_the_frame(tmp_path):
    # small brain in the corner of a large canvas
    a = brain_like(h=400, w=600, cx=120, cy=110, ry=60, rx=80, lesion=False)
    out, info = S.standardize_image(save(a, tmp_path / "a.png"))
    g = np.asarray(out)[..., 0]
    cols = np.nonzero(g.max(axis=0) > 0)[0]
    # the head spanned 160/600 = 27% of the input width; after cropping it
    # spans most of the output (less the deliberate dilation + crop margin)
    assert cols.max() - cols.min() > 0.75 * 224
    assert info["bbox"][0] > 0 and info["bbox"][1] > 0


def test_standardize_keeps_lesion_near_brain_edge(tmp_path):
    a = brain_like()
    out, _ = S.standardize_image(save(a, tmp_path / "a.png"))
    g = np.asarray(out)[..., 0]
    assert (g >= 240).sum() > 50   # the 8-px lesion survives cropping and masking


def test_standardize_zeroes_background_and_text(tmp_path):
    a = brain_like(text=True, bg=40)
    out, _ = S.standardize_image(save(a, tmp_path / "a.png"))
    g = np.asarray(out)[..., 0]
    assert g[0, 0] == 0 and g[-1, -1] == 0
    assert (g == 255).sum() == 0 or (g >= 250).sum() < 400   # no text block left


def test_white_and_black_background_versions_standardise_alike(tmp_path):
    black = S.standardize_image(save(brain_like(bg=0), tmp_path / "b.png"))[0]
    white = S.standardize_image(save(brain_like(bg=255), tmp_path / "w.png"))[0]
    from scipy import ndimage as ndi
    gb = np.asarray(black, float)[..., 0]
    gw = np.asarray(white, float)[..., 0]
    assert gb[0, 0] == gw[0, 0] == 0
    # compare structure, not per-pixel tissue noise (a 1-2 px bbox difference
    # resamples random texture differently)
    assert np.abs(ndi.gaussian_filter(gb, 3) - ndi.gaussian_filter(gw, 3)).mean() < 8
    assert abs(gb.mean() - gw.mean()) < 5


def test_dilation_band_does_not_keep_a_background_halo(tmp_path):
    out, info = S.standardize_image(save(brain_like(bg=255), tmp_path / "w.png"))
    g = np.asarray(out)[..., 0]
    assert (g >= 250).sum() < 400      # only the lesion is that bright, no white ring


def test_standardize_falls_back_to_whole_image_when_segmentation_fails(tmp_path):
    p = save(np.full((50, 80), 128, np.uint8), tmp_path / "flat.png")
    out, info = S.standardize_image(p)
    assert out.size == (224, 224) and out.mode == "RGB"
    assert info["status"] == "fallback"
    assert info["reason"]


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "I;16", "P"])
def test_standardize_accepts_common_modes(tmp_path, mode):
    a = brain_like()
    if mode == "I;16":
        img = Image.fromarray(a.astype(np.uint16) * 200)
    else:
        img = Image.fromarray(a, "L").convert(mode)
    p = tmp_path / "m.png"
    img.save(p)
    out, info = S.standardize_image(p)
    assert out.size == (224, 224) and info["status"] == "ok"


# ----------------------------------------------------------- whole dataset

@pytest.fixture
def source_tree(tmp_path):
    """root/{tumor,no_tumor}/<source>/ with JPEG and PNG files."""
    root = tmp_path / "src"
    for cls, srcs in (("tumor", ("br35h", "figshare")), ("no_tumor", ("br35h",))):
        for s in srcs:
            d = root / cls / s
            d.mkdir(parents=True)
            for i in range(3):
                arr = brain_like(seed=i, lesion=(cls == "tumor"), ry=60 + 5 * i)
                img = Image.fromarray(arr, "L").convert("RGB")
                img.save(d / f"img{i}.jpg", quality=80)
            Image.fromarray(brain_like(seed=9)).save(d / "x.png")
    return root


def _digest(root):
    out = {}
    for dp, _, files in os.walk(root):
        for f in files:
            p = os.path.join(dp, f)
            with open(p, "rb") as fh:
                out[p] = (hashlib.sha256(fh.read()).hexdigest(), os.path.getmtime(p))
    return out


def test_process_dataset_mirrors_tree_and_keeps_labels(source_tree, tmp_path):
    dst = tmp_path / "clean"
    rows = S.process_dataset(source_tree, dst)
    src_items = {os.path.relpath(p, source_tree): l for p, l in scan_dataset(str(source_tree))}
    dst_items = {os.path.relpath(p, dst): l for p, l in scan_dataset(str(dst))}
    assert {S.clean_relpath(r): l for r, l in src_items.items()} == dst_items
    assert len(rows) == len(src_items)


def test_process_dataset_writes_manifest_with_source_and_label(source_tree, tmp_path):
    dst = tmp_path / "clean"
    S.process_dataset(source_tree, dst)
    with open(dst / S.MANIFEST_NAME, newline="") as f:
        rows = list(csv.DictReader(f))
    r = next(r for r in rows if r["src_rel"].replace("\\", "/") == "tumor/figshare/img0.jpg")
    assert r["label"] == "1" and r["class_name"] == "tumor"
    assert r["source"] == "figshare" and r["status"] == "ok"
    assert r["orig_format"] == "JPEG" and r["orig_width"] == "300"
    assert r["dst_rel"].replace("\\", "/") == "tumor/figshare/img0.jpg.png"
    assert "patient_id" in r


def test_process_dataset_does_not_modify_originals(source_tree, tmp_path):
    before = _digest(source_tree)
    S.process_dataset(source_tree, tmp_path / "clean")
    assert _digest(source_tree) == before


def test_process_dataset_outputs_share_one_encoding(source_tree, tmp_path):
    dst = tmp_path / "clean"
    S.process_dataset(source_tree, dst)
    seen = set()
    for p, _ in scan_dataset(str(dst)):
        with Image.open(p) as im:
            seen.add((im.format, im.mode, im.size, tuple(sorted(k for k in im.info
                                                                 if k != "dpi"))))
    assert seen == {("PNG", "RGB", (224, 224), ())}


def test_process_dataset_records_unreadable_file_as_failed(source_tree, tmp_path):
    (source_tree / "tumor" / "br35h" / "broken.jpg").write_bytes(b"not an image")
    dst = tmp_path / "clean"
    rows = S.process_dataset(source_tree, dst)
    bad = [r for r in rows if r["src_rel"].endswith("broken.jpg")]
    assert len(bad) == 1 and bad[0]["status"] == "failed" and bad[0]["dst_rel"] == ""
    assert not (dst / "tumor" / "br35h" / "broken.jpg.png").exists()


def test_process_dataset_refuses_non_empty_destination(source_tree, tmp_path):
    dst = tmp_path / "clean"
    dst.mkdir()
    (dst / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        S.process_dataset(source_tree, dst)


def test_process_dataset_rejects_destination_inside_source(source_tree):
    with pytest.raises(ValueError):
        S.process_dataset(source_tree, source_tree / "tumor" / "clean")


# ---------------------------------------------------------- split mapping

def test_map_splits_rewrites_paths_keeps_labels_and_drops_failed():
    manifest = [
        {"src_rel": "tumor/a/x.jpg", "dst_rel": "tumor/a/x.jpg.png", "status": "ok", "label": "1"},
        {"src_rel": "no_tumor/a/y.jpg", "dst_rel": "no_tumor/a/y.jpg.png", "status": "fallback", "label": "0"},
        {"src_rel": "tumor/a/z.jpg", "dst_rel": "", "status": "failed", "label": "1"},
    ]
    splits = {"train": [("tumor\\a\\x.jpg", 1)], "val": [("no_tumor/a/y.jpg", 0)],
              "test": [("tumor/a/z.jpg", 1)]}
    mapped, dropped = S.map_splits(splits, manifest, "C:/clean")
    assert mapped["train"] == [(os.path.join("C:/clean", "tumor/a/x.jpg.png"), 1)]
    assert mapped["val"][0][1] == 0
    assert mapped["test"] == [] and dropped == {"test": ["tumor/a/z.jpg"]}


def test_map_splits_raises_on_label_mismatch():
    manifest = [{"src_rel": "tumor/a/x.jpg", "dst_rel": "tumor/a/x.jpg.png",
                 "status": "ok", "label": "0"}]
    with pytest.raises(ValueError):
        S.map_splits({"train": [("tumor/a/x.jpg", 1)]}, manifest, "C:/clean")


def test_standardize_gray_matches_file_version(tmp_path):
    from brain_tumor.data import load_grayscale
    p = tmp_path / "x.png"
    a = np.zeros((90, 120), np.uint8)
    a[20:70, 30:100] = 150
    Image.fromarray(a, "L").save(p)
    img1, info1 = S.standardize_image(str(p))
    img2, info2 = S.standardize_gray(load_grayscale(str(p)))
    assert np.array_equal(np.asarray(img1), np.asarray(img2))
    assert info1["status"] == info2["status"] == "ok"


@pytest.mark.parametrize("seed", range(6))
def test_fast_square_opening_equals_scipy(seed):
    from scipy import ndimage as ndi
    rng = np.random.default_rng(seed)
    m = ndi.gaussian_filter(rng.random((97, 131)), 3) > 0.5
    m[0, :] = True  # touch the border
    for r in (1, 3, 7):
        ref = ndi.binary_opening(m, structure=np.ones((2 * r + 1, 2 * r + 1)))
        assert np.array_equal(S._square_opening(m, r), ref)


@pytest.mark.parametrize("seed", range(6))
def test_fast_disk_dilation_equals_scipy(seed):
    from scipy import ndimage as ndi
    rng = np.random.default_rng(seed)
    m = ndi.gaussian_filter(rng.random((90, 120)), 4) > 0.55
    for d in (1, 4, 11):
        yy, xx = np.ogrid[-d:d + 1, -d:d + 1]
        ref = ndi.binary_dilation(m, structure=(yy ** 2 + xx ** 2) <= d * d)
        assert np.array_equal(S._disk_dilation(m, d), ref)
