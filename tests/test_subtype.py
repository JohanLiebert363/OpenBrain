import json
import os

import pytest
import torch

from brain_tumor import subtype
from tests.conftest import make_image


def test_subtype_label_from_path():
    assert subtype.subtype_label("tumor\\figshare_sartaj_glioma\\a.jpg.png") == 0
    assert subtype.subtype_label("tumor/figshare_sartaj_meningioma/a.png") == 1
    assert subtype.subtype_label("tumor/figshare_sartaj_pituitary/a.png") == 2
    assert subtype.subtype_label("tumor/glioma/a.png") == 0  # data_big layout
    assert subtype.subtype_label("tumor/br35h/a.png") is None  # no subtype known
    assert subtype.subtype_label("no_tumor/br35h/a.png") is None


def test_subtype_items_filters_and_relabels():
    items = [["no_tumor\\br35h\\x.png", 0], ["tumor\\br35h\\y.png", 1],
             ["tumor\\figshare_sartaj_pituitary\\z.png", 1]]
    out = subtype.subtype_items(items, "root")
    assert out == [(os.path.join("root", "tumor", "figshare_sartaj_pituitary", "z.png"), 2)]


def test_build_subtype_model_has_three_outputs():
    m = subtype.build_subtype_model(pretrained=False)
    assert m(torch.zeros(2, 3, 224, 224)).shape == (2, 3)


@pytest.fixture
def subtype_data(tmp_path):
    root = tmp_path / "clean"
    split = {"train": [], "val": [], "test": []}
    seed = 0
    for cls in subtype.SUBTYPES:
        d = root / "tumor" / f"figshare_sartaj_{cls}"
        d.mkdir(parents=True)
        for i, part in enumerate(["train"] * 4 + ["val"] * 2 + ["test"] * 2):
            name = f"{cls}{i}.png"
            make_image(seed).save(d / name)
            seed += 1
            split[part].append([f"tumor\\figshare_sartaj_{cls}\\{name}", 1])
    nt = root / "no_tumor" / "br35h"
    nt.mkdir(parents=True)
    make_image(999).save(nt / "n.png")
    split["train"].append(["no_tumor\\br35h\\n.png", 0])
    sp = tmp_path / "split.json"
    sp.write_text(json.dumps({"clean": split, "clean_dir": str(root)}))
    return root, sp


def test_train_subtype_writes_checkpoint_and_report(subtype_data, tmp_path):
    root, sp = subtype_data
    out = tmp_path / "sub.pt"
    report = subtype.train_subtype(str(root), str(sp), str(out), epochs=1, batch_size=4,
                                   pretrained=False, device="cpu")
    ck = torch.load(out, weights_only=False)
    assert ck["class_names"] == subtype.SUBTYPES
    assert ck["config"]["task"] == "subtype"
    assert ck["config"]["standardized"] is True
    assert len(ck["train_items"]) == 12 and len(ck["test_items"]) == 6
    assert report["n_test"] == 6
    assert len(report["confusion"]) == 3 and all(len(r) == 3 for r in report["confusion"])
    assert sum(map(sum, report["confusion"])) == 6
    assert set(report["recall"]) == set(subtype.SUBTYPES)
    assert os.path.exists(str(out)[:-3] + "_report.json")


def test_train_subtype_refuses_overwrite(subtype_data, tmp_path):
    root, sp = subtype_data
    out = tmp_path / "sub.pt"
    out.write_bytes(b"x")
    with pytest.raises(FileExistsError):
        subtype.train_subtype(str(root), str(sp), str(out), epochs=1, pretrained=False,
                              device="cpu")


def test_load_and_predict_subtype(subtype_data, tmp_path):
    root, sp = subtype_data
    out = tmp_path / "sub.pt"
    subtype.train_subtype(str(root), str(sp), str(out), epochs=1, batch_size=4,
                          pretrained=False, device="cpu")
    sm = subtype.load_subtype(str(out), "cpu")
    x = torch.zeros(1, 3, 224, 224)
    probs = subtype.subtype_probs(sm, x)
    assert len(probs) == 3 and abs(sum(probs) - 1) < 1e-5
