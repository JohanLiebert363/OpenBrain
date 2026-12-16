from brain_tumor.evaluate import evaluate
from brain_tumor.gradcam import save_overlay
from brain_tumor.train import train
from tests.conftest import make_image


def test_pipeline_end_to_end_on_synthetic_data(tmp_path):
    root = tmp_path / "data"
    for cls, base in (("tumor", 0), ("no_tumor", 1000)):
        d = root / cls
        d.mkdir(parents=True)
        for i in range(12):
            make_image(base + i).save(d / f"img{i}.png")

    ckpt = tmp_path / "ckpt" / "best.pt"
    train(str(root), str(ckpt), epochs=1, batch_size=4,
          pretrained=False, device="cpu")
    assert ckpt.exists() and ckpt.stat().st_size > 0

    metrics = evaluate(str(ckpt), str(root), device="cpu")
    assert metrics["n_test"] > 0
    cm_png = tmp_path / "ckpt" / "best_confusion_matrix.png"
    assert metrics["confusion_matrix_path"] == str(cm_png)
    assert cm_png.exists() and cm_png.stat().st_size > 0

    overlay = tmp_path / "out" / "overlay.png"
    save_overlay(str(root / "tumor" / "img0.png"), str(ckpt), str(overlay))
    assert overlay.exists() and overlay.stat().st_size > 0
