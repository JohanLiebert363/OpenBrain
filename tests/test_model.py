import torch

from brain_tumor.model import build_model


def test_output_shape_is_batch_by_2():
    model = build_model(pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(4, 3, 224, 224))
    assert out.shape == (4, 2)


def test_head_has_two_outputs():
    model = build_model(pretrained=False)
    assert model.fc.out_features == 2
    assert hasattr(model, "layer4")


def test_load_checkpoint_garbage_file_raises_value_error(tmp_path):
    import pytest
    from brain_tumor.model import load_checkpoint
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a torch file at all")
    with pytest.raises(ValueError, match="not a valid checkpoint"):
        load_checkpoint(str(bad))
