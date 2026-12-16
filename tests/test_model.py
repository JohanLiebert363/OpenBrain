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
