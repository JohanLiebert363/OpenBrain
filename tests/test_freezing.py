"""Staged transfer learning: which parameters train, and frozen BN stays frozen."""
import pytest
import torch
from torch import nn

from brain_tumor.model import build_model, set_trainable, set_train_mode


def _trainable_prefixes(model):
    return {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad}


def test_head_stage_trains_only_fc():
    model = build_model(pretrained=False)
    set_trainable(model, "head")
    assert _trainable_prefixes(model) == {"fc"}


def test_layer4_stage_trains_layer4_and_fc():
    model = build_model(pretrained=False)
    set_trainable(model, "layer4")
    assert _trainable_prefixes(model) == {"layer4", "fc"}


def test_full_stage_trains_everything():
    model = build_model(pretrained=False)
    set_trainable(model, "head")
    set_trainable(model, "full")
    assert all(p.requires_grad for p in model.parameters())


def test_unknown_stage_raises():
    with pytest.raises(ValueError, match="stage"):
        set_trainable(build_model(pretrained=False), "layer3")


def _one_step(model, lr=0.1):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr)
    set_train_mode(model)
    torch.manual_seed(0)
    x = torch.randn(4, 3, 224, 224) * 3 + 1
    loss = nn.functional.cross_entropy(model(x), torch.tensor([0, 1, 0, 1]))
    opt.zero_grad()
    loss.backward()
    opt.step()


def test_head_stage_step_leaves_backbone_weights_and_bn_stats_unchanged():
    model = build_model(pretrained=False)
    set_trainable(model, "head")
    conv = model.conv1.weight.clone()
    l4 = model.layer4[0].conv1.weight.clone()
    bn_mean = model.bn1.running_mean.clone()
    l4_bn_mean = model.layer4[1].bn2.running_mean.clone()
    fc = model.fc.weight.clone()
    _one_step(model)
    assert torch.equal(model.conv1.weight, conv)
    assert torch.equal(model.layer4[0].conv1.weight, l4)
    assert torch.equal(model.bn1.running_mean, bn_mean)
    assert torch.equal(model.layer4[1].bn2.running_mean, l4_bn_mean)
    assert not torch.equal(model.fc.weight, fc)


def test_layer4_stage_updates_layer4_but_not_layer3():
    model = build_model(pretrained=False)
    set_trainable(model, "layer4")
    l3 = model.layer3[0].conv1.weight.clone()
    l3_bn = model.layer3[1].bn2.running_mean.clone()
    l4 = model.layer4[0].conv1.weight.clone()
    l4_bn = model.layer4[1].bn2.running_mean.clone()
    _one_step(model)
    assert torch.equal(model.layer3[0].conv1.weight, l3)
    assert torch.equal(model.layer3[1].bn2.running_mean, l3_bn)
    assert not torch.equal(model.layer4[0].conv1.weight, l4)
    assert not torch.equal(model.layer4[1].bn2.running_mean, l4_bn)


def test_set_train_mode_puts_frozen_bn_in_eval_and_trainable_in_train():
    model = build_model(pretrained=False)
    set_trainable(model, "layer4")
    set_train_mode(model)
    assert model.training
    assert not model.bn1.training and not model.layer3[0].bn1.training
    assert model.layer4[0].bn1.training
