"""Export the demo's models to ONNX for the in-browser version (web/).

Everything that is plain arithmetic on the network's outputs is folded into
the ONNX graphs, so the browser only has to prepare the image:

  classifier.onnx  input (N,3,224,224) -> raw_prob, cal_prob (temperature
                   scaling), ood_distance (Mahalanobis "not a brain MRI"
                   feature check) and cam (N,224,224) Grad-CAM in [0,1]
  subtype.onnx     input (N,3,224,224) -> probs (N,3)
  seg.onnx         input (N,3,S,S)     -> prob (N,1,S,S) tumor-pixel probability

Grad-CAM needs no gradients here: the ResNet head is global average pooling
followed by one linear layer, so d logit_1 / d A_k(i,j) = fc.weight[1,k] / (H W)
at every position, which is exactly Grad-CAM's channel weight (the tests
check it against brain_tumor.gradcam.grad_cam).

    python -m brain_tumor.web_export --out web/models
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from brain_tumor import trust as T
from brain_tumor.data import IMAGENET_MEAN, IMAGENET_STD
from brain_tumor.standardize import OUT_SIZE


class ClassifierWeb(nn.Module):
    def __init__(self, model, temperature, ood):
        super().__init__()
        self.m = model
        self.register_buffer("w_cam", model.fc.weight[1].detach().clone().view(1, -1, 1, 1))
        self.register_buffer("means", torch.tensor(np.asarray(ood.means), dtype=torch.float32))
        self.register_buffer("prec", torch.tensor(np.asarray(ood.precision), dtype=torch.float32))
        self.temperature = float(temperature)

    def forward(self, x):
        m = self.m
        a = m.layer4(m.layer3(m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x))))))))
        f = a.mean(dim=(2, 3))
        logits = m.fc(f)
        margin = logits[:, 1] - logits[:, 0]
        raw = torch.sigmoid(margin)
        cal = torch.sigmoid(margin / self.temperature)
        diff = f.unsqueeze(1) - self.means.unsqueeze(0)               # (N,2,F)
        d2 = ((diff @ self.prec) * diff).sum(-1)                        # (N,2)
        dist = torch.sqrt(torch.clamp(d2.min(dim=1).values, min=0.0))
        cam = F.relu((a * (self.w_cam / (a.shape[2] * a.shape[3]))).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        lo = cam.amin(dim=(1, 2), keepdim=True)
        hi = cam.amax(dim=(1, 2), keepdim=True)
        cam = torch.where(hi > lo, (cam - lo) / torch.clamp(hi - lo, min=1e-12),
                          torch.zeros_like(cam))
        return raw, cal, dist, cam


class SubtypeWeb(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x):
        return torch.softmax(self.m(x), dim=1)


class SegWeb(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x):
        return torch.sigmoid(self.m(x))


def export_onnx(module, example, path, output_names):
    module.eval()
    with torch.no_grad():
        torch.onnx.export(module, (example,), path, input_names=["input"],
                          output_names=output_names, opset_version=17, dynamo=False,
                          dynamic_axes={"input": {0: "batch"}})
    return path


def build_meta(threshold, temperature, ood_threshold, standardize, subtype_names,
               seg_size, seg_threshold):
    return {"threshold": float(threshold), "temperature": float(temperature),
            "ood_threshold": float(ood_threshold), "unsure_low": T.UNSURE_LOW,
            "unsure_high": T.UNSURE_HIGH, "colour_max": T.COLOUR_MAX,
            "chroma_min": T.CHROMA_MIN, "standardize": bool(standardize),
            "crop_size": OUT_SIZE, "subtype_names": list(subtype_names),
            "seg_size": int(seg_size), "seg_threshold": float(seg_threshold),
            "imagenet_mean": list(IMAGENET_MEAN), "imagenet_std": list(IMAGENET_STD)}


def export_all(checkpoint, out_dir):
    """Export the Analyzer for `checkpoint` (with its trust sidecar, tumor-type
    and outline models) to out_dir; returns the meta dict."""
    from brain_tumor.analyzer import Analyzer
    an = Analyzer.from_checkpoint(checkpoint, device="cpu")
    if an.trust is None or an.subtype is None or an.seg is None:
        raise SystemExit("the web version needs the trust sidecar, subtype_clean.pt and seg_clean.pt")
    if an.tm.resize != "stretch":
        raise SystemExit("the web version supports resize='stretch' checkpoints only")
    os.makedirs(out_dir, exist_ok=True)
    x = torch.zeros(1, 3, 224, 224)
    export_onnx(ClassifierWeb(an.tm.model, an.trust.temperature, an.trust.ood), x,
                os.path.join(out_dir, "classifier.onnx"),
                ["raw_prob", "cal_prob", "ood_distance", "cam"])
    export_onnx(SubtypeWeb(an.subtype.model), x, os.path.join(out_dir, "subtype.onnx"), ["probs"])
    s = an.seg.size
    export_onnx(SegWeb(an.seg.model), torch.zeros(1, 3, s, s),
                os.path.join(out_dir, "seg.onnx"), ["prob"])
    meta = build_meta(an.tm.threshold, an.trust.temperature, an.trust.ood.threshold,
                      an.standardize, an.subtype.class_names, s, an.seg.threshold)
    meta["checkpoint"] = os.path.basename(checkpoint)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="checkpoints/mix_clean.pt")
    p.add_argument("--out", default="web/models")
    a = p.parse_args(argv)
    print(json.dumps(export_all(a.checkpoint, a.out), indent=2))


if __name__ == "__main__":
    main()
