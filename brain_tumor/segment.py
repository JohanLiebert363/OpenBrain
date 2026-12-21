"""Tumor outline model: a U-Net that marks the tumor's pixels in an MRI slice
judged to contain a tumor.

Trained on the figshare dataset of Cheng et al. (3,064 T1 contrast-enhanced
slices, 233 patients, hand-drawn tumor masks), imported by
scripts/import_figshare_masks.py. Splits use the dataset's patient-level
folds: fold 1 is the held-out test set, fold 2 validation (early stopping
and the mask threshold), folds 3-5 training. No patient is in two splits.

The model has only seen slices that contain a tumor, all from two hospitals
and one MRI sequence (T1 with contrast). The outline is not a measurement:
pixel size is unknown for an arbitrary image, so the app reports the area as
a share of the image only.

    python -m brain_tumor.segment --data D:/OpenBrainData/figshare_seg --out checkpoints/seg_clean.pt
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

SEG_FILE = "seg_clean.pt"
DEFAULT_SIZE = 256
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# ---------------------------------------------------------------- model
class _Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class UNet(nn.Module):
    """U-Net decoder on a ResNet18 encoder. Input (B,3,H,W), output logits (B,1,H,W)."""

    def __init__(self, pretrained=True):
        super().__init__()
        enc = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)          # 64, H/2
        self.pool = enc.maxpool
        self.l1, self.l2, self.l3, self.l4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4
        self.u3 = _Up(512, 256, 256)
        self.u2 = _Up(256, 128, 128)
        self.u1 = _Up(128, 64, 64)
        self.u0 = _Up(64, 64, 64)
        self.head = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(32, 1, 1))

    def forward(self, x):
        size = x.shape[-2:]
        x0 = self.stem(x)
        x1 = self.l1(self.pool(x0))
        x2 = self.l2(x1)
        x3 = self.l3(x2)
        x4 = self.l4(x3)
        d = self.u0(self.u1(self.u2(self.u3(x4, x3), x2), x1), x0)
        d = F.interpolate(d, size=size, mode="bilinear", align_corners=False)
        return self.head(d)


def build_unet(pretrained=True):
    return UNet(pretrained)


# ---------------------------------------------------------------- metrics
def dice(pred, true):
    pred, true = np.asarray(pred, bool), np.asarray(true, bool)
    s = pred.sum() + true.sum()
    return 1.0 if s == 0 else float(2 * (pred & true).sum() / s)


def iou(pred, true):
    pred, true = np.asarray(pred, bool), np.asarray(true, bool)
    u = (pred | true).sum()
    return 1.0 if u == 0 else float((pred & true).sum() / u)


# ---------------------------------------------------------------- data
def read_meta(root):
    with open(os.path.join(root, "meta.csv"), newline="") as fh:
        return [{**r, "fold": int(r["fold"])} for r in csv.DictReader(fh)]


def split_by_fold(rows, test_fold=1, val_fold=2):
    sp = {"train": [], "val": [], "test": []}
    for r in rows:
        k = "test" if r["fold"] == test_fold else "val" if r["fold"] == val_fold else "train"
        sp[k].append(r)
    return sp


def _normalize_gray(arr):
    """uint8/float HxW -> float32 in [0,1], scaled between the 1st and 99.5th
    percentile so 8-bit copies with different contrast look alike."""
    a = np.asarray(arr, dtype=np.float32)
    lo, hi = np.percentile(a, [1, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((a - lo) / (hi - lo), 0, 1).astype(np.float32)


def _to_input(t01):
    """(1,H,W) in [0,1] -> (3,H,W) ImageNet-normalised."""
    return (t01.expand(3, -1, -1) - _MEAN) / _STD


class SegDataset(Dataset):
    """Images and masks preloaded at size x size (stretched, like the classifier)."""

    def __init__(self, root, rows, size=DEFAULT_SIZE, train=False):
        self.rows, self.size, self.train = rows, size, train
        self.imgs, self.masks = [], []
        for r in rows:
            g = Image.open(os.path.join(root, "images", f"{r['id']}.png")).convert("L")
            m = Image.open(os.path.join(root, "masks", f"{r['id']}.png")).convert("L")
            img = _normalize_gray(np.asarray(g.resize((size, size), Image.BILINEAR)))
            self.imgs.append(torch.from_numpy(img)[None])
            mk = np.asarray(m.resize((size, size), Image.NEAREST)) > 127
            self.masks.append(torch.from_numpy(mk.astype(np.float32))[None])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x, y = self.imgs[i], self.masks[i]
        if self.train:
            if random.random() < 0.5:
                x, y = TF.hflip(x), TF.hflip(y)
            ang = random.uniform(-15, 15)
            sc = random.uniform(0.85, 1.15)
            tr = [int(random.uniform(-0.08, 0.08) * self.size) for _ in range(2)]
            x = TF.affine(x, ang, tr, sc, [0.0], interpolation=TF.InterpolationMode.BILINEAR)
            y = TF.affine(y, ang, tr, sc, [0.0], interpolation=TF.InterpolationMode.NEAREST)
            x = x.clamp(0, 1) ** random.uniform(0.7, 1.4)
        return _to_input(x), y


# ---------------------------------------------------------------- training
def _loss(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    soft_dice = (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return bce + (1 - soft_dice).mean()


@torch.no_grad()
def _probs(model, loader, device):
    model.eval()
    out, ys = [], []
    for x, y in loader:
        out.append(torch.sigmoid(model(x.to(device))).cpu())
        ys.append(y)
    return torch.cat(out)[:, 0].numpy(), torch.cat(ys)[:, 0].numpy() > 0.5


def _mean_dice(probs, masks, thr):
    return float(np.mean([dice(p > thr, m) for p, m in zip(probs, masks)]))


def evaluate(probs, masks, rows, thr):
    """Per-image Dice / IoU at `thr`; detected = Dice >= 0.1."""
    d = np.array([dice(p > thr, m) for p, m in zip(probs, masks)])
    j = np.array([iou(p > thr, m) for p, m in zip(probs, masks)])
    by = {}
    for lab in sorted({r["label"] for r in rows}):
        k = np.array([r["label"] == lab for r in rows])
        by[lab] = {"n": int(k.sum()), "dice_mean": float(d[k].mean()),
                   "dice_median": float(np.median(d[k])), "detected": float((d[k] >= 0.1).mean())}
    return {"n_test": len(d), "test_dice_mean": float(d.mean()),
            "test_dice_median": float(np.median(d)), "test_iou_mean": float(j.mean()),
            "test_detected": float((d >= 0.1).mean()), "by_type": by}


def train_segmenter(root, out_path, epochs=40, batch_size=16, lr=3e-4, patience=8,
                    size=DEFAULT_SIZE, seed=42, pretrained=True, device=None, log=print):
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists; refusing to overwrite")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    sp = split_by_fold(read_meta(root))
    for k, v in sp.items():
        if not v:
            raise ValueError(f"empty {k} split")
    g = torch.Generator().manual_seed(seed)
    tr = DataLoader(SegDataset(root, sp["train"], size, True), batch_size=batch_size,
                    shuffle=True, generator=g, drop_last=len(sp["train"]) > batch_size)
    va = DataLoader(SegDataset(root, sp["val"], size), batch_size=32)
    te = DataLoader(SegDataset(root, sp["test"], size), batch_size=32)
    model = build_unet(pretrained).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, best_epoch, bad, history = -1.0, None, 0, 0, []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            loss = _loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
            n += len(x)
        sched.step()
        vd = _mean_dice(*_probs(model, va, device), 0.5)
        history.append({"epoch": epoch, "train_loss": tot / n, "val_dice": vd})
        log(f"epoch {epoch}: train loss {tot / n:.4f}  val dice {vd:.4f}  ({time.time() - t0:.0f}s)")
        if vd > best:
            best, best_epoch, bad = vd, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log(f"early stop (best epoch {best_epoch})")
                break
    model.load_state_dict(best_state)
    vp, vm = _probs(model, va, device)
    thr = max((0.3, 0.4, 0.5, 0.6, 0.7), key=lambda t: _mean_dice(vp, vm, t))
    tp, tm = _probs(model, te, device)
    report = {**evaluate(tp, tm, sp["test"], thr), "threshold": thr,
              "val_dice_at_threshold": _mean_dice(vp, vm, thr),
              "n_train": len(sp["train"]), "n_val": len(sp["val"]),
              "patients": {k: len({r["pid"] for r in v}) for k, v in sp.items()},
              "size": size, "best_epoch": best_epoch, "history": history,
              "note": "Dice measured at the model's input size (masks resized with nearest)."}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save({"model_state": best_state,
                "config": {"task": "segment", "size": size, "threshold": thr, "lr": lr,
                           "batch_size": batch_size, "seed": seed},
                "split_ids": {k: [r["id"] for r in v] for k, v in sp.items()},
                "best_epoch": best_epoch}, out_path)
    with open(out_path[:-3] + "_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


# ---------------------------------------------------------------- inference
class Segmenter:
    def __init__(self, model, device, size=DEFAULT_SIZE, threshold=0.5):
        self.model, self.device, self.size, self.threshold = model, device, size, threshold


def load_segmenter(path, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck.get("config", {})
    if cfg.get("task") != "segment":
        raise ValueError(f"{path} is not a tumor outline checkpoint")
    model = build_unet(pretrained=False)
    model.load_state_dict(ck["model_state"])
    model.to(device).eval()
    return Segmenter(model, device, cfg["size"], cfg["threshold"])


@torch.no_grad()
def predict_mask(sm, gray):
    """Boolean tumor mask at the size of `gray` (a grayscale PIL image)."""
    w, h = gray.size
    a = _normalize_gray(np.asarray(gray.convert("L").resize((sm.size, sm.size), Image.BILINEAR)))
    x = _to_input(torch.from_numpy(a)[None])[None].to(sm.device)
    p = torch.sigmoid(sm.model(x))
    p = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)
    return p[0, 0].cpu().numpy() > sm.threshold


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder made by scripts/import_figshare_masks.py")
    p.add_argument("--out", default=os.path.join("checkpoints", SEG_FILE))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--size", type=int, default=DEFAULT_SIZE)
    a = p.parse_args(argv)
    r = train_segmenter(a.data, a.out, a.epochs, a.batch_size, size=a.size)
    print(json.dumps({k: v for k, v in r.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
