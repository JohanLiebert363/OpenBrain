"""Tumor-type model: glioma / meningioma / pituitary for an image already
judged to contain a tumor.

Kept separate from the tumor / no-tumor model on purpose: nearly all
no-tumor images come from one source (Br35H), so a 4-class model could
separate "no tumor" by source. The three tumor types all come from the
figshare + SARTAJ pool, which is less confounded (not proven unconfounded:
the two sources are merged in the folder names and cannot be separated).

Trained on brain-cropped images (data_mix_clean) with the same leak-free
joint split as mix_clean.pt (outputs/joint_split.json), keeping only images
whose folder names their tumor type.

    python -m brain_tumor.subtype --out checkpoints/subtype_clean.pt
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from brain_tumor.data import MRIDataset, build_transforms
from brain_tumor.model import build_model, load_checkpoint

SUBTYPES = ["glioma", "meningioma", "pituitary"]


def subtype_label(rel_path):
    """Index into SUBTYPES from the folder names, or None if not a typed tumor."""
    parts = str(rel_path).replace("\\", "/").split("/")
    if len(parts) < 2 or parts[0] != "tumor":
        return None
    folder = parts[1].lower()
    for i, name in enumerate(SUBTYPES):
        if folder == name or folder.endswith("_" + name):
            return i
    return None


def subtype_items(items, root):
    """[(abs path, subtype index)] for the typed-tumor entries of `items`."""
    out = []
    for rel, _ in items:
        lab = subtype_label(rel)
        if lab is not None:
            out.append((os.path.join(root, *str(rel).replace("\\", "/").split("/")), lab))
    return out


def build_subtype_model(pretrained=True, arch="resnet18"):
    model = build_model(pretrained=pretrained, arch=arch)
    model.fc = nn.Linear(model.fc.in_features, len(SUBTYPES))
    return model


def _run_epoch(model, loader, criterion, device, opt=None):
    train = opt is not None
    model.train(train)
    total, n, all_pred, all_y = 0.0, 0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            total += loss.item() * len(y)
            n += len(y)
            all_pred += logits.argmax(1).tolist()
            all_y += y.tolist()
    return total / n, np.array(all_y), np.array(all_pred)


def _confusion(y, pred):
    k = len(SUBTYPES)
    m = np.zeros((k, k), dtype=int)
    for t, p in zip(y, pred):
        m[t, p] += 1
    return m


def train_subtype(clean_dir, split_json, out_path, epochs=30, batch_size=16, lr=1e-4,
                  patience=5, seed=42, pretrained=True, device=None, log=print):
    """Train, keep the best-validation-loss weights, evaluate once on test.
    Returns the test report (also written next to the checkpoint)."""
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists; refusing to overwrite")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)
    with open(split_json, encoding="utf-8") as f:
        split = json.load(f)["clean"]
    sets = {k: subtype_items(split[k], clean_dir) for k in ("train", "val", "test")}
    for k, v in sets.items():
        if not v:
            raise ValueError(f"no typed tumor images in the {k} split")
    counts = np.bincount([l for _, l in sets["train"]], minlength=len(SUBTYPES))
    weights = torch.tensor(len(sets["train"]) / (len(SUBTYPES) * np.maximum(counts, 1)),
                           dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    g = torch.Generator().manual_seed(seed)
    loaders = {
        "train": DataLoader(MRIDataset(sets["train"], build_transforms(True)),
                            batch_size=batch_size, shuffle=True, generator=g),
        "val": DataLoader(MRIDataset(sets["val"], build_transforms(False)), batch_size=64),
        "test": DataLoader(MRIDataset(sets["test"], build_transforms(False)), batch_size=64),
    }
    model = build_subtype_model(pretrained).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, best_epoch, bad, history = float("inf"), None, 0, 0, []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, ty, tp = _run_epoch(model, loaders["train"], criterion, device, opt)
        va_loss, vy, vp = _run_epoch(model, loaders["val"], criterion, device)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": float((ty == tp).mean()),
                        "val_loss": va_loss, "val_acc": float((vy == vp).mean())})
        log(f"epoch {epoch}: train {tr_loss:.4f} / {history[-1]['train_acc']:.3f}  "
            f"val {va_loss:.4f} / {history[-1]['val_acc']:.3f}  ({time.time() - t0:.0f}s)")
        if va_loss < best:
            best, best_epoch, bad = va_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log(f"early stop (best epoch {best_epoch})")
                break
    model.load_state_dict(best_state)
    _, y, pred = _run_epoch(model, loaders["test"], criterion, device)
    conf = _confusion(y, pred)
    recall = {name: float(conf[i, i] / conf[i].sum()) if conf[i].sum() else 0.0
              for i, name in enumerate(SUBTYPES)}
    report = {"n_train": len(sets["train"]), "n_val": len(sets["val"]), "n_test": len(y),
              "test_accuracy": float((y == pred).mean()), "recall": recall,
              "confusion": conf.tolist(), "confusion_axes": "rows=true, cols=predicted",
              "best_epoch": best_epoch, "best_val_loss": best, "history": history}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    rel = lambda items: [(os.path.relpath(p, clean_dir), l) for p, l in items]  # noqa: E731
    torch.save({"model_state": best_state, "class_names": SUBTYPES,
                "config": {"task": "subtype", "arch": "resnet18", "standardized": True,
                           "resize": "stretch", "lr": lr, "batch_size": batch_size,
                           "seed": seed, "split": os.path.basename(split_json)},
                "train_items": rel(sets["train"]), "val_items": rel(sets["val"]),
                "test_items": rel(sets["test"]), "best_epoch": best_epoch,
                "best_val_loss": best}, out_path)
    with open(out_path[:-3] + "_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


class SubtypeModel:
    def __init__(self, model, device, class_names):
        self.model, self.device, self.class_names = model, device, class_names


def load_subtype(path, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = load_checkpoint(path, device)
    if ck.get("config", {}).get("task") != "subtype":
        raise ValueError(f"{path} is not a tumor-type checkpoint")
    model = build_subtype_model(pretrained=False)
    model.load_state_dict(ck["model_state"])
    model.to(device).eval()
    return SubtypeModel(model, device, list(ck["class_names"]))


@torch.no_grad()
def subtype_probs(sm, x):
    """Softmax over SUBTYPES for one preprocessed image tensor (1,3,H,W)."""
    return torch.softmax(sm.model(x.to(sm.device)), dim=1)[0].cpu().tolist()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clean_dir", default="data_mix_clean")
    p.add_argument("--split", default="outputs/joint_split.json")
    p.add_argument("--out", default="checkpoints/subtype_clean.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    a = p.parse_args(argv)
    r = train_subtype(a.clean_dir, a.split, a.out, a.epochs, a.batch_size, a.lr)
    print(json.dumps({k: v for k, v in r.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
