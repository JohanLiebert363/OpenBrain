"""How much to trust one answer: calibrated confidence and a "not a brain
MRI" check, stored in a sidecar file next to a checkpoint (<name>.trust.npz).

- Calibration: temperature scaling. One number T divides the logits; it is
  fitted by maximum likelihood on the validation split and reported on the
  test split. It changes confidence, never the ranking of images.
- Out-of-distribution (OOD) check: Mahalanobis distance of the penultimate
  (512-d) features to the nearest class mean, with a covariance shared by
  both classes, fitted on the training split. The cut-off is a quantile of
  the validation distances (default 99.5%), so about 0.5% of genuine MRIs
  are expected to be flagged. It catches inputs unlike the training
  images; it is not a guarantee, and unusual real MRIs can be flagged too.

    python -m brain_tumor.trust fit --checkpoint checkpoints/mix_clean.pt --data_dir data_mix_clean
    (data_mix_clean is already cropped; add --crop only when data_dir holds raw images)
    python -m brain_tumor.trust check --checkpoint checkpoints/mix_clean.pt --input some_folder
"""
import argparse
import json
import os
from dataclasses import dataclass, field

import numpy as np
import torch

UNSURE_LOW, UNSURE_HIGH = 0.2, 0.8  # calibrated P(tumor) in between -> "unsure"
DEFAULT_QUANTILE = 0.995


# --- model internals -------------------------------------------------------

@torch.no_grad()
def logits_and_features(model, x):
    """(logits (N,2), penultimate features (N,F)) as numpy, one forward pass."""
    model.eval()
    store = {}
    handle = model.avgpool.register_forward_hook(
        lambda _m, _i, out: store.__setitem__("f", torch.flatten(out, 1)))
    try:
        logits = model(x)
    finally:
        handle.remove()
    return logits.cpu().numpy().astype(np.float64), store["f"].cpu().numpy().astype(np.float64)


# --- calibration -----------------------------------------------------------

def _margin(logits):
    logits = np.asarray(logits, dtype=np.float64)
    return logits[:, 1] - logits[:, 0]


def calibrated_prob(logits, temperature):
    """P(tumor) after dividing the logits by `temperature`."""
    return 1.0 / (1.0 + np.exp(-_margin(logits) / float(temperature)))


def fit_temperature(logits, labels):
    """Temperature minimising the negative log-likelihood of `labels`."""
    from scipy.optimize import minimize_scalar

    m = _margin(logits)
    y = np.asarray(labels, dtype=np.float64)

    def nll(log_t):
        z = m / np.exp(log_t)
        # log(1 + e^-z) for y=1, log(1 + e^z) for y=0, numerically stable
        return float(np.mean(np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y)))

    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(100.0)), method="bounded")
    return float(np.exp(res.x))


# --- out-of-distribution ---------------------------------------------------

@dataclass
class OODDetector:
    means: np.ndarray       # (2, F)
    precision: np.ndarray   # (F, F)
    threshold: float

    def distance(self, feats):
        feats = np.atleast_2d(np.asarray(feats, dtype=np.float64))
        d = []
        for mu in self.means:
            diff = feats - mu
            d.append(np.einsum("ij,jk,ik->i", diff, self.precision, diff))
        return np.sqrt(np.maximum(np.min(d, axis=0), 0))


def fit_ood(train_feats, train_labels, val_feats, quantile=DEFAULT_QUANTILE, shrink=1e-3):
    """Class means + shared (slightly shrunk) covariance from training
    features; cut-off = `quantile` of the validation distances."""
    x = np.asarray(train_feats, dtype=np.float64)
    y = np.asarray(train_labels)
    means = np.stack([x[y == c].mean(0) if (y == c).any() else x.mean(0) for c in (0, 1)])
    centred = x - means[(y == 1).astype(int)]
    cov = centred.T @ centred / max(len(x) - 2, 1)
    cov += shrink * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
    det = OODDetector(means, np.linalg.inv(cov), 0.0)
    det.threshold = float(np.quantile(det.distance(val_feats), quantile))
    return det


# --- the verdict -----------------------------------------------------------

# Colour check. Brain MRIs are grayscale: of 9,582 training and PMRAM scans
# the most colourful had 4.5% of pixels with chroma > 30 (JPEG tinting).
# Photos usually have far more (median 38%), so an image above 10% is
# called "not a brain MRI" whatever the model says.
CHROMA_MIN = 30
COLOUR_MAX = 0.10


def colour_fraction(img, max_side=512):
    """Fraction of pixels whose max(R,G,B) - min(R,G,B) exceeds CHROMA_MIN.
    0.0 for single-channel images. Large images are shrunk first (speed)."""
    if img.mode not in ("RGB", "RGBA", "P", "CMYK", "YCbCr", "LAB", "HSV", "PA"):
        return 0.0
    small = img.convert("RGB")
    if max(small.size) > max_side:
        small = small.copy()
        small.thumbnail((max_side, max_side))
    a = np.asarray(small, dtype=np.int16)
    return float(((a.max(axis=2) - a.min(axis=2)) > CHROMA_MIN).mean())


def verdict(prob, threshold, ood, low=UNSURE_LOW, high=UNSURE_HIGH, colourful=False):
    """'not_mri', 'unsure', 'tumor' or 'no_tumor' for a calibrated P(tumor).
    ood: the feature check failed; colourful: the colour check failed."""
    if ood or colourful:
        return "not_mri"
    if low < prob < high:
        return "unsure"
    return "tumor" if prob >= threshold else "no_tumor"


@dataclass
class Trust:
    temperature: float
    ood: OODDetector
    report: dict = field(default_factory=dict)


def trust_path(checkpoint_path):
    return os.path.splitext(checkpoint_path)[0] + ".trust.npz"


def save_trust(t, checkpoint_path):
    path = trust_path(checkpoint_path)
    np.savez(path, temperature=t.temperature, means=t.ood.means, precision=t.ood.precision,
             threshold=t.ood.threshold, report=json.dumps(t.report))
    return path


def load_trust(checkpoint_path):
    """The checkpoint's Trust, or None if it has no sidecar."""
    path = trust_path(checkpoint_path)
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=False)
    return Trust(float(z["temperature"]),
                 OODDetector(z["means"], z["precision"], float(z["threshold"])),
                 json.loads(str(z["report"])))


# --- fitting on a real checkpoint -------------------------------------------

def _gather(tm, items, data_dir, standardize, batch_size=64, log=None):
    from brain_tumor.data import build_transforms, load_grayscale
    from brain_tumor.standardize import standardize_image

    tf = build_transforms(False, resize=tm.resize)
    all_l, all_f, labels = [], [], []
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        xs = []
        for rel, lab in chunk:
            p = os.path.join(data_dir, *str(rel).replace("\\", "/").split("/"))
            img = standardize_image(p)[0].convert("L") if standardize else load_grayscale(p)
            xs.append(tf(img))
            labels.append(int(lab))
        lg, ft = logits_and_features(tm.model, torch.stack(xs).to(tm.device))
        all_l.append(lg)
        all_f.append(ft)
        if log:
            log(f"  {min(i + batch_size, len(items))}/{len(items)}")
    return np.concatenate(all_l), np.concatenate(all_f), np.array(labels)


def fit_for_checkpoint(checkpoint_path, data_dir, standardize, device=None, log=print,
                       quantile=DEFAULT_QUANTILE):
    """Fit and save the sidecar; returns the Trust. Test split is only scored."""
    from brain_tumor.inference import load_trained
    from brain_tumor.metrics import brier_score, expected_calibration_error

    tm = load_trained(checkpoint_path, device)
    data = {}
    for split in ("train", "val", "test"):
        log(f"{split}: {len(tm.ckpt[split + '_items'])} images")
        data[split] = _gather(tm, tm.ckpt[split + "_items"], data_dir, standardize)
    t = fit_temperature(data["val"][0], data["val"][2])
    det = fit_ood(data["train"][1], data["train"][2], data["val"][1], quantile)
    tl, tf_, ty = data["test"]
    raw, cal = calibrated_prob(tl, 1.0), calibrated_prob(tl, t)
    v = np.array([verdict(p, tm.threshold, False) for p in cal])
    sure = v != "unsure"
    pred_sure = (cal[sure] >= tm.threshold).astype(int)
    report = {
        "temperature": t, "ood_quantile": quantile, "ood_threshold": det.threshold,
        "test_n": int(len(ty)),
        "test_ece_before": expected_calibration_error(ty, raw),
        "test_ece_after": expected_calibration_error(ty, cal),
        "test_brier_before": brier_score(ty, raw), "test_brier_after": brier_score(ty, cal),
        "test_unsure_fraction": float(1 - sure.mean()),
        "test_accuracy_all": float(((cal >= tm.threshold).astype(int) == ty).mean()),
        "test_accuracy_when_sure": float((pred_sure == ty[sure]).mean()) if sure.any() else None,
        "test_errors_all": int(((cal >= tm.threshold).astype(int) != ty).sum()),
        "test_errors_when_sure": int((pred_sure != ty[sure]).sum()),
        "test_flagged_not_mri_fraction": float((det.distance(tf_) > det.threshold).mean()),
    }
    tr = Trust(t, det, report)
    path = save_trust(tr, checkpoint_path)
    log(f"saved {path}")
    return tr


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--checkpoint", required=True)
    f.add_argument("--data_dir", required=True,
                   help="folder the checkpoint's train/val/test paths are relative to")
    f.add_argument("--crop", action="store_true",
                   help="apply the brain crop to the data_dir images; only for raw "
                        "images (data_mix_clean is already cropped: leave this off)")
    f.add_argument("--quantile", type=float, default=DEFAULT_QUANTILE)
    c = sub.add_parser("check", help="share of images in a folder flagged as not-MRI")
    c.add_argument("--checkpoint", required=True)
    c.add_argument("--input", required=True)
    a = p.parse_args(argv)
    if a.cmd == "fit":
        tr = fit_for_checkpoint(a.checkpoint, a.data_dir, a.crop, quantile=a.quantile)
        print(json.dumps(tr.report, indent=2))
    else:
        from brain_tumor.analyzer import Analyzer
        from brain_tumor.predict import collect_images
        an = Analyzer.from_checkpoint(a.checkpoint)
        rows = [an.analyze_path(pth) for pth in collect_images(a.input)]
        flagged = sum(r["verdict"] == "not_mri" for r in rows)
        print(f"{flagged} of {len(rows)} flagged as not a brain MRI")


if __name__ == "__main__":
    main()
