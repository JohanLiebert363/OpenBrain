"""One image in, one verdict out: the pipeline shared by the terminal app and
the web demo.

    brain crop (if the checkpoint was trained on cropped images)
      -> tumor / no-tumor model -> calibrated P(tumor)    (trust sidecar)
      -> "not a brain MRI?" checks: colour (always) and the model's
         features (trust sidecar)
      -> verdict: tumor / no_tumor / unsure / not_mri
      -> tumor type (glioma / meningioma / pituitary) and tumor outline when
         the verdict is tumor and those checkpoints sit beside the model
         (subtype_clean.pt, seg_clean.pt)

Without a trust sidecar the verdict is the plain thresholded prediction,
except that colourful images are still called not_mri.
"""
import os

import torch

from brain_tumor import trust as T
from PIL import Image

from brain_tumor.data import build_transforms, load_grayscale
from brain_tumor.inference import apply_threshold, load_trained, needs_standardize
from brain_tumor.standardize import standardize_gray

SUBTYPE_FILE = "subtype_clean.pt"


class Analyzer:
    def __init__(self, tm, standardize, trust=None, subtype=None, name="", seg=None):
        self.tm, self.standardize, self.trust, self.subtype = tm, standardize, trust, subtype
        self.seg = seg
        self.name = name
        self._tf = build_transforms(False, resize=tm.resize)
        self._sub_tf = build_transforms(False)

    @classmethod
    def from_checkpoint(cls, path, device=None, crop=None, subtype_path="auto",
                        seg_path="auto"):
        """Load a checkpoint with its trust sidecar and, with "auto", the
        tumor-type (subtype_clean.pt) and outline (seg_clean.pt) models
        saved beside it."""
        from brain_tumor.segment import SEG_FILE, load_segmenter
        from brain_tumor.subtype import load_subtype

        tm = load_trained(path, device)
        standardize = crop if crop is not None else needs_standardize(tm.ckpt)
        if subtype_path == "auto":
            cand = os.path.join(os.path.dirname(os.path.abspath(path)), SUBTYPE_FILE)
            subtype_path = cand if os.path.exists(cand) else None
        sub = load_subtype(subtype_path, tm.device) if subtype_path else None
        if seg_path == "auto":
            cand = os.path.join(os.path.dirname(os.path.abspath(path)), SEG_FILE)
            seg_path = cand if os.path.exists(cand) else None
        seg = load_segmenter(seg_path, tm.device) if seg_path else None
        name = os.path.splitext(os.path.basename(path))[0]
        return cls(tm, standardize, T.load_trust(path), sub, name, seg)

    def prepare(self, gray):
        """(model input image, preprocess label)."""
        if not self.standardize:
            return gray, "raw"
        img, info = standardize_gray(gray)
        return img.convert("L"), ("cropped" if info["status"] == "ok" else "fallback")

    def analyze_gray(self, gray, threshold=None, tta=False, colour=0.0):
        """`colour`: trust.colour_fraction of the original image (the
        grayscale copy has lost it); above trust.COLOUR_MAX -> not_mri."""
        tm = self.tm
        colourful = colour > T.COLOUR_MAX
        threshold = tm.threshold if threshold is None else float(threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")
        img, prep = self.prepare(gray)
        x = self._tf(img).unsqueeze(0).to(tm.device)
        logits, feats = T.logits_and_features(tm.model, x)
        if tta:
            l2, f2 = T.logits_and_features(tm.model, torch.flip(x, dims=[3]))
            logits, feats = (logits + l2) / 2, (feats + f2) / 2
        raw = float(T.calibrated_prob(logits, 1.0)[0])
        pred = tm.class_names[apply_threshold([raw], threshold)[0]]
        if self.trust:
            prob = float(T.calibrated_prob(logits, self.trust.temperature)[0])
            dist = float(self.trust.ood.distance(feats)[0])
            v = T.verdict(prob, threshold, dist > self.trust.ood.threshold,
                          colourful=colourful)
        else:
            prob, dist = raw, None
            v = "not_mri" if colourful else pred
        sub, sub_p = None, None
        if self.subtype is not None and v == "tumor":
            from brain_tumor.subtype import subtype_probs
            sub_img = img if self.standardize else standardize_gray(gray)[0].convert("L")
            probs = subtype_probs(self.subtype, self._sub_tf(sub_img).unsqueeze(0))
            k = max(range(len(probs)), key=probs.__getitem__)
            sub, sub_p = self.subtype.class_names[k], float(probs[k])
        mask = area = None
        if self.seg is not None and v == "tumor":
            from brain_tumor.segment import predict_mask
            mask = predict_mask(self.seg, gray)  # trained on whole, uncropped slices
            area = float(100.0 * mask.mean())
        return {"tumor_prob": prob, "raw_prob": raw, "prediction": pred, "verdict": v,
                "threshold": threshold, "preprocess": prep, "ood_distance": dist,
                "subtype": sub, "subtype_prob": sub_p, "colour_fraction": float(colour),
                "tumor_mask": mask, "tumor_area_pct": area}

    def analyze_path(self, path, threshold=None, tta=False):
        from brain_tumor.dicom import dicom_to_rgb, is_dicom
        if is_dicom(path):
            rgb = dicom_to_rgb(path)
            colour = T.colour_fraction(rgb) if rgb is not None else 0.0
        else:
            with Image.open(path) as im:
                im.load()
                colour = T.colour_fraction(im)
        return {"path": path,
                **self.analyze_gray(load_grayscale(path), threshold, tta, colour)}
