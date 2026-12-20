"""Grad-CAM heatmaps for the ResNet classifiers (hooks on `model.layer4`)."""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from brain_tumor.data import (  # noqa: E402
    IMAGE_SIZE,
    build_transforms,
    load_grayscale,
    resize_for_display,
)
from brain_tumor.inference import (  # noqa: E402
    apply_threshold,
    load_trained,
    tumor_probs_batch,
)


def grad_cam(model: torch.nn.Module, image: torch.Tensor, target_class: int = 1) -> np.ndarray:
    """Return a (224, 224) float32 Grad-CAM heatmap in [0, 1] for `target_class`.

    `image` is a normalized tensor of shape [3, 224, 224] or [1, 3, 224, 224].
    """
    if image.dim() == 3:
        image = image.unsqueeze(0)
    if image.dim() != 4 or image.shape[0] != 1:
        raise ValueError(f"expected image of shape [3,H,W] or [1,3,H,W], got {tuple(image.shape)}")
    # A leaf that requires grad keeps the graph alive even when every backbone
    # parameter is frozen (e.g. set_trainable(model, "head")); the clone leaves
    # the caller's tensor untouched.
    image = image.detach().clone().requires_grad_(True)

    store = {}

    def forward_hook(_module, _inputs, output):
        store["activations"] = output

        def save_grad(grad):
            store["gradients"] = grad

        # Tensor hook on the activation: avoids full-backward-hook warnings/in-place issues.
        output.register_hook(save_grad)

    was_training = model.training
    model.eval()
    handle = model.layer4.register_forward_hook(forward_hook)
    try:
        with torch.enable_grad():
            model.zero_grad()
            logits = model(image)
            if not 0 <= target_class < logits.shape[1]:
                raise ValueError(f"target_class {target_class} out of range for {logits.shape[1]} outputs")
            logits[0, target_class].backward()
        acts = store["activations"].detach()
        grads = store["gradients"].detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy().astype(np.float32)
        lo, hi = float(cam.min()), float(cam.max())
        if hi == lo:
            return np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        return ((cam - lo) / (hi - lo)).astype(np.float32)
    finally:
        handle.remove()
        model.zero_grad()
        model.train(was_training)


def save_overlay(image_path: str, checkpoint_path: str, out_path: str,
                 side_by_side: bool = False, device=None) -> dict:
    """Save the image with its tumor-class Grad-CAM heatmap overlaid.

    Arch, resize mode and decision threshold come from the checkpoint (via
    `inference.load_trained`). The predicted class is "tumor" when
    P(tumor) >= the checkpoint threshold. With `side_by_side`, the plain image
    is saved to the left of the overlay. Returns the prediction details.
    """
    tm = load_trained(checkpoint_path, device)
    gray = load_grayscale(image_path)
    tensor = build_transforms(False, resize=tm.resize)(gray).to(tm.device)
    cam = grad_cam(tm.model, tensor, target_class=1)
    tumor_prob = float(tumor_probs_batch(tm.model, tensor.unsqueeze(0))[0])
    pred = apply_threshold([tumor_prob], tm.threshold)[0]
    title = (f"{tm.class_names[pred]} (P(tumor) {tumor_prob:.2f}, "
             f"threshold {tm.threshold:.2f})")

    base = np.asarray(resize_for_display(gray, tm.resize))
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    fig = plt.figure(figsize=(8, 4) if side_by_side else (4, 4))
    try:
        if side_by_side:
            left = fig.add_subplot(121)
            left.imshow(base, cmap="gray")
            left.set_title("original")
            left.axis("off")
            ax = fig.add_subplot(122)
        else:
            ax = fig.add_subplot(111)
        ax.imshow(base, cmap="gray")
        ax.imshow(cam, cmap="jet", alpha=0.4)
        ax.set_title(title)
        ax.axis("off")
        fig.savefig(out_path, bbox_inches="tight")
    finally:
        plt.close(fig)
    return {"predicted_class": tm.class_names[pred], "tumor_prob": tumor_prob,
            "threshold": tm.threshold, "arch": tm.arch, "resize": tm.resize,
            "title": title, "out_path": out_path}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Grad-CAM overlay for a brain MRI slice")
    p.add_argument("--image", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--side_by_side", action="store_true",
                   help="save the original image next to the overlay")
    args = p.parse_args(argv)
    try:
        info = save_overlay(args.image, args.checkpoint, args.out,
                            side_by_side=args.side_by_side)
    except (ValueError, OSError, RuntimeError) as e:
        # OSError: missing/corrupt image or checkpoint; RuntimeError: weights
        # that do not fit the stored arch
        p.error(str(e))
    print(f"{info['title']} [{info['arch']}]")
    print(f"saved overlay to {args.out}")


if __name__ == "__main__":
    main()
