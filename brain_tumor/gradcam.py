"""Grad-CAM heatmaps for the ResNet-18 classifier (hooks on `model.layer4`)."""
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
from brain_tumor.model import build_model, load_checkpoint  # noqa: E402

DEFAULT_CLASS_NAMES = ["no_tumor", "tumor"]


def grad_cam(model: torch.nn.Module, image: torch.Tensor, target_class: int = 1) -> np.ndarray:
    """Return a (224, 224) float32 Grad-CAM heatmap in [0, 1] for `target_class`.

    `image` is a normalized tensor of shape [3, 224, 224] or [1, 3, 224, 224].
    """
    if image.dim() == 3:
        image = image.unsqueeze(0)
    if image.dim() != 4 or image.shape[0] != 1:
        raise ValueError(f"expected image of shape [3,H,W] or [1,3,H,W], got {tuple(image.shape)}")
    image = image.detach()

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


def save_overlay(image_path: str, checkpoint_path: str, out_path: str) -> None:
    """Save the image with its tumor-class Grad-CAM heatmap overlaid."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = load_checkpoint(checkpoint_path, device)
    class_names = list(ckpt.get("class_names", DEFAULT_CLASS_NAMES))
    resize = ckpt.get("config", {}).get("resize", "stretch")
    model = build_model(pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    gray = load_grayscale(image_path)
    tensor = build_transforms(False, resize=resize)(gray).to(device)
    cam = grad_cam(model, tensor, target_class=1)
    with torch.no_grad():
        probs = torch.softmax(model(tensor.unsqueeze(0)), dim=1)[0]
    pred = int(probs.argmax())
    tumor_prob = float(probs[1])

    base = np.asarray(resize_for_display(gray, resize))
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    fig = plt.figure(figsize=(4, 4))
    try:
        ax = fig.add_subplot(111)
        ax.imshow(base, cmap="gray")
        ax.imshow(cam, cmap="jet", alpha=0.4)
        ax.set_title(f"{class_names[pred]} (tumor prob {tumor_prob:.2f})")
        ax.axis("off")
        fig.savefig(out_path, bbox_inches="tight")
    finally:
        plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Grad-CAM overlay for a brain MRI slice")
    p.add_argument("--image", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    try:
        save_overlay(args.image, args.checkpoint, args.out)
    except (ValueError, FileNotFoundError) as e:
        p.error(str(e))
    print(f"saved overlay to {args.out}")


if __name__ == "__main__":
    main()
