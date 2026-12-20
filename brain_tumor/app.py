"""Local web demo: upload a brain MRI slice, get P(tumor) and a Grad-CAM overlay.

The analysis lives in `analyze`, which does not import gradio, so it can be
unit-tested and reused. Gradio is optional (requirements-extra.txt) and only
imported when the demo is built. The server binds to 127.0.0.1 unless told
otherwise, and a public share link is off unless --share is given.
"""
import argparse
import io

import matplotlib
import numpy as np
from PIL import Image

from brain_tumor.data import build_transforms, load_grayscale, resize_for_display
from brain_tumor.gradcam import grad_cam
from brain_tumor.inference import apply_threshold, load_trained, tumor_probs_batch
from brain_tumor.predict import DISCLAIMER

EXTRA_HINT = "pip install -r requirements-extra.txt"
OVERLAY_ALPHA = 0.4
_PNG_MODES = ("1", "L", "LA", "P", "PA", "RGB", "RGBA")


def _to_grayscale(pil_image):
    """Grayscale exactly as training loads files (data.load_grayscale).

    The image is round-tripped through an in-memory lossless file so that
    16-bit/float scaling and transparency handling are shared, not copied:
    PNG keeps alpha and palette transparency, TIFF keeps 16/32-bit and float.
    """
    fmt = "PNG" if pil_image.mode in _PNG_MODES else "TIFF"
    buf = io.BytesIO()
    pil_image.save(buf, format=fmt)
    buf.seek(0)
    return load_grayscale(buf)


def _colorize(base_gray, cam, alpha=OVERLAY_ALPHA):
    """Blend a [0,1] heatmap (jet colormap) over a grayscale image -> uint8 RGB."""
    base = np.asarray(base_gray, dtype=np.float32)[..., None].repeat(3, axis=2) / 255.0
    heat = matplotlib.colormaps["jet"](cam)[..., :3].astype(np.float32)
    out = (1.0 - alpha) * base + alpha * heat
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def analyze(tm, pil_image):
    """P(tumor), the thresholded class and a Grad-CAM overlay for one image.

    `tm` is an inference.TrainedModel; its resize mode and decision threshold
    are used. `pil_image` is a PIL image of any mode (or a numpy array).
    Returns {"prob": float, "label": class name, "threshold": float,
    "overlay": uint8 array (224, 224, 3)} where the overlay is the image the
    model sees with the tumor-class heatmap blended on top.
    """
    if pil_image is None:
        raise ValueError("no image given; upload an MRI slice")
    if isinstance(pil_image, np.ndarray):
        pil_image = Image.fromarray(pil_image)
    gray = _to_grayscale(pil_image)
    tensor = build_transforms(False, resize=tm.resize)(gray).to(tm.device)
    prob = float(tumor_probs_batch(tm.model, tensor.unsqueeze(0))[0])
    label = tm.class_names[apply_threshold([prob], tm.threshold)[0]]
    cam = grad_cam(tm.model, tensor, target_class=1)
    overlay = _colorize(resize_for_display(gray, tm.resize), cam)
    return {"prob": prob, "label": label, "threshold": tm.threshold,
            "overlay": overlay}


def _import_gradio():
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(f"the web demo needs gradio, which is not installed; "
                          f"run `{EXTRA_HINT}`") from exc
    return gr


def build_demo(tm):
    """The gradio Blocks app for `tm` (imports gradio lazily)."""
    gr = _import_gradio()

    def run(image):
        if image is None:
            raise gr.Error("Upload an MRI slice first.")
        try:
            r = analyze(tm, image)
        except (ValueError, OSError) as e:
            raise gr.Error(str(e))
        summary = (f"P({tm.class_names[1]}) = {r['prob']:.3f}\n"
                   f"Predicted: {r['label']} (threshold {r['threshold']:.3f})\n\n"
                   f"{DISCLAIMER}")
        return summary, r["overlay"]

    with gr.Blocks(title="Brain MRI tumor classifier (research demo)") as demo:
        gr.Markdown(f"# Brain MRI tumor classifier: research demo\n\n"
                    f"> **{DISCLAIMER}**\n\n"
                    f"Model: {tm.arch}, resize `{tm.resize}`, decision threshold "
                    f"{tm.threshold:.3f}. The heatmap shows where the model looked, "
                    f"not proof that it looked at the right thing.")
        with gr.Row():
            inp = gr.Image(type="pil", label="MRI slice")
            overlay = gr.Image(type="numpy", label="Grad-CAM (tumor class)")
        result = gr.Textbox(label="Result (not a diagnosis)", lines=5)
        gr.Button("Analyze").click(run, inputs=inp, outputs=[result, overlay])
        gr.Markdown(f"**{DISCLAIMER}**")
    return demo


def build_parser():
    p = argparse.ArgumentParser(
        description="Local Gradio demo: P(tumor) and Grad-CAM for an uploaded "
                    "MRI slice. " + DISCLAIMER)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--host", default="127.0.0.1",
                   help="address to bind (default: local machine only)")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true",
                   help="also create a public gradio.live link (off by default)")
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    try:
        tm = load_trained(args.checkpoint)
        demo = build_demo(tm)
    except (ValueError, OSError, RuntimeError, ImportError) as e:
        p.error(str(e))
    print(DISCLAIMER)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
