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
from brain_tumor import trust as T
from brain_tumor.analyzer import Analyzer
from brain_tumor.inference import needs_standardize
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


def _draw_outline(gray, mask):
    """Original grayscale image as RGB with the mask's border in red."""
    from scipy.ndimage import binary_dilation, binary_erosion
    rgb = np.asarray(gray.convert("RGB")).copy()
    edge = mask & ~binary_erosion(mask, iterations=1, border_value=0)
    edge = binary_dilation(edge, iterations=max(1, min(mask.shape) // 256))
    rgb[edge] = (255, 40, 40)
    return rgb


def analyze(model, pil_image):
    """Verdict, P(tumor) and a Grad-CAM overlay for one image.

    `model` is an analyzer.Analyzer (brain crop, calibration, "not a brain
    MRI" check and tumor type, as in the terminal app) or a plain
    inference.TrainedModel (then cropped only if its checkpoint was trained
    on cropped images). `pil_image` is a PIL image of any mode or an array.
    Returns the Analyzer result plus "prob" (= tumor_prob), "label" (the
    thresholded class), "overlay": uint8 (224, 224, 3), the image the
    model sees with the tumor-class heatmap blended on top, and "outline":
    the original image with the outline model's tumor border in red (None
    unless the verdict is tumor and an outline model is loaded).
    """
    if pil_image is None:
        raise ValueError("no image given; upload an MRI slice")
    if isinstance(pil_image, np.ndarray):
        pil_image = Image.fromarray(pil_image)
    an = model if isinstance(model, Analyzer) else Analyzer(model, needs_standardize(model.ckpt))
    tm = an.tm
    gray = _to_grayscale(pil_image)
    r = an.analyze_gray(gray, colour=T.colour_fraction(pil_image))
    img, _ = an.prepare(gray)
    tensor = build_transforms(False, resize=tm.resize)(img).to(tm.device)
    cam = grad_cam(tm.model, tensor, target_class=1)
    overlay = _colorize(resize_for_display(img, tm.resize), cam)
    outline = _draw_outline(gray, r["tumor_mask"]) if r["tumor_mask"] is not None else None
    return {**r, "prob": r["tumor_prob"], "label": r["prediction"], "overlay": overlay,
            "outline": outline}


VERDICT_TEXT = {"tumor": "TUMOR", "no_tumor": "NO TUMOR", "unsure": "UNSURE",
                "not_mri": "NOT A BRAIN MRI? (unlike the training images)"}


def _import_gradio():
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(f"the web demo needs gradio, which is not installed; "
                          f"run `{EXTRA_HINT}`") from exc
    return gr


def build_demo(model):
    """The gradio Blocks app for an Analyzer or TrainedModel (imports gradio lazily)."""
    gr = _import_gradio()
    an = model if isinstance(model, Analyzer) else Analyzer(model, needs_standardize(model.ckpt))
    tm = an.tm

    def run(image):
        if image is None:
            raise gr.Error("Upload an MRI slice first.")
        try:
            r = analyze(an, image)
        except (ValueError, OSError) as e:
            raise gr.Error(str(e))
        lines = [f"Verdict: {VERDICT_TEXT[r['verdict']]}",
                 f"P({tm.class_names[1]}) = {r['prob']:.3f}"
                 + (" (calibrated)" if an.trust else "")
                 + f", threshold {r['threshold']:.3f}"]
        if r["subtype"]:
            lines.append(f"Likely tumor type: {r['subtype']} ({r['subtype_prob']:.2f})")
        if r["tumor_area_pct"] is not None:
            lines.append(f"Tumor outline: {r['tumor_area_pct']:.1f}% of the image "
                         "(an estimate, not a measurement)")
        lines.append(f"Input: {r['preprocess']}")
        summary = "\n".join(lines) + f"\n\n{DISCLAIMER}"
        return summary, r["overlay"], r["outline"]

    with gr.Blocks(title="Brain MRI tumor classifier (research demo)") as demo:
        gr.Markdown(f"# Brain MRI tumor classifier: research demo\n\n"
                    f"> **{DISCLAIMER}**\n\n"
                    f"Model: {tm.arch}, resize `{tm.resize}`, decision threshold "
                    f"{tm.threshold:.3f}, brain crop {'on' if an.standardize else 'off'}. The heatmap shows where the model looked, "
                    f"not proof that it looked at the right thing.")
        with gr.Row():
            inp = gr.Image(type="pil", label="MRI slice")
            overlay = gr.Image(type="numpy", label="Grad-CAM (tumor class)")
            outline = gr.Image(type="numpy", label="Tumor outline (when TUMOR)")
        result = gr.Textbox(label="Result (not a diagnosis)", lines=6)
        gr.Button("Analyze").click(run, inputs=inp, outputs=[result, overlay, outline])
        gr.Markdown(f"**{DISCLAIMER}**")
    return demo


def build_parser():
    p = argparse.ArgumentParser(
        description="Local Gradio demo: P(tumor) and Grad-CAM for an uploaded "
                    "MRI slice. " + DISCLAIMER)
    p.add_argument("--checkpoint", default=None,
                   help="default: checkpoints/mix_clean.pt if present")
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
        from brain_tumor.cli import resolve_checkpoint
        demo = build_demo(Analyzer.from_checkpoint(resolve_checkpoint(args.checkpoint)))
    except (ValueError, OSError, RuntimeError, ImportError) as e:
        p.error(str(e))
    print(DISCLAIMER)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
