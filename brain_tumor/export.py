"""Export a trained checkpoint for deployment: TorchScript, ONNX or torch.export.

The exported model takes a normalized float32 tensor of shape (N, 3, 224, 224)
and returns softmax probabilities of shape (N, 2), columns in `class_names`
order. A sidecar JSON `<out>.json` records the preprocessing (resize mode,
normalization mean/std), the decision threshold, the class names and the
disclaimer. Every export is reloaded and compared with the eager model before
it is reported as done.

Formats:
  torchscript  traced TorchScript (always available)
  pt2          torch.export ExportedProgram (always available, torch >= 2.1;
               the forward-compatible replacement for TorchScript)
  onnx         needs the optional packages in requirements-extra.txt
"""
import argparse
import contextlib
import importlib
import json
import os
import warnings

import torch
from torch import nn

from brain_tumor.data import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from brain_tumor.inference import load_trained
from brain_tumor.predict import DISCLAIMER

FORMATS = ("torchscript", "pt2", "onnx")
ATOL = 1e-5
INPUT_NAME = "image"
OUTPUT_NAME = "probs"
EXTRA_HINT = "pip install -r requirements-extra.txt"


class ProbabilityModel(nn.Module):
    """Wrap a classifier so it returns softmax probabilities (N, 2)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.model(x), dim=1)


def sidecar_path(out_path):
    return f"{out_path}.json"


def infer_format(out_path):
    """onnx for *.onnx, pt2 for *.pt2, otherwise torchscript."""
    ext = os.path.splitext(out_path)[1].lower()
    return {".onnx": "onnx", ".pt2": "pt2"}.get(ext, "torchscript")


def _jit():
    """(trace, save, load) for TorchScript.

    Some torch builds (for example on Python 3.14+) no longer expose these as
    torch.jit.trace/save/load but still ship the implementations; the
    round-trip check after export guards against a broken result.
    """
    jit = torch.jit
    if all(hasattr(jit, n) for n in ("trace", "save", "load")):
        return jit.trace, jit.save, jit.load
    from torch.jit._serialization import load, save
    from torch.jit._trace import trace
    return trace, save, load


@contextlib.contextmanager
def _quiet_jit_warnings():
    """Hide torch's "TorchScript is not supported in Python 3.14+" notices;
    every export is round-trip verified instead."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning,
                                message=r".*torch\.jit.*not supported in Python")
        yield


def _installed(name):
    try:
        importlib.import_module(name)
    except ImportError:
        return False
    return True


def _require(*modules):
    missing = [name for name in modules if not _installed(name)]
    if missing:
        raise ImportError(f"ONNX export needs these packages, not installed: "
                          f"{', '.join(missing)}; run `{EXTRA_HINT}`")


def _random_batch(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, IMAGE_SIZE, IMAGE_SIZE, generator=g)


def verify_outputs(reference, candidate, x, atol=ATOL):
    """Compare two models on batch `x`; raise RuntimeError if they differ."""
    with torch.no_grad():
        want = reference(x)
        got = candidate(x)
    if tuple(got.shape) != tuple(want.shape):
        raise RuntimeError(f"exported model output shape {tuple(got.shape)} "
                           f"differs from eager {tuple(want.shape)}")
    diff = float((got - want).abs().max())
    if not diff <= atol:
        raise RuntimeError(f"exported model outputs differ from the eager model "
                           f"(max abs diff {diff:.3g} > {atol:g})")
    return {"passed": True, "max_abs_diff": diff, "batch_size": int(x.shape[0]),
            "atol": atol}


def load_exported(path, fmt):
    """A callable tensor -> tensor for an exported model (for verification)."""
    if fmt == "torchscript":
        _, _, load = _jit()
        with _quiet_jit_warnings():
            return load(path, map_location="cpu").eval()
    if fmt == "pt2":
        return torch.export.load(path).module()
    if fmt == "onnx":
        import onnxruntime as ort  # optional dependency
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name

        def run(x):
            out = sess.run(None, {name: x.detach().cpu().numpy()})[0]
            return torch.from_numpy(out)
        return run
    raise ValueError(f"format must be one of {FORMATS}, got {fmt!r}")


def _export(wrapped, example, out_path, fmt):
    if fmt == "torchscript":
        trace, save, _ = _jit()
        with _quiet_jit_warnings(), torch.no_grad():
            traced = trace(wrapped, example)
            save(traced, out_path)
    elif fmt == "pt2":
        batch = torch.export.Dim("batch", min=1, max=4096)
        program = torch.export.export(wrapped, (example,),
                                      dynamic_shapes={"x": {0: batch}})
        torch.export.save(program, out_path)
    else:  # onnx
        torch.onnx.export(
            wrapped, (example,), out_path,
            input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
            dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}})


def export_checkpoint(checkpoint_path, out_path, fmt=None, verify=True):
    """Export `checkpoint_path` to `out_path` and write `<out_path>.json`.

    `fmt` is one of FORMATS (default: inferred from the extension). The
    export is reloaded and checked against the eager model on a random batch
    (outputs within 1e-5); on a mismatch the files are removed and a
    RuntimeError is raised. ONNX is verified only if onnxruntime is
    installed. Returns the sidecar metadata dict.
    """
    fmt = fmt or infer_format(out_path)
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}, got {fmt!r}")
    if fmt == "onnx":
        _require("onnx", "onnxscript")
    tm = load_trained(checkpoint_path, device="cpu")
    wrapped = ProbabilityModel(tm.model).eval()

    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    _export(wrapped, _random_batch(2, seed=0), out_path, fmt)

    # verify on a different batch size than the export example
    check = _random_batch(3, seed=1)
    try:
        if not verify:
            verification = {"passed": None, "note": "verification skipped"}
        elif fmt == "onnx" and not _installed("onnxruntime"):
            verification = {"passed": None,
                            "note": "onnxruntime not installed; ONNX output not "
                                    f"verified (`{EXTRA_HINT}`)"}
        else:
            verification = verify_outputs(wrapped, load_exported(out_path, fmt), check)
    except Exception:
        if os.path.exists(out_path):
            os.remove(out_path)
        raise

    meta = {
        "format": fmt,
        "file": os.path.basename(out_path),
        "checkpoint": os.path.basename(checkpoint_path),
        "arch": tm.arch,
        "resize": tm.resize,
        "threshold": tm.threshold,
        "class_names": tm.class_names,
        "input_name": INPUT_NAME,
        "input_shape": ["N", 3, IMAGE_SIZE, IMAGE_SIZE],
        "input_dtype": "float32",
        "preprocessing": [
            "load as 8-bit grayscale (16-bit/float images scaled by their maximum)",
            "replicate to 3 channels",
            f"resize to {IMAGE_SIZE}x{IMAGE_SIZE} with mode '{tm.resize}' "
            "(stretch: plain resize; pad: keep aspect ratio, pad with black)",
            "scale to [0, 1], then normalize per channel with mean/std",
        ],
        "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "output": {
            "name": OUTPUT_NAME,
            "shape": ["N", 2],
            "description": "softmax probabilities, columns in class_names order; "
                           "predict class_names[1] when P(class 1) >= threshold",
        },
        "verification": verification,
        "torch_version": torch.__version__,
        "disclaimer": DISCLAIMER,
    }
    with open(sidecar_path(out_path), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Export a checkpoint to TorchScript, torch.export (pt2) or "
                    "ONNX, with a sidecar JSON. " + DISCLAIMER)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--format", choices=FORMATS, default=None,
                   help="default: onnx for .onnx, pt2 for .pt2, else torchscript")
    args = p.parse_args(argv)
    try:
        meta = export_checkpoint(args.checkpoint, args.out, fmt=args.format)
    except (ValueError, OSError, RuntimeError, ImportError) as e:
        p.error(str(e))
    v = meta["verification"]
    status = (f"verified (max abs diff {v['max_abs_diff']:.2g})" if v["passed"]
              else v["note"])
    print(f"exported {meta['format']} model to {args.out} ({status})")
    print(f"metadata: {sidecar_path(args.out)}")
    print(DISCLAIMER)
    return meta


if __name__ == "__main__":
    main()
