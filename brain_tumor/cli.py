"""OpenBrain terminal app: score brain MRI slices with a trained checkpoint.

    python -m brain_tumor                 interactive shell
    python -m brain_tumor scan <path>     score an image or a folder
    python -m brain_tumor models          list checkpoints

Checkpoints trained on brain-cropped images (data_mix_clean) get the same
crop applied automatically (`brain_tumor.standardize`); --crop / --no-crop
override that. Research and education only: not a medical device.
"""
import argparse
import os

import torch
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn
from rich.table import Table
from rich.text import Text

from brain_tumor.data import build_transforms, load_grayscale
from brain_tumor.inference import apply_threshold, load_trained, tumor_probs_batch
from brain_tumor.predict import CSV_COLUMNS, DISCLAIMER, collect_images
from brain_tumor.standardize import standardize_image

DEFAULT_DIR = "checkpoints"
PREFERRED = ("mix_clean", "mix_raw_joint", "mix_full")
SKIP_DIRS = {"node_modules", "__pycache__", "venv", "env", "site-packages"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif", ".webp"}
CLI_CSV_COLUMNS = CSV_COLUMNS[:-1] + ["preprocess", CSV_COLUMNS[-1]]


# --- checkpoints -----------------------------------------------------------

def needs_standardize(ckpt):
    """True when the checkpoint was trained on brain-cropped images: flagged in
    its config, its training images came from a *_clean dataset folder, or
    they carry the '<orig name>.png' double extension of `clean_relpath`."""
    if ckpt.get("config", {}).get("standardized"):
        return True
    items = ckpt.get("train_items", [])[:50]
    if not items:
        return False
    double_ext = 0
    for path, _ in items:
        parts = str(path).replace("\\", "/").split("/")
        if any(p.endswith("_clean") for p in parts[:-1]):
            return True
        stem, ext = os.path.splitext(parts[-1])
        if ext.lower() == ".png" and os.path.splitext(stem)[1].lower() in IMAGE_EXTS:
            double_ext += 1
    return double_ext == len(items)


def _checkpoint_files(ckpt_dir):
    if not os.path.isdir(ckpt_dir):
        return []
    return sorted(f for f in os.listdir(ckpt_dir) if f.endswith(".pt"))


def list_checkpoints(ckpt_dir=DEFAULT_DIR):
    """One dict per *.pt in `ckpt_dir`, sorted by name."""
    infos = []
    for f in _checkpoint_files(ckpt_dir):
        path = os.path.join(ckpt_dir, f)
        info = {"name": f[:-3], "path": path, "size_mb": os.path.getsize(path) / 1e6}
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            cfg = ck.get("config", {})
            info.update(arch=cfg.get("arch", "resnet18"),
                        threshold=float(cfg.get("threshold", 0.5)),
                        best_epoch=ck.get("best_epoch"),
                        best_val_loss=ck.get("best_val_loss"),
                        n_train=len(ck.get("train_items", [])),
                        standardize=needs_standardize(ck), error=None)
        except Exception as exc:  # unreadable checkpoint: still list it
            info.update(arch="?", threshold=None, best_epoch=None, best_val_loss=None,
                        n_train=0, standardize=False, error=str(exc))
        infos.append(info)
    return infos


def resolve_checkpoint(name, ckpt_dir=DEFAULT_DIR):
    """Path for a checkpoint given as a path, a file name or a bare name.
    With no name: the first of PREFERRED present, else the first complete
    checkpoint alphabetically."""
    if name:
        for cand in (name, os.path.join(ckpt_dir, name), os.path.join(ckpt_dir, name + ".pt")):
            if os.path.isfile(cand):
                return cand
        raise FileNotFoundError(f"checkpoint not found: {name} (looked in {ckpt_dir})")
    files = _checkpoint_files(ckpt_dir)
    for pref in PREFERRED:
        if pref + ".pt" in files:
            return os.path.join(ckpt_dir, pref + ".pt")
    complete = [f for f in files if "INCOMPLETE" not in f]
    if not complete:
        raise FileNotFoundError(f"no checkpoints in {ckpt_dir}: train one first")
    return os.path.join(ckpt_dir, complete[0])


# --- scoring ---------------------------------------------------------------

def _load_input(path, standardize):
    """(grayscale PIL image, preprocess label) for one file."""
    if standardize:
        img, info = standardize_image(path)
        return img.convert("L"), ("cropped" if info["status"] == "ok" else "fallback")
    return load_grayscale(path), "raw"


def score_images(tm, paths, standardize, threshold=None, tta=False, on_step=None):
    """One row per path: path, tumor_prob, prediction, threshold, preprocess."""
    threshold = tm.threshold if threshold is None else float(threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    tf = build_transforms(False, resize=tm.resize)
    rows = []
    for path in paths:
        img, prep = _load_input(path, standardize)
        x = tf(img).unsqueeze(0).to(tm.device)
        prob = float(tumor_probs_batch(tm.model, x, tta)[0])
        pred = apply_threshold([prob], threshold)[0]
        rows.append({"path": path, "tumor_prob": prob, "prediction": tm.class_names[pred],
                     "threshold": threshold, "preprocess": prep})
        if on_step:
            on_step()
    return rows


def save_cam(tm, path, out_path, standardize):
    """Save a Grad-CAM overlay (tumor class) of the model's actual input."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from brain_tumor.data import resize_for_display
    from brain_tumor.gradcam import grad_cam

    img, _ = _load_input(path, standardize)
    x = build_transforms(False, resize=tm.resize)(img).to(tm.device)
    cam = grad_cam(tm.model, x, target_class=1)
    prob = float(tumor_probs_batch(tm.model, x.unsqueeze(0))[0])
    base = np.asarray(resize_for_display(img, tm.resize))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    try:
        axes[0].imshow(base, cmap="gray")
        axes[0].set_title("model input")
        axes[1].imshow(base, cmap="gray")
        axes[1].imshow(cam, cmap="jet", alpha=0.4)
        axes[1].set_title(f"Grad-CAM  P(tumor) {prob:.2f}")
        for ax in axes:
            ax.axis("off")
        fig.savefig(out_path, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def write_csv(rows, out_csv):
    import csv
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CLI_CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "tumor_prob": f"{r['tumor_prob']:.6f}", "disclaimer": DISCLAIMER})


# --- rendering -------------------------------------------------------------

def _prob_bar(p, threshold, width=20):
    filled = int(round(p * width))
    style = "bold red" if p >= threshold else ("yellow" if p >= threshold / 2 else "green")
    return Text("█" * filled, style=style) + Text("░" * (width - filled), style="grey37")


def _disclaimer():
    return Panel(Text(DISCLAIMER, justify="center"), border_style="yellow",
                 title="[yellow]Research use only", box=box.ROUNDED)


def _model_line(name, tm, standardize):
    return (f"[bold]model[/] {name}  [dim]({tm.arch}, threshold {tm.threshold:.2f}, "
            f"{tm.device})[/]  brain crop: {'[green]on[/]' if standardize else '[dim]off[/]'}")


def render_rows(console, rows, root=None):
    t = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan", expand=False)
    t.add_column("image", overflow="fold")
    t.add_column("P(tumor)", justify="right")
    t.add_column("", no_wrap=True)
    t.add_column("prediction")
    t.add_column("input", style="dim")
    for r in rows:
        name = os.path.relpath(r["path"], root) if root else os.path.basename(r["path"])
        tumor = r["prediction"] == "tumor"
        t.add_row(name, f"{r['tumor_prob']:.3f}", _prob_bar(r["tumor_prob"], r["threshold"]),
                  Text(r["prediction"], style="bold red" if tumor else "bold green"),
                  r["preprocess"])
    console.print(t)
    n = sum(r["prediction"] == "tumor" for r in rows)
    if len(rows) == 1:
        r = rows[0]
        if n:
            verdict = Text(f" -> TUMOR  (P(tumor) {r['tumor_prob']:.3f}) ", style="bold white on red")
        else:
            verdict = Text(f" -> NO TUMOR  (P(tumor) {r['tumor_prob']:.3f}) ",
                           style="bold black on green")
        console.print(verdict)
    else:
        console.print(Text.assemble((f"{n} flagged as tumor", "bold red"), "   ",
                                    (f"{len(rows) - n} no tumor", "bold green"), "   ",
                                    (f"({len(rows)} images)", "dim")))


def render_models(console, infos):
    t = Table(title="Checkpoints", box=box.ROUNDED, header_style="bold cyan")
    for col, kw in (("name", {}), ("arch", {}), ("best epoch", {"justify": "right"}),
                    ("val loss", {"justify": "right"}), ("threshold", {"justify": "right"}),
                    ("train imgs", {"justify": "right"}), ("brain crop", {}),
                    ("MB", {"justify": "right"})):
        t.add_column(col, **kw)
    for i in infos:
        if i["error"]:
            t.add_row(i["name"], Text("unreadable", style="red"), "", "", "", "", "",
                      f"{i['size_mb']:.0f}")
            continue
        name = Text(i["name"], style="dim" if "INCOMPLETE" in i["name"] else "bold")
        t.add_row(name, i["arch"], str(i["best_epoch"] if i["best_epoch"] is not None else "-"),
                  f"{i['best_val_loss']:.4f}" if i["best_val_loss"] is not None else "-",
                  f"{i['threshold']:.2f}", str(i["n_train"]),
                  "[green]yes[/]" if i["standardize"] else "no", f"{i['size_mb']:.0f}")
    console.print(t if infos else "[yellow]no checkpoints found[/]")


# --- commands --------------------------------------------------------------

class _Session:
    """A loaded model plus how to feed it."""

    def __init__(self, args, console):
        self.args, self.console = args, console
        self.load(args.model)

    def load(self, name):
        path = resolve_checkpoint(name, self.args.dir)
        with self.console.status(f"loading {path} ..."):
            self.tm = load_trained(path, self.args.device)
        self.name = os.path.basename(path)[:-3]
        self.standardize = (self.args.crop if self.args.crop is not None
                            else needs_standardize(self.tm.ckpt))
        self.console.print(_model_line(self.name, self.tm, self.standardize))

    def scan(self, target):
        paths = collect_images(target)
        root = target if os.path.isdir(target) else None
        with Progress(TextColumn("[cyan]scoring"), BarColumn(), MofNCompleteColumn(),
                      TimeRemainingColumn(), console=self.console, transient=True) as prog:
            task = prog.add_task("", total=len(paths))
            rows = score_images(self.tm, paths, self.standardize, self.args.threshold,
                                self.args.tta, on_step=lambda: prog.advance(task))
        render_rows(self.console, rows, root)
        if self.args.cam:
            for p in paths:
                stem = os.path.splitext(os.path.basename(p))[0]
                save_cam(self.tm, p, os.path.join(self.args.cam, stem + "_cam.png"),
                         self.standardize)
            self.console.print(f"Grad-CAM overlays saved to [bold]{self.args.cam}[/]")
        if self.args.csv:
            write_csv(rows, self.args.csv)
            self.console.print(f"results saved to [bold]{self.args.csv}[/]")
        return rows


def find_by_name(name, root="."):
    """Files under `root` named `name` (case-insensitive; without an image
    extension, any image extension matches), sorted;
    hidden folders and virtualenv / cache folders are skipped."""
    target = name.lower()
    # no image extension given: match "<name>.<any image extension>" too
    stem_only = os.path.splitext(target)[1] not in IMAGE_EXTS

    def match(f):
        f = f.lower()
        if f == target:
            return True
        stem, ext = os.path.splitext(f)
        return stem_only and stem == target and ext in IMAGE_EXTS

    hits = []
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS)
        hits.extend(os.path.join(dirpath, f) for f in files if match(f))
    return sorted(hits)


def device_hint(device):
    """A tip when running on a CPU-only torch build (e.g. the system Python
    instead of the project's .venv)."""
    if device.type == "cpu" and torch.version.cuda is None:
        return ("[yellow]running on CPU-only PyTorch.[/] For the GPU, use the project venv: "
                "[bold].venv\\Scripts\\python.exe -m brain_tumor[/] "
                "(or activate it with [bold].venv\\Scripts\\Activate.ps1[/])")
    return ""


def _list_dir(console, path):
    entries = sorted(os.listdir(path), key=str.lower)
    dirs = [e + "/" for e in entries if os.path.isdir(os.path.join(path, e))
            and not e.startswith(".")]
    imgs = [e for e in entries if os.path.splitext(e)[1].lower() in IMAGE_EXTS]
    console.print(f"[dim]{os.path.abspath(path)}[/]")
    for d in dirs:
        console.print(f"  [bold blue]{d}[/]")
    for f in imgs[:40]:
        console.print(f"  {f}")
    if len(imgs) > 40:
        console.print(f"  [dim]... and {len(imgs) - 40} more images[/]")
    if not dirs and not imgs:
        console.print("  [dim](no folders or images)[/]")


SHELL_HELP = """[bold]Type or drag in[/] an image file or a folder to score it
(a bare file name is searched for in the folders below this one).
  [cyan]ls [DIR][/]      list folders and images  [cyan]cd DIR[/] / [cyan]pwd[/]  move around
  [cyan]:model NAME[/]   switch checkpoint      [cyan]:models[/]  list checkpoints
  [cyan]:crop on|off[/]  brain cropping         [cyan]:tta on|off[/]  flip averaging
  [cyan]help[/]          this help              [cyan]quit[/] / [cyan]q[/]  leave"""


def clean_user_path(raw):
    """Strip whitespace, quotes and PowerShell's drag-and-drop '& ' prefix."""
    s = raw.strip()
    if s.startswith("& "):
        s = s[2:].strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        s = s[1:-1]
    return s


def run_shell(args, console, read):
    console.print(Panel.fit("[bold magenta]OpenBrain[/]  brain MRI tumor classifier",
                            border_style="magenta"))
    console.print(_disclaimer())
    # absolute, so `cd` in the shell does not break :model or the outputs
    args.dir = os.path.abspath(args.dir)
    for attr in ("csv", "cam"):
        if getattr(args, attr):
            setattr(args, attr, os.path.abspath(getattr(args, attr)))
    session = _Session(args, console)
    hint = device_hint(session.tm.device)
    if hint:
        console.print(hint)
    console.print(SHELL_HELP)
    matches = []
    while True:
        try:
            line = clean_user_path(read("\n[bold magenta]openbrain>[/] "))
        except (EOFError, KeyboardInterrupt):
            console.print("\nbye")
            return 0
        if not line:
            continue
        low = line.lower()
        if low in ("q", "quit", "exit"):
            console.print("bye (quit)")
            return 0
        if low in ("help", "?", ":help"):
            console.print(SHELL_HELP)
            continue
        try:
            if low == ":models":
                render_models(console, list_checkpoints(args.dir))
            elif low.startswith(":model "):
                session.load(line.split(None, 1)[1])
            elif low.startswith(":crop "):
                session.standardize = low.split()[1] == "on"
                console.print(_model_line(session.name, session.tm, session.standardize))
            elif low.startswith(":tta "):
                args.tta = low.split()[1] == "on"
                console.print(f"tta: {'on' if args.tta else 'off'}")
            elif low in ("ls", "dir") or low.startswith(("ls ", "dir ")):
                parts = line.split(None, 1)
                _list_dir(console, clean_user_path(parts[1]) if len(parts) > 1 else ".")
            elif low == "pwd":
                console.print(os.getcwd())
            elif low == "cd" or low.startswith("cd "):
                dest = clean_user_path(line[2:]) or os.path.expanduser("~")
                if not os.path.isdir(dest):
                    console.print(f"[red]error:[/] not a folder: {dest}")
                else:
                    os.chdir(dest)
                    console.print(f"[dim]{os.getcwd()}[/]")
            elif low.startswith(":"):
                console.print(f"[red]unknown command[/] {line}; type help")
            elif line.isdigit() and matches and 1 <= int(line) <= len(matches):
                session.scan(matches[int(line) - 1])
            elif not os.path.exists(line) and os.path.basename(line) == line:
                found = find_by_name(line)
                if len(found) == 1:
                    console.print(f"[dim]found {found[0]}[/]")
                    session.scan(found[0])
                elif found:
                    matches = found
                    console.print(f"{len(found)} files named {line}; type a number:")
                    for i, f in enumerate(found, 1):
                        console.print(f"  [cyan]{i}[/]  {f}")
                else:
                    console.print(f"[red]error:[/] input not found: {line} "
                                  "(not in any folder below this one; try ls)")
            else:
                session.scan(line)
        except (ValueError, OSError, RuntimeError) as exc:
            console.print(f"[red]error:[/] {exc}")


def _parser():
    p = argparse.ArgumentParser(prog="openbrain", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")

    def common(sp):
        sp.add_argument("--model", "-m", default=None,
                        help="checkpoint name or path (default: mix_clean if present)")
        sp.add_argument("--dir", default=DEFAULT_DIR, help="checkpoint folder")
        sp.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
        sp.add_argument("--threshold", type=float, default=None,
                        help="decision threshold on P(tumor) (default: the checkpoint's)")
        sp.add_argument("--tta", action="store_true", help="average with the flipped image")
        crop = sp.add_mutually_exclusive_group()
        crop.add_argument("--crop", dest="crop", action="store_true", default=None,
                          help="force brain cropping")
        crop.add_argument("--no-crop", dest="crop", action="store_false",
                          help="never crop (raw images)")
        sp.add_argument("--csv", default=None, help="also save results to this CSV")
        sp.add_argument("--cam", default=None, help="save Grad-CAM overlays to this folder")

    scan = sub.add_parser("scan", help="score an image file or a folder")
    scan.add_argument("input")
    common(scan)
    common(sub.add_parser("shell", help="interactive mode (the default)"))
    models = sub.add_parser("models", help="list checkpoints")
    models.add_argument("--dir", default=DEFAULT_DIR)
    return p


def main(argv=None, console=None, read=None):
    console = console or Console()
    args = _parser().parse_args(argv)
    if args.cmd is None:
        args = _parser().parse_args(["shell"])
    if args.cmd == "models":
        render_models(console, list_checkpoints(args.dir))
        return 0
    if args.cmd == "shell":
        return run_shell(args, console, read or console.input)
    console.print(_disclaimer())
    try:
        _Session(args, console).scan(args.input)
    except (ValueError, OSError, RuntimeError) as exc:
        console.print(f"[red]error:[/] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
