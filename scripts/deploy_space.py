"""Assemble the in-browser demo (web/) as a static Hugging Face Space and,
with --repo, upload it. Static Spaces are free; the models run in the
visitor's browser, so no server sees the images.

    python -m brain_tumor.web_export --out web/models    # ONNX models + meta.json
    python scripts/deploy_space.py --dry-run             # assemble only, list the files
    python scripts/deploy_space.py --repo USER/openbrain-demo   # create/update the PUBLIC Space

Needs `hf auth login` (a token with write access) for uploading. Ships
web/{index.html, css, js, samples, models} and deploy/hf_space/README.md;
no training data, no tests.
"""
import argparse
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "web")
WEB_ITEMS = ["index.html", "css", "js", "samples", "models"]
MODEL_FILES = ["classifier.onnx", "subtype.onnx", "seg.onnx", "meta.json"]


def assemble(dst):
    for f in MODEL_FILES:
        if not os.path.exists(os.path.join(WEB, "models", f)):
            raise SystemExit(f"missing web/models/{f}: run python -m brain_tumor.web_export first")
    for item in WEB_ITEMS:
        src = os.path.join(WEB, item)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(dst, item))
        else:
            shutil.copy2(src, os.path.join(dst, item))
    shutil.copy2(os.path.join(ROOT, "deploy", "hf_space", "README.md"), os.path.join(dst, "README.md"))
    return sorted(os.path.relpath(os.path.join(dp, f), dst).replace("\\", "/")
                  for dp, _, fs in os.walk(dst) for f in fs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--repo", help="Space id, e.g. USER/openbrain-demo (created public if new)")
    g.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", help="with --dry-run: assemble here instead of a temp folder")
    a = p.parse_args(argv)
    dst = a.out or tempfile.mkdtemp(prefix="openbrain_space_")
    if os.path.exists(dst) and os.listdir(dst):
        raise SystemExit(f"{dst} is not empty")
    os.makedirs(dst, exist_ok=True)
    files = assemble(dst)
    size = sum(os.path.getsize(os.path.join(dst, f)) for f in files) / 1e6
    print(f"{len(files)} files, {size:.0f} MB in {dst}")
    for f in files:
        print("  ", f)
    if a.dry_run:
        return 0
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.repo, repo_type="space", space_sdk="static", private=False, exist_ok=True)
    api.upload_folder(folder_path=dst, repo_id=a.repo, repo_type="space",
                      commit_message="Deploy OpenBrain in-browser demo")
    print(f"uploaded: https://huggingface.co/spaces/{a.repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
