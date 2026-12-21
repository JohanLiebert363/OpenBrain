"""Reference grayscale for DICOM test files, for the browser parity test
(web/test/dicom.test.mjs). Reads pydicom's bundled test files plus any .dcm
files in --extra, writes <out>/<name>.bin (raw uint8 gray) and refs.json.

    python scripts/web_dicom_refs.py --out D:/OpenBrainData/web_parity/dicom \
        --extra D:/OpenBrainData/dicom_test/pydicom_data
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor.dicom import dicom_to_gray  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", default=None, help="folder with more .dcm files")
    a = ap.parse_args(argv)
    import pydicom.data
    files = sorted(glob.glob(os.path.join(os.path.dirname(pydicom.data.__file__), "test_files", "*.dcm")))
    if a.extra:
        files += sorted(glob.glob(os.path.join(a.extra, "*.dcm")))
    os.makedirs(a.out, exist_ok=True)
    refs = {}
    for f in files:
        name = os.path.basename(f)
        try:
            img, info = dicom_to_gray(f)
        except Exception as e:  # recorded: the JS side should also refuse or differ knowingly
            refs[name] = {"path": f, "error": f"{type(e).__name__}: {e}"[:200]}
            continue
        g = np.asarray(img, dtype=np.uint8)
        g.tofile(os.path.join(a.out, name + ".bin"))
        refs[name] = {"path": f, "w": int(g.shape[1]), "h": int(g.shape[0]),
                      "transfer_syntax": info["transfer_syntax"], "frames": info["frames"],
                      "colour": info["colour"], "window": info["window"]}
    with open(os.path.join(a.out, "refs.json"), "w") as fh:
        json.dump(refs, fh, indent=1)
    ok = sum("error" not in r for r in refs.values())
    print(f"{ok} references, {len(refs) - ok} files pydicom could not read -> {a.out}")


if __name__ == "__main__":
    main()
