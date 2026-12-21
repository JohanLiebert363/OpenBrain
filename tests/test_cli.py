import csv
import io
import os

import pytest
import torch
from rich.console import Console

from brain_tumor import cli
from brain_tumor.inference import load_trained
from brain_tumor.model import build_model
from brain_tumor.predict import DISCLAIMER
from tests.conftest import make_image


def _save_ckpt(path, train_paths=(), config=None):
    torch.manual_seed(0)
    model = build_model(pretrained=False)
    torch.save({"model_state": model.state_dict(), "class_names": ["no_tumor", "tumor"],
                "train_items": [(p, 0) for p in train_paths], "test_items": [],
                "config": config or {"arch": "resnet18", "threshold": 0.5},
                "best_epoch": 3, "best_val_loss": 0.1234}, path)
    return str(path)


@pytest.fixture
def ckpt_dir(tmp_path):
    d = tmp_path / "checkpoints"
    d.mkdir()
    _save_ckpt(d / "raw.pt", train_paths=["data_mix/tumor/br35h/a.jpg"])
    _save_ckpt(d / "clean.pt", train_paths=["data_mix_clean/tumor/br35h/a.jpg.png"])
    return d


@pytest.fixture
def scans(tmp_path):
    d = tmp_path / "scans"
    d.mkdir()
    for i in range(3):
        make_image(i, size=(120, 100)).save(d / f"s{i}.png")
    return d


def _console():
    return Console(file=io.StringIO(), width=140, force_terminal=False, color_system=None)


def _out(console):
    return console.file.getvalue()


# --- model discovery -------------------------------------------------------

def test_list_checkpoints_sorted_and_described(ckpt_dir):
    infos = cli.list_checkpoints(str(ckpt_dir))
    assert [i["name"] for i in infos] == ["clean", "raw"]
    clean = infos[0]
    assert clean["arch"] == "resnet18"
    assert clean["threshold"] == 0.5
    assert clean["best_epoch"] == 3
    assert clean["standardize"] is True
    assert infos[1]["standardize"] is False


def test_list_checkpoints_missing_dir(tmp_path):
    assert cli.list_checkpoints(str(tmp_path / "nope")) == []


def test_resolve_checkpoint_by_name_path_and_default(ckpt_dir):
    assert cli.resolve_checkpoint("raw", str(ckpt_dir)).endswith("raw.pt")
    assert cli.resolve_checkpoint("raw.pt", str(ckpt_dir)).endswith("raw.pt")
    full = str(ckpt_dir / "clean.pt")
    assert cli.resolve_checkpoint(full, str(ckpt_dir)) == full
    # no preferred model present -> first one alphabetically
    assert cli.resolve_checkpoint(None, str(ckpt_dir)).endswith("clean.pt")
    with pytest.raises(FileNotFoundError):
        cli.resolve_checkpoint("missing", str(ckpt_dir))


def test_resolve_default_prefers_mix_clean(ckpt_dir):
    _save_ckpt(ckpt_dir / "mix_clean.pt")
    assert cli.resolve_checkpoint(None, str(ckpt_dir)).endswith("mix_clean.pt")


def test_resolve_default_skips_incomplete(tmp_path):
    d = tmp_path / "c"
    d.mkdir()
    _save_ckpt(d / "a_INCOMPLETE_killed.pt")
    _save_ckpt(d / "b.pt")
    assert cli.resolve_checkpoint(None, str(d)).endswith("b.pt")


def test_resolve_default_with_no_checkpoints(tmp_path):
    with pytest.raises(FileNotFoundError):
        cli.resolve_checkpoint(None, str(tmp_path))


def test_needs_standardize(ckpt_dir):
    assert cli.needs_standardize(torch.load(ckpt_dir / "clean.pt", weights_only=False))
    assert not cli.needs_standardize(torch.load(ckpt_dir / "raw.pt", weights_only=False))
    assert cli.needs_standardize({"config": {"standardized": True}})


def test_needs_standardize_relative_clean_names():
    # real mix_clean.pt stores paths relative to data_mix_clean, named <orig>.png
    ck = {"train_items": [("no_tumor/br35h/tr_Tr-no_0085.jpg.png", 0),
                          ("tumor/kaggle253/Y1.JPG.png", 1)]}
    assert cli.needs_standardize(ck)
    assert not cli.needs_standardize({"train_items": [("tumor/a.png", 1), ("tumor/b.jpg", 1)]})


# --- scoring ---------------------------------------------------------------

def test_score_images_raw_matches_predict(ckpt_dir, scans):
    from brain_tumor.predict import predict_paths
    tm = load_trained(str(ckpt_dir / "raw.pt"), "cpu")
    paths = sorted(str(p) for p in scans.iterdir())
    rows = cli.score_images(tm, paths, standardize=False)
    ref = predict_paths(tm, paths)
    assert [r["path"] for r in rows] == paths
    for r, e in zip(rows, ref):
        assert r["tumor_prob"] == pytest.approx(e["tumor_prob"], abs=1e-5)
        assert r["prediction"] == e["prediction"]
        assert r["preprocess"] == "raw"


def test_score_images_standardized_uses_crop(ckpt_dir, scans, monkeypatch):
    tm = load_trained(str(ckpt_dir / "clean.pt"), "cpu")
    import brain_tumor.analyzer as A
    calls = []
    real = A.standardize_gray

    def spy(gray, *a, **k):
        calls.append(gray.size)
        return real(gray, *a, **k)

    monkeypatch.setattr(A, "standardize_gray", spy)
    paths = sorted(str(p) for p in scans.iterdir())
    rows = cli.score_images(tm, paths, standardize=True)
    assert len(calls) == len(paths)
    assert all(r["preprocess"] in ("cropped", "fallback") for r in rows)
    assert all(0.0 <= r["tumor_prob"] <= 1.0 for r in rows)


def test_score_images_threshold_override(ckpt_dir, scans):
    tm = load_trained(str(ckpt_dir / "raw.pt"), "cpu")
    paths = sorted(str(p) for p in scans.iterdir())
    assert all(r["prediction"] == "tumor"
               for r in cli.score_images(tm, paths, standardize=False, threshold=0.0))
    for r in cli.score_images(tm, paths, standardize=False, threshold=0.3):
        assert r["threshold"] == 0.3
        assert r["prediction"] == ("tumor" if r["tumor_prob"] >= 0.3 else "no_tumor")
    with pytest.raises(ValueError):
        cli.score_images(tm, paths, standardize=False, threshold=1.5)


def test_score_images_reports_progress(ckpt_dir, scans):
    tm = load_trained(str(ckpt_dir / "raw.pt"), "cpu")
    paths = sorted(str(p) for p in scans.iterdir())
    ticks = []
    cli.score_images(tm, paths, standardize=False, on_step=lambda: ticks.append(1))
    assert len(ticks) == len(paths)


def test_save_cam_writes_png(ckpt_dir, scans, tmp_path):
    tm = load_trained(str(ckpt_dir / "raw.pt"), "cpu")
    path = str(scans / "s0.png")
    out = tmp_path / "cams" / "s0_cam.png"
    cli.save_cam(tm, path, str(out), standardize=True)
    assert out.exists() and out.stat().st_size > 0


# --- commands --------------------------------------------------------------

def test_cmd_models_table(ckpt_dir):
    con = _console()
    assert cli.main(["models", "--dir", str(ckpt_dir)], console=con) == 0
    out = _out(con)
    assert "clean" in out and "raw" in out and "resnet18" in out


def test_cmd_scan_folder_table_csv_and_disclaimer(ckpt_dir, scans, tmp_path):
    con = _console()
    out_csv = tmp_path / "res.csv"
    code = cli.main(["scan", str(scans), "--model", "raw", "--dir", str(ckpt_dir),
                     "--device", "cpu", "--csv", str(out_csv)], console=con)
    assert code == 0
    out = _out(con)
    assert "s0.png" in out and "s2.png" in out
    assert "Not a medical device" in out
    assert "3 images" in out
    with open(out_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert rows[0]["disclaimer"] == DISCLAIMER
    assert rows[0]["preprocess"] == "raw"


def test_cmd_scan_auto_standardizes_clean_model(ckpt_dir, scans):
    con = _console()
    cli.main(["scan", str(scans / "s0.png"), "--model", "clean", "--dir", str(ckpt_dir),
              "--device", "cpu"], console=con)
    out = _out(con)
    assert "brain crop: on" in out


def test_cmd_scan_raw_flag_overrides(ckpt_dir, scans):
    con = _console()
    cli.main(["scan", str(scans / "s0.png"), "--model", "clean", "--dir", str(ckpt_dir),
              "--device", "cpu", "--no-crop"], console=con)
    assert "brain crop: off" in _out(con)


def test_cmd_scan_cam_dir(ckpt_dir, scans, tmp_path):
    con = _console()
    cam_dir = tmp_path / "cams"
    cli.main(["scan", str(scans), "--model", "raw", "--dir", str(ckpt_dir),
              "--device", "cpu", "--cam", str(cam_dir)], console=con)
    assert sorted(os.listdir(cam_dir)) == ["s0_cam.png", "s1_cam.png", "s2_cam.png"]


def test_cmd_scan_missing_input_is_error(ckpt_dir, tmp_path):
    con = _console()
    code = cli.main(["scan", str(tmp_path / "nope"), "--model", "raw",
                     "--dir", str(ckpt_dir), "--device", "cpu"], console=con)
    assert code == 1
    assert "not found" in _out(con)


def test_cmd_scan_missing_model_is_error(ckpt_dir, scans):
    con = _console()
    code = cli.main(["scan", str(scans), "--model", "zzz", "--dir", str(ckpt_dir)],
                    console=con)
    assert code == 1
    assert "zzz" in _out(con)


# --- interactive shell -----------------------------------------------------

def test_clean_user_path_strips_quotes_and_drag_drop():
    assert cli.clean_user_path('  "C:\\a b\\x.png"  ') == "C:\\a b\\x.png"
    assert cli.clean_user_path("'/tmp/x.png'") == "/tmp/x.png"
    assert cli.clean_user_path("& 'C:\\x.png'") == "C:\\x.png"  # PowerShell drag-drop
    assert cli.clean_user_path("") == ""


def test_shell_scans_then_quits(ckpt_dir, scans):
    con = _console()
    answers = iter([str(scans / "s1.png"), str(scans / "missing.png"), "help", "quit"])
    code = cli.main(["shell", "--model", "raw", "--dir", str(ckpt_dir), "--device", "cpu"],
                    console=con, read=lambda prompt: next(answers))
    assert code == 0
    out = _out(con)
    assert "s1.png" in out
    assert "not found" in out
    assert "quit" in out.lower()


def test_shell_switches_model(ckpt_dir, scans):
    con = _console()
    answers = iter([":model clean", str(scans / "s1.png"), "q"])
    cli.main(["shell", "--model", "raw", "--dir", str(ckpt_dir), "--device", "cpu"],
             console=con, read=lambda prompt: next(answers))
    out = _out(con)
    assert "clean" in out
    assert "brain crop: on" in out


def test_shell_ends_on_eof(ckpt_dir):
    con = _console()

    def eof(prompt):
        raise EOFError

    assert cli.main(["shell", "--model", "raw", "--dir", str(ckpt_dir), "--device", "cpu"],
                    console=con, read=eof) == 0


def test_no_args_starts_shell(ckpt_dir, monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "run_shell", lambda args, console, read: seen.setdefault("ok", 0))
    assert cli.main([], console=_console()) == 0
    assert "ok" in seen


# --- shell conveniences ----------------------------------------------------

def test_find_by_name_searches_subfolders(tmp_path):
    (tmp_path / "data" / "x").mkdir(parents=True)
    (tmp_path / "data" / "y").mkdir(parents=True)
    make_image(0).save(tmp_path / "data" / "x" / "scan.jpg")
    make_image(1).save(tmp_path / "data" / "y" / "other.jpg")
    found = cli.find_by_name("scan.jpg", str(tmp_path))
    assert [os.path.relpath(p, tmp_path).replace("\\", "/") for p in found] == ["data/x/scan.jpg"]
    assert cli.find_by_name("SCAN.JPG", str(tmp_path)) == found  # case-insensitive
    assert cli.find_by_name("nope.jpg", str(tmp_path)) == []


def test_find_by_name_skips_hidden_and_venv(tmp_path):
    for d in (".git", ".venv", "node_modules"):
        (tmp_path / d).mkdir()
        make_image(0).save(tmp_path / d / "scan.jpg")
    assert cli.find_by_name("scan.jpg", str(tmp_path)) == []


def _shell(ckpt_dir, answers, cwd):
    con = _console()
    it = iter(answers)
    old = os.getcwd()
    os.chdir(cwd)
    try:
        cli.main(["shell", "--model", "raw", "--dir", str(ckpt_dir), "--device", "cpu"],
                 console=con, read=lambda prompt: next(it))
    finally:
        os.chdir(old)
    return _out(con)


def test_shell_bare_filename_found_elsewhere(ckpt_dir, scans, tmp_path):
    out = _shell(ckpt_dir, ["s1.png", "q"], tmp_path)
    assert "found" in out and "s1.png" in out
    assert "TUMOR" in out


def test_shell_ambiguous_filename_lists_matches(ckpt_dir, scans, tmp_path):
    (tmp_path / "more").mkdir()
    make_image(9).save(tmp_path / "more" / "s1.png")
    out = _shell(ckpt_dir, ["s1.png", "q"], tmp_path)
    assert "2 files named" in out
    assert "TUMOR" not in out


def test_shell_ls_and_cd(ckpt_dir, scans, tmp_path):
    out = _shell(ckpt_dir, ["ls", "cd scans", "pwd", "ls", "q"], tmp_path)
    assert "scans/" in out          # folder listed from tmp_path
    assert "s0.png" in out          # files listed after cd
    assert str(scans) in out        # pwd


def test_shell_cd_missing_dir(ckpt_dir, tmp_path):
    out = _shell(ckpt_dir, ["cd nowhere", "q"], tmp_path)
    assert "not a folder" in out


def test_cpu_hint_when_torch_has_no_cuda(monkeypatch):
    monkeypatch.setattr(cli.torch.version, "cuda", None)
    assert "CPU-only" in cli.device_hint(torch.device("cpu"))
    assert cli.device_hint(torch.device("cuda")) == ""


def test_shell_pick_ambiguous_match_by_number(ckpt_dir, scans, tmp_path):
    (tmp_path / "more").mkdir()
    make_image(9).save(tmp_path / "more" / "s1.png")
    out = _shell(ckpt_dir, ["s1.png", "2", "q"], tmp_path)
    assert "TUMOR" in out


# --- clearer verdicts and extension-less names -----------------------------

def _rows(*probs):
    return [{"path": f"img{i}.png", "tumor_prob": p, "threshold": 0.5,
             "prediction": "tumor" if p >= 0.5 else "no_tumor", "preprocess": "raw"}
            for i, p in enumerate(probs)]


def test_verdict_single_image_no_tumor():
    con = _console()
    cli.render_rows(con, _rows(0.01))
    out = _out(con)
    assert "NO TUMOR" in out
    assert "predicted" not in out


def test_verdict_single_image_tumor():
    con = _console()
    cli.render_rows(con, _rows(0.97))
    out = _out(con)
    assert "TUMOR" in out and "NO TUMOR" not in out


def test_verdict_many_images_counts():
    con = _console()
    cli.render_rows(con, _rows(0.9, 0.1, 0.2))
    out = _out(con)
    assert "1 flagged as tumor" in out
    assert "2 no tumor" in out
    assert "3 images" in out


def test_find_by_name_without_extension(tmp_path):
    (tmp_path / "d").mkdir()
    make_image(0).save(tmp_path / "d" / "te_Te-gl_0010.jpg")
    make_image(1).save(tmp_path / "d" / "te_Te-gl_00100.jpg")
    found = cli.find_by_name("te_Te-gl_0010", str(tmp_path))
    assert [os.path.basename(p) for p in found] == ["te_Te-gl_0010.jpg"]
    assert cli.find_by_name("TE_TE-GL_0010", str(tmp_path)) == found


def test_find_by_name_without_extension_ignores_non_images(tmp_path):
    (tmp_path / "notes.txt").write_text("x")
    assert cli.find_by_name("notes", str(tmp_path)) == []


# --- trust verdicts, tumor type and :cam -----------------------------------

def _vrow(verdict, prob=0.5, subtype=None):
    return {"path": "x.png", "tumor_prob": prob, "threshold": 0.5, "preprocess": "cropped",
            "prediction": "tumor" if prob >= 0.5 else "no_tumor", "verdict": verdict,
            "subtype": subtype, "subtype_prob": 0.93 if subtype else None}


def test_render_unsure_and_not_mri():
    con = _console()
    cli.render_rows(con, [_vrow("unsure", 0.6)])
    assert "UNSURE" in _out(con)
    con = _console()
    cli.render_rows(con, [_vrow("not_mri", 0.99)])
    assert "NOT A BRAIN MRI" in _out(con)


def test_render_subtype():
    con = _console()
    cli.render_rows(con, [_vrow("tumor", 0.99, "meningioma")])
    out = _out(con)
    assert "meningioma" in out and "0.93" in out


def test_render_many_counts_unsure_and_not_mri():
    con = _console()
    cli.render_rows(con, [_vrow("tumor", 0.9), _vrow("unsure", 0.5), _vrow("not_mri", 0.1),
                          _vrow("no_tumor", 0.01)])
    out = _out(con)
    assert "1 flagged as tumor" in out and "1 no tumor" in out
    assert "1 unsure" in out and "1 not a brain MRI" in out


def test_scan_uses_trust_sidecar(ckpt_dir, scans):
    import numpy as np
    from brain_tumor import trust
    det = trust.OODDetector(np.zeros((2, 512)), np.eye(512), 0.0)  # flag everything
    trust.save_trust(trust.Trust(1.0, det, {}), str(ckpt_dir / "raw.pt"))
    con = _console()
    cli.main(["scan", str(scans / "s0.png"), "--model", "raw", "--dir", str(ckpt_dir),
              "--device", "cpu"], console=con)
    out = _out(con)
    assert "NOT A BRAIN MRI" in out
    assert "calibrated" in out


def test_shell_cam_opens_overlay(ckpt_dir, scans, tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(cli, "open_file", opened.append)
    out = _shell(ckpt_dir, [":cam", str(scans / "s1.png"), ":cam", "q"], tmp_path)
    assert "scan an image first" in out
    assert len(opened) == 1 and opened[0].endswith("s1_cam.png")
    assert os.path.exists(opened[0])


def test_render_outline_area():
    con = _console()
    row = {**_vrow("tumor", 0.99, "glioma"), "tumor_area_pct": 2.345}
    cli.render_rows(con, [row])
    assert "outline 2.3% of image" in _out(con)


def test_csv_has_outline_area_not_mask(tmp_path):
    import csv as _csv
    import numpy as np
    row = {**_vrow("tumor", 0.99), "tumor_area_pct": 1.5,
           "tumor_mask": np.ones((4, 4), bool)}
    out = tmp_path / "r.csv"
    cli.write_csv([row], str(out))
    rec = next(_csv.DictReader(open(out)))
    assert rec["tumor_area_pct"] == "1.5" and "tumor_mask" not in rec


def test_save_cam_with_outline_panel(ckpt_dir, scans, tmp_path):
    import numpy as np
    tm = load_trained(str(ckpt_dir / "raw.pt"), "cpu")
    path = str(scans / "s0.png")
    out = tmp_path / "c.png"
    from brain_tumor.data import load_grayscale
    w, h = load_grayscale(path).size
    mask = np.zeros((h, w), bool)
    mask[h // 3:h // 2, w // 3:w // 2] = True
    cli.save_cam(tm, path, str(out), standardize=False, mask=mask)
    assert out.exists() and out.stat().st_size > 0


def test_find_by_name_matches_dicom(tmp_path):
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "slice_12.dcm").write_bytes(b"\0" * 128 + b"DICM")
    found = cli.find_by_name("slice_12", str(tmp_path))
    assert [os.path.basename(p) for p in found] == ["slice_12.dcm"]
