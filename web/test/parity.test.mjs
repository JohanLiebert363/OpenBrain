// Parity of the browser pipeline with the Python app.
//   references: python scripts/web_parity_refs.py --out D:/OpenBrainData/web_parity
//   models:     python -m brain_tumor.web_export --out web/models
// Skipped when either is missing. Writes node_report.json next to the references.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as P from "../js/pipeline.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const MODELS = path.join(HERE, "..", "models");
const REFS = process.env.OPENBRAIN_PARITY_DIR || "D:/OpenBrainData/web_parity";
const ORT_DIR = process.env.ORT_NODE_DIR || "D:/OpenBrainData/web_test_env/node_modules/onnxruntime-node";

test("python round is half-to-even", () => {
  assert.deepEqual([0.5, 1.5, 2.5, 3.5, 2.4, 2.6].map(P.pyRound), [0, 2, 2, 4, 2, 3]);
});

test("rgbaToGray matches Pillow for opaque and gray pixels", () => {
  const rgba = new Uint8Array([10, 10, 10, 255, 255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255]);
  assert.deepEqual(Array.from(P.rgbaToGray(rgba, 4, 1).data), [10, 76, 150, 29]);
});

test("colour fraction", () => {
  const n = 100, rgba = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) rgba.set(i < 25 ? [200, 40, 40, 255] : [90, 92, 90, 255], i * 4);
  assert.equal(P.colourFraction(rgba, 10, 10), 0.25);
});

const have = fs.existsSync(path.join(REFS, "refs.json")) && fs.existsSync(path.join(MODELS, "meta.json"))
  && fs.existsSync(ORT_DIR);

test("browser pipeline reproduces the Python app", { skip: !have && "references, models or onnxruntime-node missing", timeout: 3_600_000 }, async () => {
  const ort = createRequire(import.meta.url)(ORT_DIR);
  const meta = JSON.parse(fs.readFileSync(path.join(MODELS, "meta.json"), "utf8"));
  const sessions = {};
  for (const k of ["classifier", "subtype", "seg"]) sessions[k] = await ort.InferenceSession.create(path.join(MODELS, `${k}.onnx`));
  const refs = JSON.parse(fs.readFileSync(path.join(REFS, "refs.json"), "utf8"));
  const rows = [];
  for (const r of refs) {
    const img = { w: r.w, h: r.h, data: new Uint8Array(fs.readFileSync(path.join(REFS, `${r.i}.gray`))) };
    const t0 = performance.now();
    const crop = P.standardizeGray(img, 224);
    const refCrop = fs.readFileSync(path.join(REFS, `${r.i}.crop`));
    let diffPx = 0, maxPx = 0;
    for (let i = 0; i < refCrop.length; i++) {
      const d = Math.abs(refCrop[i] - crop.img.data[i]);
      if (d) diffPx++;
      maxPx = Math.max(maxPx, d);
    }
    const res = await P.analyze(ort, sessions, meta, img, 0);
    const ms = performance.now() - t0;
    const refCam = new Float32Array(fs.readFileSync(path.join(REFS, `${r.i}.cam`)).buffer.slice(0));
    let camMax = 0;
    for (let i = 0; i < refCam.length; i++) camMax = Math.max(camMax, Math.abs(refCam[i] - res.cam[i]));
    let dice = null;
    if (r.tumor_area_pct !== null && res.tumor_mask) {
      const ref = fs.readFileSync(path.join(REFS, `${r.i}.mask`));
      let a = 0, b = 0, both = 0;
      for (let i = 0; i < ref.length; i++) { a += ref[i]; b += res.tumor_mask[i]; both += ref[i] && res.tumor_mask[i] ? 1 : 0; }
      dice = a + b === 0 ? 1 : (2 * both) / (a + b);
    }
    rows.push({
      i: r.i, group: r.group, w: r.w, h: r.h, ms: Math.round(ms),
      status_ok: crop.status === r.crop_status, bbox_ok: JSON.stringify(crop.bbox) === JSON.stringify(r.bbox),
      crop_diff_px: diffPx, crop_max_diff: maxPx,
      d_raw: Math.abs(res.raw_prob - r.raw_prob), d_cal: Math.abs(res.tumor_prob - r.tumor_prob),
      d_ood_rel: Math.abs(res.ood_distance - r.ood_distance) / Math.max(1e-9, r.ood_distance),
      verdict_ok: res.verdict === r.verdict, verdict: r.verdict, verdict_js: res.verdict,
      subtype_ok: res.subtype === r.subtype, cam_max: camMax, dice,
      d_area: r.tumor_area_pct === null || res.tumor_area_pct === null ? null : Math.abs(res.tumor_area_pct - r.tumor_area_pct),
    });
  }
  const n = rows.length, max = (k) => Math.max(...rows.map((x) => x[k] ?? 0));
  const summary = {
    images: n,
    status_identical: rows.filter((x) => x.status_ok).length,
    bbox_identical: rows.filter((x) => x.bbox_ok).length,
    crop_pixel_identical: rows.filter((x) => x.crop_diff_px === 0).length,
    crop_max_pixel_diff: max("crop_max_diff"),
    max_d_raw_prob: max("d_raw"), max_d_cal_prob: max("d_cal"), max_d_ood_rel: max("d_ood_rel"),
    verdict_identical: rows.filter((x) => x.verdict_ok).length,
    subtype_identical: rows.filter((x) => x.subtype_ok).length,
    cam_max_abs_diff: max("cam_max"),
    outlines_compared: rows.filter((x) => x.dice !== null).length,
    min_outline_dice: Math.min(...rows.filter((x) => x.dice !== null).map((x) => x.dice)),
    max_area_diff_pct_points: max("d_area"),
    median_ms: rows.map((x) => x.ms).sort((a, b) => a - b)[n >> 1], max_ms: max("ms"),
  };
  fs.writeFileSync(path.join(REFS, "node_report.json"), JSON.stringify({ summary, rows }, null, 1));
  console.log(JSON.stringify(summary, null, 1));
  const bad = rows.filter((x) => !x.verdict_ok || !x.status_ok || !x.bbox_ok);
  if (bad.length) console.log("mismatches:", JSON.stringify(bad, null, 1));
  assert.equal(summary.status_identical, n, "crop status");
  assert.equal(summary.bbox_identical, n, "crop box");
  assert.ok(summary.crop_max_pixel_diff <= 1, "crop pixels differ by more than 1");
  assert.ok(summary.crop_pixel_identical >= 0.98 * n, "too many crops not pixel-identical");
  assert.ok(summary.max_d_cal_prob < 1e-3 && summary.max_d_raw_prob < 1e-3, "probabilities");
  assert.equal(summary.verdict_identical, n, "verdicts");
  assert.equal(summary.subtype_identical, n, "tumor types");
  assert.ok(summary.cam_max_abs_diff < 0.01, "Grad-CAM");
  assert.ok(summary.outlines_compared === 0 || summary.min_outline_dice >= 0.99, "outlines");
});

test("resize matches Pillow (all filters, both pass orders)", () => {
  const fx = JSON.parse(fs.readFileSync(path.join(HERE, "fixtures", "pillow_resize.json"), "utf8"));
  for (const c of fx.cases) {
    const out = P.resize({ w: c.w, h: c.h, data: Uint8Array.from(c.src) }, c.nw, c.nh, c.filter).data;
    assert.deepEqual(Array.from(out), c.out, `${c.filter} ${c.w}x${c.h} -> ${c.nw}x${c.nh}`);
  }
});
