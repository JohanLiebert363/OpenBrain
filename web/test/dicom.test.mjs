// DICOM reader parity: web/js/dicom.js against brain_tumor/dicom.py.
// References: python scripts/web_dicom_refs.py --out <DICOM_REFS> (see there).
// Decoders for compressed files come from the test environment on D:.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import { dicomToGray, applyWindow, toGray, isDicom, DicomError } from "../js/dicom.js";

const REFS = process.env.DICOM_REFS || "D:/OpenBrainData/web_parity/dicom";
const ENV = process.env.WEB_TEST_ENV || "D:/OpenBrainData/web_test_env";

test("window LINEAR follows the DICOM standard", () => {
  assert.equal(applyWindow(39.5, 50, 21, "LINEAR"), 0);
  assert.equal(applyWindow(60.5, 50, 21, "LINEAR"), 255);
  assert.equal(applyWindow(50, 50, 21, "LINEAR"), ((50 - 49.5) / 20 + 0.5) * 255);
  assert.equal(applyWindow(50, 50, 20, "LINEAR_EXACT"), 127.5);
  assert.equal(applyWindow(50, 50, 20, "SIGMOID"), 127.5);
});

test("min-max without a window, MONOCHROME1 inverted", () => {
  const g = toGray([0, 5, 10], 3, 1);
  assert.deepEqual([...g.data], [0, 128, 255]);
  assert.deepEqual([...toGray([0, 5, 10], 3, 1, { monochrome1: true }).data], [255, 128, 0]);
});

test("isDicom by name or DICM marker", () => {
  const b = new Uint8Array(132); b.set([0x44, 0x49, 0x43, 0x4d], 128);
  assert.ok(isDicom("IM0001", b));
  assert.ok(isDicom("x.DCM", new Uint8Array(4)));
  assert.ok(!isDicom("x.png", new Uint8Array(200)));
});

test("files without an image are refused with a clear message", async () => {
  const b = new Uint8Array(140); b.set([0x44, 0x49, 0x43, 0x4d], 128);
  await assert.rejects(dicomToGray(b), DicomError);
});

const LENIENT = new Set(["badVR.dcm"]);
const haveRefs = existsSync(`${REFS}/refs.json`);
test("dicom.js reproduces brain_tumor/dicom.py", { skip: !haveRefs && `no references in ${REFS}` }, async () => {
  const require = createRequire(`${ENV}/package.json`);
  const codecs = {
    lossless: async () => import(pathToFileURL(require.resolve("jpeg-lossless-decoder-js")).href),
    charls: async () => require(`${ENV}/node_modules/@cornerstonejs/codec-charls/dist/charlswasm_decode.js`)(),
    openjpeg: async () => require(`${ENV}/node_modules/@cornerstonejs/codec-openjpeg/dist/openjpegwasm_decode.js`)(),
    jpeg: null, // the browser's decoder; checked in Firefox, not here
  };
  const refs = JSON.parse(readFileSync(`${REFS}/refs.json`, "utf8"));
  const rows = [], problems = [];
  let compared = 0, skipped = 0;
  for (const [name, r] of Object.entries(refs)) {
    const bytes = new Uint8Array(readFileSync(r.path));
    let out, err = null;
    const isJpeg = /\.4\.5[01]$/.test(r.transfer_syntax || "");
    if (isJpeg) { skipped++; continue; }
    try { out = await dicomToGray(bytes, { codecs }); } catch (e) { err = e; }
    // pydicom rejects NumberOfFrames "1A" outright; reading it as 1 is fine.
    if (r.error && LENIENT.has(name)) { rows.push(`${name}: python refuses, js reads (allowed)`); continue; }
    if (r.error) {
      // Python could not read it: the JS side must refuse too, with a DicomError.
      rows.push(`${name}: python refuses; js ${err ? "refuses" : "READ IT"}`);
      if (!err) problems.push(`${name}: Python refused (${r.error.slice(0, 80)}) but JS produced an image`);
      else if (!(err instanceof DicomError)) problems.push(`${name}: JS crashed instead of refusing: ${err.message}`);
      continue;
    }
    if (err) { problems.push(`${name}: JS failed: ${err.message}`); continue; }
    const ref = new Uint8Array(readFileSync(`${REFS}/${name}.bin`));
    if (out.gray.w !== r.w || out.gray.h !== r.h) { problems.push(`${name}: size ${out.gray.w}x${out.gray.h} vs ${r.w}x${r.h}`); continue; }
    let maxd = 0, ndiff = 0;
    for (let i = 0; i < ref.length; i++) { const d = Math.abs(ref[i] - out.gray.data[i]); if (d) ndiff++; if (d > maxd) maxd = d; }
    rows.push(`${name}: max diff ${maxd}, ${ndiff} px differ`);
    // lossy JPEG 2000 / JPEG-LS near-lossless decoders may differ by rounding
    const lossy = /\.4\.(91|81|203)$/.test(r.transfer_syntax);
    if (!(lossy ? maxd <= 2 : maxd === 0)) problems.push(`${name}: max diff ${maxd} (${ndiff} px)`);
    compared++;
  }
  console.log(rows.join("\n"));
  console.log(`compared ${compared}, JPEG baseline skipped here: ${skipped}`);
  assert.deepEqual(problems, []);
});
