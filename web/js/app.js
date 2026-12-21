// Page logic: load the models once (kept in the browser's cache), read the
// chosen image, run the pipeline and show the result. Nothing is uploaded.
import * as P from "./pipeline.js";
import { decodeFile } from "./decode.js";
import { grayToImageData, camOverlay, outlineImage, paint } from "./render.js";

const ORT_VERSION = "1.31.1";
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const MODEL_FILES = ["classifier", "subtype", "seg"];
const CACHE = "openbrain-models-v1";

const $ = (id) => document.getElementById(id);
const state = { ort: null, sessions: null, meta: null, current: null, view: "original", busy: false };

const VERDICTS = {
  tumor: { title: "Tumor", text: "The model sees signs of a tumor in this slice." },
  no_tumor: { title: "No tumor found", text: "The model sees no sign of a tumor in this slice." },
  unsure: { title: "Unsure", text: "The model is not confident either way. Treat this as no answer." },
  not_mri: { title: "Not a brain MRI?", text: "" },
};

// ------------------------------------------------------------ loading
async function fetchWithProgress(url, onBytes) {
  const cache = "caches" in self ? await caches.open(CACHE).catch(() => null) : null;
  const hit = cache && (await cache.match(url));
  if (hit) { const b = await hit.arrayBuffer(); onBytes(b.byteLength, b.byteLength); return b; }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download ${url} (HTTP ${res.status}).`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length; onBytes(got, total);
  }
  const buf = await new Blob(parts).arrayBuffer();
  if (cache) cache.put(url, new Response(buf.slice(0))).catch(() => {});
  return buf;
}

async function loadModels() {
  const status = $("status-text"), bar = $("load-progress");
  try {
    state.ort = await import(ORT_BASE + "ort.wasm.min.mjs");
    state.ort.env.wasm.wasmPaths = ORT_BASE;
    state.ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    state.meta = await (await fetch("models/meta.json")).json();
    const progress = {};
    const update = () => {
      const got = Object.values(progress).reduce((a, p) => a + p[0], 0);
      const total = Object.values(progress).reduce((a, p) => a + (p[1] || 0), 0);
      if (total) { bar.value = got / total; status.textContent = `Loading the models: ${(got / 1e6).toFixed(0)} of ${(total / 1e6).toFixed(0)} MB. This happens once; later visits use the copy in your browser.`; }
    };
    const bufs = await Promise.all(MODEL_FILES.map((k) =>
      fetchWithProgress(`models/${k}.onnx`, (g, t) => { progress[k] = [g, t]; update(); })));
    status.textContent = "Starting the models…";
    state.sessions = {};
    for (let i = 0; i < MODEL_FILES.length; i++) {
      state.sessions[MODEL_FILES[i]] = await state.ort.InferenceSession.create(bufs[i], { executionProviders: ["wasm"] });
    }
    $("status").hidden = true;
    if (state.pending) { const f = state.pending; state.pending = null; run(f); }
    else showIdle();
  } catch (e) {
    $("status").classList.add("error");
    bar.hidden = true;
    status.textContent = `The models could not be loaded: ${e.message} Reload the page to try again.`;
  }
}

function showIdle() {
  if (!state.current) {
    $("status").hidden = false;
    $("load-progress").hidden = true;
    $("status-text").textContent = "Ready. Open an MRI slice to see the result here.";
  }
}

// ------------------------------------------------------------ analysis
async function run(file) {
  if (!state.sessions) {
    state.pending = file;
    $("status-text").textContent = "Your image will be analyzed as soon as the models are loaded.";
    return;
  }
  if (state.busy) return;
  state.busy = true;
  $("busy").hidden = false;
  $("busy-text").textContent = "Analyzing…";
  try {
    const dec = await decodeFile(file);
    await new Promise((r) => setTimeout(r, 0)); // let the overlay paint
    const res = await P.analyze(state.ort, state.sessions, state.meta, dec.gray, dec.colour);
    state.current = { file, dec, res };
    if (state.view === "outline" && !res.tumor_mask) state.view = "original";
    showResult();
  } catch (e) {
    state.current = null;
    $("result").hidden = true;
    $("status").hidden = false;
    $("status").classList.add("error");
    $("load-progress").hidden = true;
    $("status-text").textContent = e.message || String(e);
  } finally {
    state.busy = false;
    $("busy").hidden = true;
  }
}

function fmt(p) { return p >= 0.999 ? ">0.999" : p <= 0.001 ? "<0.001" : p.toFixed(3); }

function showResult() {
  const { file, dec, res } = state.current;
  const m = state.meta;
  $("status").hidden = true;
  $("status").classList.remove("error");
  const r = $("result");
  r.hidden = false;
  r.dataset.verdict = res.verdict;
  const v = VERDICTS[res.verdict];
  $("verdict").textContent = v.title;
  let text = v.text;
  if (res.verdict === "not_mri") {
    text = res.colour_fraction > m.colour_max
      ? "This image is in colour. Brain MRIs are grayscale, so the model’s answer would not mean much."
      : "This image looks unlike the brain MRIs the model was trained on, so its answer would not mean much.";
  }
  $("explain").textContent = text;
  $("prob").textContent = fmt(res.tumor_prob);
  $("marker").style.left = `${(res.tumor_prob * 100).toFixed(2)}%`;
  $("threshold-tick").style.left = `${m.threshold * 100}%`;

  const facts = [];
  if (res.subtype) {
    const bars = res.subtype_probs.map((p, i) =>
      `<div class="typebar"><span>${m.subtype_names[i]}</span><span class="bar"><i style="width:${(p * 100).toFixed(1)}%"></i></span><span>${(p * 100).toFixed(0)}%</span></div>`).join("");
    facts.push(["Likely tumor type", `<div class="typebars">${bars}</div>`]);
  }
  if (res.tumor_area_pct !== null) {
    facts.push(["Tumor outline", `${res.tumor_area_pct.toFixed(1)}% of the image. An estimate, not a measurement: the real pixel size is unknown.`]);
  }
  const prep = { cropped: "cropped to the head, as in training", fallback: "the head could not be found, so the whole image was used", raw: "used as is" }[res.preprocess];
  facts.push(["Image", `${dec.w} × ${dec.h} px, ${prep}${dec.note ? `; ${dec.note}` : ""}`]);
  facts.push(["MRI check", `${res.ood_distance > m.ood_threshold ? "unusual" : "typical"} for the training images (distance ${res.ood_distance.toFixed(1)}, limit ${m.ood_threshold.toFixed(1)}); colour ${(res.colour_fraction * 100).toFixed(1)}% (limit ${(m.colour_max * 100).toFixed(0)}%)`]);
  facts.push(["Uncalibrated P(tumor)", fmt(res.raw_prob)]);
  $("facts").innerHTML = facts.map(([k, val]) => `<dt>${k}</dt><dd>${val}</dd>`).join("");

  $("views").hidden = false;
  document.querySelector('[data-view="outline"]').disabled = !res.tumor_mask;
  $("c-tl").textContent = `${file.name || "image"}\n${dec.w} × ${dec.h}`;
  $("c-bl").textContent = `P(tumor) ${fmt(res.tumor_prob)}`;
  draw();
}

function draw() {
  if (!state.current) return;
  const { dec, res } = state.current;
  const canvas = $("canvas");
  $("drop").hidden = true;
  canvas.hidden = false;
  let note = "", label = "";
  if (state.view === "original") {
    paint(canvas, grayToImageData(dec.gray));
    label = "original (grayscale)";
  } else if (state.view === "input") {
    paint(canvas, grayToImageData(res.model_input));
    label = "model input, 224 × 224";
    note = "What the classifier sees: the head cropped, everything around it set to black, padded to a square.";
  } else if (state.view === "heatmap") {
    paint(canvas, camOverlay(res.model_input, res.cam));
    label = "Grad-CAM, tumor class";
    note = "Red areas weighed most toward “tumor”. This shows where the model looked, not that it looked at the right thing.";
  } else if (state.view === "outline") {
    paint(canvas, outlineImage(dec.gray, res.tumor_mask));
    label = "tumor outline";
    note = "Drawn by a separate model trained on hand-drawn outlines from one dataset. Untested elsewhere.";
  }
  $("c-tr").textContent = label;
  $("view-note").hidden = !note;
  $("view-note").textContent = note;
  for (const b of document.querySelectorAll("#views button")) b.setAttribute("aria-checked", String(b.dataset.view === state.view));
}

// ------------------------------------------------------------ input
function pick(files) {
  const f = files && files[0];
  if (f) run(f);
}

$("file").addEventListener("change", (e) => { pick(e.target.files); e.target.value = ""; });
const viewer = $("viewer");
viewer.addEventListener("dragover", (e) => { e.preventDefault(); viewer.classList.add("dragging"); });
viewer.addEventListener("dragleave", () => viewer.classList.remove("dragging"));
viewer.addEventListener("drop", (e) => { e.preventDefault(); viewer.classList.remove("dragging"); pick(e.dataTransfer.files); });
document.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) pick([item.getAsFile()]);
});
$("views").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-view]");
  if (!b || b.disabled) return;
  state.view = b.dataset.view;
  draw();
});
$("views").addEventListener("keydown", (e) => {
  if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
  const btns = [...document.querySelectorAll("#views button:not(:disabled)")];
  const i = btns.findIndex((b) => b.dataset.view === state.view);
  const next = btns[(i + (e.key === "ArrowRight" ? 1 : btns.length - 1)) % btns.length];
  state.view = next.dataset.view; draw(); next.focus();
});
$("samples").addEventListener("click", async (e) => {
  const b = e.target.closest("button[data-sample]");
  if (!b) return;
  const blob = await (await fetch(b.dataset.sample)).blob();
  run(new File([blob], b.dataset.sample.split("/").pop(), { type: blob.type }));
});

loadModels();
