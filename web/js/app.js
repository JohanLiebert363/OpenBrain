// Page logic: the models load and run in a background worker (js/worker.js),
// kept in the browser's cache; this file reads the chosen image and shows the
// result. Nothing is uploaded.
import { decodeFile } from "./decode.js";
import { grayToImageData, camOverlay, outlineImage, paint } from "./render.js";

const $ = (id) => document.getElementById(id);
const state = { worker: null, ready: false, meta: null, current: null, view: "original", busy: false, pending: null, nextId: 1 };

const VERDICTS = {
  tumor: { title: "Tumor", text: "The model sees signs of a tumor in this slice." },
  no_tumor: { title: "No tumor found", text: "The model sees no sign of a tumor in this slice." },
  unsure: { title: "Unsure", text: "The model is not confident either way. Treat this as no answer." },
  not_mri: { title: "Not a brain MRI?", text: "" },
};

// ------------------------------------------------------------ loading
function loadModels() {
  const status = $("status-text"), bar = $("load-progress");
  const fail = (msg) => {
    $("status").hidden = false;
    $("status").classList.add("error");
    bar.hidden = true;
    status.textContent = `The models could not be loaded: ${msg} Reload the page to try again.`;
  };
  try {
    state.worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  } catch (e) {
    fail("this browser cannot run the background worker it needs (try a current Chrome, Edge, Firefox or Safari).");
    return;
  }
  state.worker.onerror = (e) => { if (!state.ready) fail(e.message || "the worker stopped."); };
  state.worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === "progress" && m.total) {
      bar.value = m.got / m.total;
      status.textContent = `Loading the models: ${(m.got / 1e6).toFixed(0)} of ${(m.total / 1e6).toFixed(0)} MB. This happens once; later visits use the copy in your browser.`;
    } else if (m.type === "starting") {
      status.textContent = "Starting the models…";
    } else if (m.type === "ready") {
      state.ready = true;
      state.meta = m.meta;
      $("status").hidden = true;
      if (state.pending) { const f = state.pending; state.pending = null; run(f); } else showIdle();
    } else if (m.type === "error" && m.during === "load") {
      fail(m.message);
    } else if ((m.type === "result" || m.type === "error") && state.waiting && state.waiting.id === m.id) {
      const w = state.waiting;
      state.waiting = null;
      if (m.type === "result") w.resolve(m.res); else w.reject(new Error(m.message));
    }
  };
  state.worker.postMessage({ type: "load", base: new URL(".", location.href).href });
}

function analyzeInWorker(gray, colour) {
  return new Promise((resolve, reject) => {
    const id = state.nextId++;
    state.waiting = { id, resolve, reject };
    state.worker.postMessage({ type: "analyze", id, gray, colour });
  });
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
  if (!state.ready) {
    state.pending = file;
    $("status").hidden = false;
    $("status-text").textContent = "Your image will be analyzed as soon as the models are loaded.";
    return;
  }
  if (state.busy) { state.pending = file; return; }
  state.busy = true;
  $("busy").hidden = false;
  $("busy-text").textContent = "Analyzing…";
  try {
    const dec = await decodeFile(file);
    if (dec.w * dec.h > 4e6) $("busy-text").textContent = `Analyzing a large image (${dec.w} × ${dec.h}). This can take several seconds…`;
    const gray = { w: dec.gray.w, h: dec.gray.h, data: dec.gray.data.slice() };
    const res = await analyzeInWorker(gray, dec.colour);
    state.current = { file, dec, res };
    if (state.view === "outline" && !res.tumor_mask) state.view = "original";
    $("open-another").hidden = false;
    showResult();
  } catch (e) {
    state.current = null;
    $("result").hidden = true;
    $("views").hidden = true;
    $("view-note").hidden = true;
    $("canvas").hidden = true;
    $("drop").hidden = false;
    for (const c of ["c-tl", "c-tr", "c-bl", "c-br"]) $(c).textContent = "";
    $("open-another").hidden = true;
    $("status").hidden = false;
    $("status").classList.add("error");
    $("load-progress").hidden = true;
    $("status-text").textContent = e.message || String(e);
  } finally {
    state.busy = false;
    $("busy").hidden = true;
    if (state.pending) { const f = state.pending; state.pending = null; run(f); }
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
for (const b of document.querySelectorAll("[data-open]")) b.addEventListener("click", () => $("file").click());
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
