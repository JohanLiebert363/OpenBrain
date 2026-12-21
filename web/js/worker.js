// Background worker: loads the models (kept in the browser's cache) and runs
// the pipeline, so the page stays responsive on large images.
import * as P from "./pipeline.js";

const ORT_VERSION = "1.31.1";
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const MODEL_FILES = ["classifier", "subtype", "seg"];
const CACHE = "openbrain-models-v1";

let ort = null, sessions = null, meta = null;

async function openCache() {
  try { return "caches" in self ? await caches.open(CACHE) : null; } catch { return null; }
}

async function fetchWithProgress(url, onBytes) {
  const cache = await openCache();
  const hit = cache && (await cache.match(url).catch(() => null));
  if (hit) { const b = await hit.arrayBuffer(); onBytes(b.byteLength, b.byteLength); return b; }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download ${url.split("/").pop()} (HTTP ${res.status}).`);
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

async function load(base) {
  ort = await import(ORT_BASE + "ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = ORT_BASE;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  meta = await (await fetch(new URL("models/meta.json", base))).json();
  const progress = {};
  const report = () => {
    const got = Object.values(progress).reduce((a, p) => a + p[0], 0);
    const total = Object.values(progress).reduce((a, p) => a + (p[1] || 0), 0);
    postMessage({ type: "progress", got, total });
  };
  const bufs = await Promise.all(MODEL_FILES.map((k) =>
    fetchWithProgress(new URL(`models/${k}.onnx`, base).href, (g, t) => { progress[k] = [g, t]; report(); })));
  postMessage({ type: "starting" });
  sessions = {};
  for (let i = 0; i < MODEL_FILES.length; i++) {
    sessions[MODEL_FILES[i]] = await ort.InferenceSession.create(bufs[i], { executionProviders: ["wasm"] });
  }
  postMessage({ type: "ready", meta });
}

onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "load") await load(m.base);
    else if (m.type === "analyze") {
      const res = await P.analyze(ort, sessions, meta, m.gray, m.colour);
      const out = { ...res, cam: new Float32Array(res.cam) };
      const transfer = [out.cam.buffer, out.model_input.data.buffer];
      if (out.tumor_mask) transfer.push(out.tumor_mask.buffer);
      postMessage({ type: "result", id: m.id, res: out }, transfer);
    }
  } catch (err) {
    postMessage({ type: "error", id: m.id, during: m.type, message: err && err.message ? err.message : String(err) });
  }
};
