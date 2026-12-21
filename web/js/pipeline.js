// OpenBrain in-browser pipeline: a port of brain_tumor.analyzer.Analyzer.
//
// Image preparation is ported from Python line by line, keeping the exact
// arithmetic of the libraries it mirrors (Pillow's fixed-point resampling,
// scipy.ndimage's filters and morphology, Python's half-to-even round), so
// the browser feeds the models the same pixels as the Python app. The
// network outputs, calibration, "not a brain MRI" feature check and Grad-CAM
// are computed inside the ONNX graphs (brain_tumor/web_export.py).
//
// Images are {w, h, data: Uint8Array} (grayscale, row-major).
// Runs in browsers and in Node (the parity tests); `ort` is passed in.

// ------------------------------------------------------------ small helpers
export function pyRound(x) {
  // Python 3 round(): half to even.
  const f = Math.floor(x);
  const d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

const gray = (w, h, data) => ({ w, h, data: data || new Uint8Array(w * h) });

// ------------------------------------------------------------ decoding
// RGBA (canvas ImageData) -> grayscale exactly like data.load_grayscale:
// alpha composited onto black (Pillow AlphaComposite.c), then
// L = (19595 R + 38470 G + 7471 B + 0x8000) >> 16 (Pillow Convert.c).
export function rgbaToGray(rgba, w, h) {
  const out = new Uint8Array(w * h);
  for (let i = 0, j = 0; i < out.length; i++, j += 4) {
    let r = rgba[j], g = rgba[j + 1], b = rgba[j + 2];
    const a = rgba[j + 3];
    if (a !== 255) {
      // coef1 = a * 128 for an opaque black destination (PRECISION_BITS 7)
      const c = (v) => { const t = v * a * 128 + (0x80 << 7); return (((t >> 8) + t) >> 8) >> 7; };
      r = c(r); g = c(g); b = c(b);
    }
    out[i] = (r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16;
  }
  return gray(w, h, out);
}

// Share of pixels with max(R,G,B) - min(R,G,B) > chromaMin (trust.colour_fraction).
// Python first shrinks images larger than 512 px with a thumbnail; here large
// images are sampled on a regular grid instead (the cut-off, 10%, is far
// from every real MRI measured: at most 4.5%).
export function colourFraction(rgba, w, h, chromaMin = 30, maxSide = 512) {
  const step = Math.max(1, Math.ceil(Math.max(w, h) / maxSide));
  let n = 0, hit = 0;
  for (let y = 0; y < h; y += step) {
    for (let x = 0; x < w; x += step) {
      const j = (y * w + x) * 4;
      const r = rgba[j], g = rgba[j + 1], b = rgba[j + 2];
      if (Math.max(r, g, b) - Math.min(r, g, b) > chromaMin) hit++;
      n++;
    }
  }
  return n ? hit / n : 0;
}

// ------------------------------------------------------------ Pillow resize
const FILTERS = {
  bilinear: { support: 1.0, f: (x) => { x = Math.abs(x); return x < 1.0 ? 1.0 - x : 0.0; } },
  bicubic: {
    support: 2.0,
    f: (x) => {
      const a = -0.5;
      x = Math.abs(x);
      if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
      if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
      return 0.0;
    },
  },
  lanczos: {
    support: 3.0,
    f: (x) => {
      const sinc = (v) => { if (v === 0.0) return 1.0; v *= Math.PI; return Math.sin(v) / v; };
      return (-3.0 <= x && x < 3.0) ? sinc(x) * sinc(x / 3) : 0.0;
    },
  },
};
const PRECISION_BITS = 32 - 8 - 2;

function precomputeCoeffs(inSize, outSize, filter) {
  // Resample.c precompute_coeffs + normalize_coeffs_8bpc, box = (0, inSize)
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1.0);
  const support = filter.support * filterscale;
  const ksize = Math.ceil(support) * 2 + 1;
  const kk = new Int32Array(outSize * ksize);
  const bounds = new Int32Array(outSize * 2);
  const pre = new Float64Array(ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const ss = 1.0 / filterscale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    let ww = 0.0;
    for (let x = 0; x < xmax; x++) {
      const w = filter.f((x + xmin - center + 0.5) * ss);
      pre[x] = w;
      ww += w;
    }
    for (let x = 0; x < ksize; x++) {
      let v = x < xmax ? (ww !== 0.0 ? pre[x] / ww : pre[x]) : 0;
      kk[xx * ksize + x] = v < 0 ? Math.trunc(-0.5 + v * (1 << PRECISION_BITS))
                                 : Math.trunc(0.5 + v * (1 << PRECISION_BITS));
    }
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  return { ksize, kk, bounds };
}

const clip8 = (v) => (v >= (1 << PRECISION_BITS) * 256 ? 255 : v <= 0 ? 0 : Math.floor(v / (1 << PRECISION_BITS)));

function resizeH(cur, nw, filter) {
  const { ksize, kk, bounds } = precomputeCoeffs(cur.w, nw, filter);
  const out = new Uint8Array(nw * cur.h);
  for (let y = 0; y < cur.h; y++) {
    const row = y * cur.w;
    for (let xx = 0; xx < nw; xx++) {
      const xmin = bounds[xx * 2], xmax = bounds[xx * 2 + 1], k = xx * ksize;
      let ss = 1 << (PRECISION_BITS - 1);
      for (let x = 0; x < xmax; x++) ss += cur.data[row + x + xmin] * kk[k + x];
      out[y * nw + xx] = clip8(ss);
    }
  }
  return gray(nw, cur.h, out);
}

function resizeV(cur, nh, filter) {
  const { ksize, kk, bounds } = precomputeCoeffs(cur.h, nh, filter);
  const out = new Uint8Array(cur.w * nh);
  for (let yy = 0; yy < nh; yy++) {
    const ymin = bounds[yy * 2], ymax = bounds[yy * 2 + 1], k = yy * ksize;
    for (let x = 0; x < cur.w; x++) {
      let ss = 1 << (PRECISION_BITS - 1);
      for (let y = 0; y < ymax; y++) ss += cur.data[(y + ymin) * cur.w + x] * kk[k + y];
      out[yy * cur.w + x] = clip8(ss);
    }
  }
  return gray(cur.w, nh, out);
}

// PIL Image.resize((nw, nh), filter) for an "L" image. The pass order changes
// the rounding; Pillow 13 (Resample.c, ImagingResampleInner) runs the vertical
// pass first when the height shrinks by more than twice what the width does.
// `order` ("h" / "v") forces an order, for tests.
export function resize(img, nw, nh, filterName, order = "auto") {
  if (img.w === nw && img.h === nh) return gray(nw, nh, img.data.slice());
  const filter = FILTERS[filterName];
  const needH = nw !== img.w, needV = nh !== img.h;
  let vFirst = order === "v";
  if (order === "auto") vFirst = img.h - nh > 0 && img.h - nh > (img.w - nw) * 2;
  let cur = img;
  if (vFirst) {
    if (needV) cur = resizeV(cur, nh, filter);
    if (needH) cur = resizeH(cur, nw, filter);
  } else {
    if (needH) cur = resizeH(cur, nw, filter);
    if (needV) cur = resizeV(cur, nh, filter);
  }
  return cur;
}

// ------------------------------------------------------------ scipy.ndimage
function pairwiseSum(a, lo, n) {
  // numpy's pairwise summation (used by ndarray.sum), for bitwise-equal kernels
  if (n < 8) {
    let s = -0.0;
    for (let i = 0; i < n; i++) s += a[lo + i];
    return s;
  }
  if (n <= 128) {
    const r = [];
    for (let j = 0; j < 8; j++) r.push(a[lo + j]);
    let i;
    for (i = 8; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j] += a[lo + i + j];
    let res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[lo + i];
    return res;
  }
  let n2 = Math.floor(n / 2);
  n2 -= n2 % 8;
  return pairwiseSum(a, lo, n2) + pairwiseSum(a, lo + n2, n - n2);
}

function gaussianKernel(sigma, truncate = 4.0) {
  const radius = Math.trunc(truncate * sigma + 0.5);
  const k = new Float64Array(2 * radius + 1);
  const c = -0.5 / (sigma * sigma);
  for (let i = 0; i < k.length; i++) { const x = i - radius; k[i] = Math.exp(c * (x * x)); }
  const s = pairwiseSum(k, 0, k.length);
  for (let i = 0; i < k.length; i++) k[i] /= s;
  return { k, radius };
}

function reflectIndex(i, n) {
  // scipy mode "reflect": d c b a | a b c d | d c b a
  if (n === 1) return 0;
  const period = 2 * n;
  i %= period;
  if (i < 0) i += period;
  return i < n ? i : period - 1 - i;
}

function correlate1dSym(src, w, h, k, radius, axis) {
  // NI_Correlate1D symmetric branch: center first, then outermost pairs inward
  const out = new Float64Array(w * h);
  const n = axis === 0 ? h : w;
  const line = new Float64Array(n + 2 * radius);
  const lines = axis === 0 ? w : h;
  for (let l = 0; l < lines; l++) {
    for (let i = -radius; i < n + radius; i++) {
      const j = reflectIndex(i, n);
      line[i + radius] = axis === 0 ? src[j * w + l] : src[l * w + j];
    }
    for (let i = 0; i < n; i++) {
      const c = i + radius;
      let t = line[c] * k[radius];
      for (let jj = -radius; jj < 0; jj++) t += (line[c + jj] + line[c - jj]) * k[radius + jj];
      if (axis === 0) out[i * w + l] = t; else out[l * w + i] = t;
    }
  }
  return out;
}

export function gaussianFilter(a, w, h, sigma) {
  const { k, radius } = gaussianKernel(sigma);
  return correlate1dSym(correlate1dSym(a, w, h, k, radius, 0), w, h, k, radius, 1);
}

function otsu(values) {
  const hist = new Float64Array(256);
  for (let i = 0; i < values.length; i++) {
    let v = values[i];
    v = v < 0 ? 0 : v > 255 ? 255 : v;
    hist[Math.trunc(v)]++;
  }
  const total = pairwiseSum(hist, 0, 256);
  let w = 0, m = 0;
  const W = new Float64Array(256), M = new Float64Array(256);
  for (let i = 0; i < 256; i++) { w += hist[i] / total; m += (hist[i] / total) * i; W[i] = w; M[i] = m; }
  let best = -Infinity, arg = 0;
  for (let i = 0; i < 256; i++) {
    const num = M[255] * W[i] - M[i];
    let b = (num * num) / (W[i] * (1 - W[i]));
    if (!Number.isFinite(b)) b = Number.isNaN(b) ? 0 : (b > 0 ? Number.MAX_VALUE : -Number.MAX_VALUE);
    if (b > best) { best = b; arg = i; }
  }
  return arg;
}

function median(arr) {
  const s = Float64Array.from(arr).sort();
  const n = s.length, h = n >> 1;
  return n % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
}

function borderValues(a, w, h, frac = 0.02) {
  const k = Math.max(1, Math.trunc(pyRound(Math.min(h, w) * frac)));
  const out = [];
  for (let y = 0; y < k; y++) for (let x = 0; x < w; x++) out.push(a[y * w + x]);
  for (let y = h - k; y < h; y++) for (let x = 0; x < w; x++) out.push(a[y * w + x]);
  for (let y = 0; y < h; y++) for (let x = 0; x < k; x++) out.push(a[y * w + x]);
  for (let y = 0; y < h; y++) for (let x = w - k; x < w; x++) out.push(a[y * w + x]);
  return out;
}

// 1-D binary erosion / dilation with a centred line of length 2r+1 and
// border_value 0 (scipy defaults), along rows (axis 1) or columns (axis 0).
function line1d(m, w, h, r, axis, erode) {
  const out = new Uint8Array(w * h);
  const n = axis === 1 ? w : h, lines = axis === 1 ? h : w;
  const at = axis === 1 ? (l, i) => l * w + i : (l, i) => i * w + l;
  const pre = new Int32Array(n + 1);
  for (let l = 0; l < lines; l++) {
    for (let i = 0; i < n; i++) pre[i + 1] = pre[i] + m[at(l, i)];
    for (let i = 0; i < n; i++) {
      const lo = i - r, hi = i + r;
      const cnt = pre[Math.min(n, hi + 1)] - pre[Math.max(0, lo)];
      out[at(l, i)] = erode ? (lo >= 0 && hi < n && cnt === 2 * r + 1 ? 1 : 0) : (cnt > 0 ? 1 : 0);
    }
  }
  return out;
}

function squareOpening(m, w, h, r) {
  let e = line1d(line1d(m, w, h, r, 1, true), w, h, r, 0, true);
  return line1d(line1d(e, w, h, r, 1, false), w, h, r, 0, false);
}

// ndi.label with the default cross (4-connected) structure -> {lab, sizes}
function label4(m, w, h) {
  const lab = new Int32Array(w * h);
  const sizes = [0];
  const stack = new Int32Array(w * h);
  let n = 0;
  for (let p = 0; p < w * h; p++) {
    if (!m[p] || lab[p]) continue;
    n++;
    let sp = 0, size = 0;
    stack[sp++] = p; lab[p] = n;
    while (sp) {
      const q = stack[--sp]; size++;
      const x = q % w, y = (q - x) / w;
      if (x > 0 && m[q - 1] && !lab[q - 1]) { lab[q - 1] = n; stack[sp++] = q - 1; }
      if (x < w - 1 && m[q + 1] && !lab[q + 1]) { lab[q + 1] = n; stack[sp++] = q + 1; }
      if (y > 0 && m[q - w] && !lab[q - w]) { lab[q - w] = n; stack[sp++] = q - w; }
      if (y < h - 1 && m[q + w] && !lab[q + w]) { lab[q + w] = n; stack[sp++] = q + w; }
    }
    sizes.push(size);
  }
  return { lab, sizes, n };
}

// Squared Euclidean distance of every pixel to the nearest pixel with m = 1
// (= distance_transform_edt(~m) ** 2). Exact: integer column distances by two
// scans, then Felzenszwalb & Huttenlocher's lower envelope over the finite
// entries of each row only (no "infinity" arithmetic).
function edtSquared(m, w, h) {
  const out = new Float64Array(w * h);
  const NONE = -1;
  for (let x = 0; x < w; x++) {
    let last = NONE;
    for (let y = 0; y < h; y++) {
      if (m[y * w + x]) last = y;
      out[y * w + x] = last === NONE ? Infinity : (y - last) * (y - last);
    }
    last = NONE;
    for (let y = h - 1; y >= 0; y--) {
      if (m[y * w + x]) last = y;
      if (last !== NONE) { const d = (last - y) * (last - y); if (d < out[y * w + x]) out[y * w + x] = d; }
    }
  }
  const v = new Int32Array(w), z = new Float64Array(w + 1), f = new Float64Array(w);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let k = -1;
    for (let q = 0; q < w; q++) {
      f[q] = out[row + q];
      if (f[q] === Infinity) continue;
      if (k < 0) { k = 0; v[0] = q; z[0] = -Infinity; z[1] = Infinity; continue; }
      let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      while (k >= 0 && s <= z[k]) {
        k--;
        if (k >= 0) s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      }
      k++; v[k] = q; z[k] = k === 0 ? -Infinity : s; z[k + 1] = Infinity;
    }
    if (k < 0) continue; // no finite entry: whole row stays Infinity
    let j = 0;
    for (let q = 0; q < w; q++) {
      while (z[j + 1] < q) j++;
      out[row + q] = (q - v[j]) * (q - v[j]) + f[v[j]];
    }
  }
  return out;
}

function within(m, w, h, dist) {
  // distance_transform_edt(~m) <= dist (dist an integer)
  const d2 = edtSquared(m, w, h);
  const out = new Uint8Array(w * h);
  const lim = dist * dist;
  for (let i = 0; i < out.length; i++) out[i] = d2[i] <= lim ? 1 : 0;
  return out;
}

function fillHoles(m, w, h) {
  // binary_fill_holes: background not 4-connected to the border becomes foreground
  const out = new Uint8Array(w * h).fill(1);
  const stack = new Int32Array(w * h);
  let sp = 0;
  const push = (p) => { if (!m[p] && out[p]) { out[p] = 0; stack[sp++] = p; } };
  for (let x = 0; x < w; x++) { push(x); push((h - 1) * w + x); }
  for (let y = 0; y < h; y++) { push(y * w); push(y * w + w - 1); }
  while (sp) {
    const q = stack[--sp], x = q % w, y = (q - x) / w;
    if (x > 0) push(q - 1);
    if (x < w - 1) push(q + 1);
    if (y > 0) push(q - w);
    if (y < h - 1) push(q + w);
  }
  return out;
}

// ------------------------------------------------------------ brain crop
export const MIN_MASK_FRAC = 0.03;
export const MAX_MASK_FRAC = 0.995;

// standardize.brain_mask -> {mask | null, info}
export function brainMask(img) {
  const { w, h } = img;
  const a = Float64Array.from(img.data);
  const info = { background_level: median(borderValues(a, w, h)), reason: "" };
  const sigma = Math.max(1.0, Math.min(h, w) / 200.0);
  const g = gaussianFilter(a, w, h, sigma);
  const diff = new Float64Array(w * h);
  let dmax = -Infinity;
  for (let i = 0; i < diff.length; i++) { diff[i] = Math.abs(g[i] - info.background_level); if (diff[i] > dmax) dmax = diff[i]; }
  if (dmax < 10) { info.reason = "no foreground differs from the background"; return { mask: null, info }; }
  const t = Math.max(otsu(diff), 8);
  info.threshold = t;
  let m = new Uint8Array(w * h);
  for (let i = 0; i < m.length; i++) m[i] = diff[i] > t ? 1 : 0;
  const r = Math.max(1, Math.trunc(pyRound(Math.min(h, w) * 0.01)));
  m = squareOpening(m, w, h, r);
  const L = label4(m, w, h);
  if (L.n === 0) { info.reason = "no foreground region after opening"; return { mask: null, info }; }
  let smax = 0;
  for (let i = 1; i <= L.n; i++) smax = Math.max(smax, L.sizes[i]);
  const keep = L.sizes.map((s, i) => i > 0 && s >= 0.2 * smax);
  let core = new Uint8Array(w * h);
  for (let i = 0; i < core.length; i++) core[i] = keep[L.lab[i]] ? 1 : 0;
  const reach = Math.max(1, Math.trunc(pyRound(Math.max(h, w) * 0.08)));
  const near = within(core, w, h, reach);
  const extra = new Uint8Array(w * h);
  for (let i = 0; i < extra.length; i++) extra[i] = diff[i] > t && near[i] && !core[i] ? 1 : 0;
  const R = label4(extra, w, h);
  if (R.n) {
    const minSize = Math.max(4, 0.0005 * h * w);
    const ok = R.sizes.map((s, i) => i > 0 && s >= minSize);
    for (let i = 0; i < core.length; i++) if (ok[R.lab[i]]) core[i] = 1;
  }
  core = fillHoles(core, w, h);
  const d = Math.max(1, Math.trunc(pyRound(Math.max(h, w) * 0.02)));
  const grown = within(core, w, h, d);
  const mask = new Uint8Array(w * h);
  let cnt = 0;
  for (let i = 0; i < mask.length; i++) {
    mask[i] = core[i] || (grown[i] && diff[i] > t / 2) ? 1 : 0;
    cnt += mask[i];
  }
  const frac = cnt / (w * h);
  info.mask_frac = frac;
  if (frac < MIN_MASK_FRAC) { info.reason = `mask too small (${frac.toFixed(3)} of the image)`; return { mask: null, info }; }
  if (frac > MAX_MASK_FRAC) { info.reason = `mask covers the whole image (${frac.toFixed(3)})`; return { mask: null, info }; }
  return { mask, info };
}

function padToSquare(img) {
  const { w, h } = img;
  if (w === h) return gray(w, h, img.data.slice());
  const s = Math.max(w, h);
  const out = gray(s, s);
  const ox = Math.floor((s - w) / 2), oy = Math.floor((s - h) / 2);
  for (let y = 0; y < h; y++) out.data.set(img.data.subarray(y * w, y * w + w), (y + oy) * s + ox);
  return out;
}

// standardize.standardize_gray -> {img (size x size), status, bbox}
export function standardizeGray(img, size = 224) {
  const { w, h } = img;
  const { mask, info } = brainMask(img);
  let crop, bbox;
  if (!mask) {
    crop = img; bbox = [0, 0, w, h]; info.status = "fallback";
  } else {
    info.status = "ok";
    const margin = Math.max(1, Math.trunc(pyRound(Math.max(h, w) * 0.01)));
    let x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (mask[y * w + x]) {
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    bbox = [Math.max(0, x0 - margin), Math.max(0, y0 - margin),
            Math.min(w, x1 + 1 + margin), Math.min(h, y1 + 1 + margin)];
    const cw = bbox[2] - bbox[0], ch = bbox[3] - bbox[1];
    crop = gray(cw, ch);
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
      const p = (y + bbox[1]) * w + x + bbox[0];
      crop.data[y * cw + x] = mask[p] ? img.data[p] : 0;
    }
  }
  const sq = padToSquare(crop);
  const out = resize(sq, size, size, sq.w > size ? "lanczos" : "bicubic");
  return { img: out, status: info.status, bbox, info };
}

// ------------------------------------------------------------ model inputs
export function toInput(img, mean, std) {
  // ToTensor + Normalize for an "L" image repeated to 3 channels
  const n = img.w * img.h, out = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++) out[c * n + i] = (img.data[i] / 255 - mean[c]) / std[c];
  return out;
}

function percentile(sorted, q) {
  // numpy "linear" method
  const n = sorted.length, idx = (q / 100) * (n - 1);
  const lo = Math.floor(idx), hi = Math.min(n - 1, lo + 1), t = idx - lo;
  const a = sorted[lo], b = sorted[hi], d = b - a;
  return t >= 0.5 ? b - d * (1 - t) : a + d * t;
}

export function segInput(img, size, mean, std) {
  // segment.predict_mask preprocessing: bilinear resize, 1-99.5 percentile scaling
  const r = resize(img, size, size, "bilinear");
  const sorted = Float32Array.from(r.data).sort();
  const lo = percentile(sorted, 1), hiRaw = percentile(sorted, 99.5);
  const hi = hiRaw <= lo ? lo + 1 : hiRaw;
  const n = size * size, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    const v = Math.fround(Math.min(1, Math.max(0, (r.data[i] - lo) / (hi - lo))));
    for (let c = 0; c < 3; c++) out[c * n + i] = (v - mean[c]) / std[c];
  }
  return out;
}

// F.interpolate(mode="bilinear", align_corners=False) of an (S x S) map to (h, w)
export function upsampleBilinear(p, s, w, h) {
  const out = new Float32Array(w * h);
  const sy = s / h, sx = s / w;
  for (let y = 0; y < h; y++) {
    let fy = Math.max(0, (y + 0.5) * sy - 0.5);
    const y0 = Math.floor(fy), y1 = y0 < s - 1 ? y0 + 1 : y0, ly = fy - y0;
    for (let x = 0; x < w; x++) {
      let fx = Math.max(0, (x + 0.5) * sx - 0.5);
      const x0 = Math.floor(fx), x1 = x0 < s - 1 ? x0 + 1 : x0, lx = fx - x0;
      out[y * w + x] = (1 - ly) * ((1 - lx) * p[y0 * s + x0] + lx * p[y0 * s + x1])
                     + ly * ((1 - lx) * p[y1 * s + x0] + lx * p[y1 * s + x1]);
    }
  }
  return out;
}

// ------------------------------------------------------------ analysis
export function verdict(prob, threshold, ood, colourful, low, high) {
  if (ood || colourful) return "not_mri";
  if (low < prob && prob < high) return "unsure";
  return prob >= threshold ? "tumor" : "no_tumor";
}

// One grayscale image (+ its colour fraction) -> result like Analyzer.analyze_gray.
// sessions: {classifier, subtype, seg} ort.InferenceSession objects.
export async function analyze(ort, sessions, meta, img, colour = 0) {
  const mean = meta.imagenet_mean, std = meta.imagenet_std;
  let model = img, preprocess = "raw", crop = null;
  if (meta.standardize) {
    crop = standardizeGray(img, meta.crop_size);
    model = crop.img;
    preprocess = crop.status === "ok" ? "cropped" : "fallback";
  }
  if (model.w !== 224 || model.h !== 224) model = resize(model, 224, 224, "bilinear");
  const x = new ort.Tensor("float32", toInput(model, mean, std), [1, 3, 224, 224]);
  const c = await sessions.classifier.run({ input: x });
  const raw = c.raw_prob.data[0], prob = c.cal_prob.data[0], dist = c.ood_distance.data[0];
  const colourful = colour > meta.colour_max;
  const v = verdict(prob, meta.threshold, dist > meta.ood_threshold, colourful,
                    meta.unsure_low, meta.unsure_high);
  const res = {
    tumor_prob: prob, raw_prob: raw, prediction: raw >= meta.threshold ? "tumor" : "no_tumor",
    verdict: v, threshold: meta.threshold, preprocess, ood_distance: dist, colour_fraction: colour,
    cam: c.cam.data, model_input: model, subtype: null, subtype_prob: null, subtype_probs: null,
    tumor_mask: null, tumor_area_pct: null,
  };
  if (v === "tumor") {
    let subImg = model;
    if (!meta.standardize) subImg = resize(standardizeGray(img, meta.crop_size).img, 224, 224, "bilinear");
    const sx = subImg === model ? x : new ort.Tensor("float32", toInput(subImg, mean, std), [1, 3, 224, 224]);
    const s = await sessions.subtype.run({ input: sx });
    const probs = Array.from(s.probs.data);
    const k = probs.indexOf(Math.max(...probs));
    res.subtype = meta.subtype_names[k]; res.subtype_prob = probs[k]; res.subtype_probs = probs;
    const S = meta.seg_size;
    const sxx = new ort.Tensor("float32", segInput(img, S, mean, std), [1, 3, S, S]);
    const sp = (await sessions.seg.run({ input: sxx })).prob.data;
    const up = upsampleBilinear(sp, S, img.w, img.h);
    const mask = new Uint8Array(img.w * img.h);
    let cnt = 0;
    for (let i = 0; i < mask.length; i++) { mask[i] = up[i] > meta.seg_threshold ? 1 : 0; cnt += mask[i]; }
    res.tumor_mask = mask;
    res.tumor_area_pct = (100 * cnt) / mask.length;
  }
  return res;
}
