// DICOM slices -> 8-bit grayscale, by the same rules as brain_tumor/dicom.py
// (the parity test compares the two):
//
//   stored values -> * RescaleSlope + RescaleIntercept
//   -> the first window (WindowCenter/WindowWidth, VOILUTFunction LINEAR,
//      LINEAR_EXACT or SIGMOID), or without one the frame's min..max
//   -> inverted for MONOCHROME1 -> floor(y + 0.5), clipped to 0..255
//
// Transfer syntaxes: uncompressed (implicit/explicit little endian, explicit
// big endian), deflated, RLE, JPEG lossless, JPEG-LS and JPEG 2000 (decoders
// fetched from jsDelivr only when such a file is opened), and 8-bit JPEG
// baseline (the browser's own decoder). Patient fields are never read.

const CDN = "https://cdn.jsdelivr.net/npm/";
const TS = {
  IMPLICIT: "1.2.840.10008.1.2",
  EXPLICIT: "1.2.840.10008.1.2.1",
  DEFLATED: "1.2.840.10008.1.2.1.99",
  BIG: "1.2.840.10008.1.2.2",
  RLE: "1.2.840.10008.1.2.5",
  JPEG_BASELINE: "1.2.840.10008.1.2.4.50",
  JPEG_EXTENDED: "1.2.840.10008.1.2.4.51",
  JPEG_LOSSLESS: "1.2.840.10008.1.2.4.57",
  JPEG_LOSSLESS_SV1: "1.2.840.10008.1.2.4.70",
  JPEG_LS: "1.2.840.10008.1.2.4.80",
  JPEG_LS_NEAR: "1.2.840.10008.1.2.4.81",
  J2K_LOSSLESS: "1.2.840.10008.1.2.4.90",
  J2K: "1.2.840.10008.1.2.4.91",
  HTJ2K_LOSSLESS: "1.2.840.10008.1.2.4.201",
  HTJ2K_RPCL: "1.2.840.10008.1.2.4.202",
  HTJ2K: "1.2.840.10008.1.2.4.203",
};
const LONG_VR = new Set(["OB", "OD", "OF", "OL", "OV", "OW", "SQ", "UC", "UR", "UT", "UN", "SV", "UV"]);
// The tags read here (group 0028 and a few others), for implicit-VR files.
const WANTED = {
  0x00080060: ["CS", "Modality"], 0x0008103e: ["LO", "SeriesDescription"],
  0x00280002: ["US", "SamplesPerPixel"], 0x00280004: ["CS", "PhotometricInterpretation"],
  0x00280006: ["US", "PlanarConfiguration"], 0x00280008: ["IS", "NumberOfFrames"],
  0x00280010: ["US", "Rows"], 0x00280011: ["US", "Columns"],
  0x00280100: ["US", "BitsAllocated"], 0x00280101: ["US", "BitsStored"],
  0x00280103: ["US", "PixelRepresentation"],
  0x00281050: ["DS", "WindowCenter"], 0x00281051: ["DS", "WindowWidth"],
  0x00281052: ["DS", "RescaleIntercept"], 0x00281053: ["DS", "RescaleSlope"],
  0x00281056: ["CS", "VOILUTFunction"],
};
const PIXEL_DATA = 0x7fe00010;
const UNDEFINED = 0xffffffff;

export class DicomError extends Error {}

export function isDicom(name, bytes) {
  const n = (name || "").toLowerCase();
  if (n.endsWith(".dcm") || n.endsWith(".dicom")) return true;
  return bytes.length >= 132 && bytes[128] === 0x44 && bytes[129] === 0x49 && bytes[130] === 0x43 && bytes[131] === 0x4d;
}

// ------------------------------------------------------------------ parsing
class Reader {
  constructor(bytes, little, explicit) {
    this.b = bytes; this.v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.little = little; this.explicit = explicit; this.p = 0;
  }
  u16() { const x = this.v.getUint16(this.p, this.little); this.p += 2; return x; }
  u32() { const x = this.v.getUint32(this.p, this.little); this.p += 4; return x; }
  ascii(n) { let s = ""; for (let i = 0; i < n; i++) s += String.fromCharCode(this.b[this.p + i]); this.p += n; return s; }
  // -> {tag, vr, len, start}
  header() {
    const g = this.u16(), e = this.u16();
    const tag = ((g << 16) | e) >>> 0;
    if (g === 0xfffe) return { tag, vr: null, len: this.u32(), start: this.p };
    let vr, len;
    if (this.explicit) {
      vr = this.ascii(2);
      if (LONG_VR.has(vr)) { this.p += 2; len = this.u32(); } else len = this.u16();
    } else {
      vr = WANTED[tag] ? WANTED[tag][0] : (tag === PIXEL_DATA ? "OW" : "UN");
      len = this.u32();
    }
    return { tag, vr, len, start: this.p };
  }
}

// Skips a sequence / item with undefined length (explicit VR "UN" content is
// implicit little endian, per PS3.5 6.2.2).
function skipUndefined(r) {
  for (;;) {
    if (r.p + 8 > r.b.length) throw new DicomError("The DICOM file ends inside a sequence (it may be truncated).");
    const h = r.header();
    if (h.tag === 0xfffee0dd || h.tag === 0xfffee00d) return; // sequence / item delimiter
    if (h.len === UNDEFINED) skipUndefined(r); else r.p += h.len;
  }
}

function readValue(r, vr, len) {
  const start = r.p;
  let out;
  if (vr === "US") out = r.v.getUint16(start, r.little);
  else if (vr === "SS") out = r.v.getInt16(start, r.little);
  else {
    let s = "";
    for (let i = 0; i < len; i++) s += String.fromCharCode(r.b[start + i]);
    out = s.replace(/[\0 ]+$/, "").trim();
  }
  r.p = start + len;
  return out;
}

// Deflated datasets are often padded to an even length: keep what was
// inflated when the stream complains about bytes after its end.
async function inflateRaw(bytes) {
  const reader = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate-raw")).getReader();
  const parts = [];
  try {
    for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); }
  } catch (e) {
    if (!parts.length) throw new DicomError("The compressed DICOM data could not be inflated.");
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

// -> {ts, tags: {Name: value}, pixel: {native: Uint8Array} | {fragments: Uint8Array[], offsets: number[]}, little}
export async function parseDicom(bytes) {
  let p = 0;
  if (bytes.length >= 132 && String.fromCharCode(...bytes.subarray(128, 132)) === "DICM") p = 132;
  // File meta (group 0002): explicit VR little endian.
  let ts = TS.IMPLICIT;
  const meta = new Reader(bytes, true, true);
  meta.p = p;
  if (p === 132) {
    while (meta.p + 8 <= bytes.length && meta.v.getUint16(meta.p, true) === 0x0002) {
      const h = meta.header();
      if (h.tag === 0x00020010) ts = readValue(meta, "UI", h.len).replace(/\0/g, "").trim();
      else meta.p += h.len;
    }
  } else {
    // No preamble and no meta header: work out the encoding from the bytes.
    if (bytes.length < 8) throw new DicomError("This does not look like a DICOM file.");
    const le = meta.v.getUint16(0, true), be = meta.v.getUint16(0, false);
    const vrLike = /^[A-Z]{2}$/.test(String.fromCharCode(bytes[4], bytes[5]));
    if (le === 0x0008 || le === 0x0002) ts = vrLike ? TS.EXPLICIT : TS.IMPLICIT;
    else if (be === 0x0008 && vrLike) ts = TS.BIG;
    else throw new DicomError("This does not look like a DICOM file.");
  }
  let body = bytes.subarray(meta.p);
  if (ts === TS.DEFLATED) body = await inflateRaw(body);
  const little = ts !== TS.BIG;
  // Some writers declare one VR encoding and use the other: trust the bytes
  // of the first element (pydicom does the same).
  let explicit = ts !== TS.IMPLICIT;
  if (body.length >= 6) {
    const looksExplicit = /^[A-Z]{2}$/.test(String.fromCharCode(body[4], body[5]));
    if (looksExplicit !== explicit) explicit = looksExplicit;
  }
  const r = new Reader(body, little, explicit);
  const tags = {};
  let pixel = null;
  while (r.p + 8 <= body.length) {
    const h = r.header();
    if (h.tag === PIXEL_DATA) {
      if (h.len === UNDEFINED) {
        const fragments = [];
        let bot = null;
        for (;;) {
          const it = r.header();
          if (it.tag === 0xfffee0dd) break;
          if (it.tag !== 0xfffee000) throw new DicomError("Damaged compressed pixel data.");
          const frag = body.subarray(r.p, r.p + it.len);
          r.p += it.len;
          if (bot === null) bot = frag; else fragments.push(frag);
        }
        const offsets = [];
        if (bot && bot.length >= 4) {
          const v = new DataView(bot.buffer, bot.byteOffset, bot.byteLength);
          for (let i = 0; i + 4 <= bot.length; i += 4) offsets.push(v.getUint32(i, true));
        }
        pixel = { fragments, offsets };
      } else {
        pixel = { native: body.subarray(r.p, r.p + h.len), vr: h.vr };
        r.p += h.len;
      }
      break;
    }
    if (h.len === UNDEFINED) { skipUndefined(r); continue; }
    if (r.p + h.len > body.length) break;
    const w = WANTED[h.tag];
    if (w) tags[w[1]] = readValue(r, w[0], h.len);
    else r.p += h.len;
  }
  return { ts, tags, pixel, little };
}

// ------------------------------------------------------------------ decoders
function rleDecodeFrame(frame, rows, cols, spp, bitsAllocated) {
  const v = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
  const nseg = v.getUint32(0, true);
  const bytesPer = bitsAllocated / 8;
  if (nseg !== spp * bytesPer) throw new DicomError("Damaged RLE pixel data.");
  const n = rows * cols;
  const out = new Uint8Array(n * spp * bytesPer); // little endian, planar by sample
  for (let s = 0; s < nseg; s++) {
    const start = v.getUint32(4 + 4 * s, true);
    const end = s + 1 < nseg ? v.getUint32(8 + 4 * s, true) : frame.length;
    const sample = Math.floor(s / bytesPer), byteIdx = bytesPer - 1 - (s % bytesPer); // segment 0 = MSB
    const seg = new Uint8Array(n);
    let i = start, o = 0;
    while (i < end && o < n) {
      const c = frame[i++];
      if (c < 128) { const k = c + 1; seg.set(frame.subarray(i, i + k), o); i += k; o += k; }
      else if (c > 128) { const k = 257 - c; seg.fill(frame[i++], o, o + k); o += k; }
    }
    for (let px = 0; px < n; px++) out[(sample * n + px) * bytesPer + byteIdx] = seg[px];
  }
  return { bytes: out, planar: true, little: true };
}

let codecCache = {};
async function loadEmscripten(pkg, file) {
  const base = `${CDN}${pkg}/dist/`;
  const res = await fetch(base + file);
  if (!res.ok) throw new DicomError("Could not download the decoder for this compressed DICOM file. Check the connection and try again.");
  const module = { exports: {} };
  new Function("module", "exports", await res.text())(module, module.exports);
  const factory = module.exports.default || module.exports;
  return factory({ locateFile: (f) => base + f });
}

export const defaultCodecs = {
  async lossless() {
    return codecCache.lossless ||= await import(`${CDN}jpeg-lossless-decoder-js@2.1.2/release/lossless.js`);
  },
  async charls() {
    return codecCache.charls ||= await loadEmscripten("@cornerstonejs/codec-charls@1.2.7", "charlswasm_decode.js");
  },
  async openjpeg() {
    return codecCache.openjpeg ||= await loadEmscripten("@cornerstonejs/codec-openjpeg@1.3.6", "openjpegwasm_decode.js");
  },
  async jpeg(bytes) { // 8-bit baseline JPEG through the browser -> RGBA
    const bmp = await createImageBitmap(new Blob([bytes], { type: "image/jpeg" }), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
    const c = new OffscreenCanvas(bmp.width, bmp.height);
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(bmp, 0, 0);
    bmp.close();
    return { w: c.width, h: c.height, rgba: ctx.getImageData(0, 0, c.width, c.height).data };
  },
};

function wasmDecode(codec, Klass, frame) {
  const d = new codec[Klass]();
  try {
    d.getEncodedBuffer(frame.length).set(frame);
    d.decode();
    const fi = d.getFrameInfo();
    return { bytes: new Uint8Array(d.getDecodedBuffer()), fi };
  } finally { d.delete(); }
}

function frameBytes(pixel, k, n) {
  const { fragments, offsets } = pixel;
  if (n === 1) {
    if (fragments.length === 1) return fragments[0];
    const total = fragments.reduce((a, f) => a + f.length, 0);
    const out = new Uint8Array(total);
    let o = 0;
    for (const f of fragments) { out.set(f, o); o += f.length; }
    return out;
  }
  if (fragments.length === n) return fragments[k];
  if (offsets.length === n) {
    // Group fragments by the basic offset table (offsets count item headers too).
    let pos = 0;
    const parts = [];
    const lo = offsets[k], hi = k + 1 < n ? offsets[k + 1] : Infinity;
    for (const f of fragments) { if (pos >= lo && pos < hi) parts.push(f); pos += f.length + 8; }
    return frameBytes({ fragments: parts, offsets: [] }, 0, 1);
  }
  throw new DicomError("This multi-frame compressed DICOM file cannot be split into frames here. Export the slice as PNG or JPG.");
}

const UNSUPPORTED = "This DICOM file uses a compression this demo cannot read";

// -> {values: Float64Array|Int32Array (one sample) or rgb Uint8Array (3), w, h, spp}
async function decodeFrame(d, k, n, codecs) {
  const t = d.tags;
  const rows = t.Rows, cols = t.Columns, spp = t.SamplesPerPixel || 1;
  const ba = t.BitsAllocated, bs = t.BitsStored || ba, signed = t.PixelRepresentation === 1;
  let px; // {bytes, planar, little} for native-like data, or values directly
  if (!d.pixel) throw new DicomError("This DICOM file holds no image (no pixel data).");
  if (d.pixel.native) {
    const native = d.pixel.native, n1 = rows * cols;
    if (ba === 1) { // bit-packed, least significant bit first, frames back to back
      const values = new Float64Array(n1);
      for (let i = 0, bit = k * n1; i < n1; i++, bit++) values[i] = (native[bit >> 3] >> (bit & 7)) & 1;
      return { values, w: cols, h: rows, spp: 1 };
    }
    const ybr422 = spp === 3 && t.PhotometricInterpretation === "YBR_FULL_422";
    const frameLen = ybr422 ? n1 * 2 : n1 * spp * (ba / 8);
    let bytes = native.subarray(k * frameLen, (k + 1) * frameLen);
    if (bytes.length < frameLen) throw new DicomError("The DICOM pixel data is shorter than the image size says (the file may be truncated).");
    if (!d.little && ba === 8 && d.pixel.vr === "OW") { // 8-bit data in big-endian 16-bit words
      const sw = new Uint8Array(native.length);
      for (let i = 0; i + 1 < native.length; i += 2) { sw[i] = native[i + 1]; sw[i + 1] = native[i]; }
      bytes = sw.subarray(k * frameLen, (k + 1) * frameLen);
    }
    if (ybr422) { // Y0 Y1 Cb Cr for each pair of pixels
      const rgb = new Uint8Array(n1 * 3);
      for (let i = 0; i < n1; i += 2) {
        const o = i * 2, cb = bytes[o + 2], cr = bytes[o + 3];
        rgb.set([bytes[o], cb, cr], 3 * i);
        if (i + 1 < n1) rgb.set([bytes[o + 1], cb, cr], 3 * i + 3);
      }
      ybrToRgb(rgb);
      return { rgb, w: cols, h: rows, spp: 3 };
    }
    px = { bytes, planar: t.PlanarConfiguration === 1, little: d.little };
  } else {
    const frame = frameBytes(d.pixel, k, n);
    if (d.ts === TS.RLE) px = rleDecodeFrame(frame, rows, cols, spp, ba);
    else if (d.ts === TS.JPEG_LOSSLESS || d.ts === TS.JPEG_LOSSLESS_SV1) {
      const L = await codecs.lossless();
      const dec = new L.Decoder();
      const out = dec.decode(frame.buffer.slice(frame.byteOffset, frame.byteOffset + frame.byteLength), 0, frame.byteLength, ba > 8 ? 2 : 1);
      px = { bytes: new Uint8Array(out.buffer, out.byteOffset, out.byteLength), planar: false, little: true };
    } else if (d.ts === TS.JPEG_LS || d.ts === TS.JPEG_LS_NEAR) {
      const { bytes } = wasmDecode(await codecs.charls(), "JpegLSDecoder", frame);
      px = { bytes, planar: false, little: true };
    } else if ([TS.J2K, TS.J2K_LOSSLESS, TS.HTJ2K, TS.HTJ2K_LOSSLESS, TS.HTJ2K_RPCL].includes(d.ts)) {
      const { bytes } = wasmDecode(await codecs.openjpeg(), "J2KDecoder", frame);
      px = { bytes, planar: false, little: true };
    } else if ((d.ts === TS.JPEG_BASELINE || d.ts === TS.JPEG_EXTENDED) && ba === 8) {
      const img = await codecs.jpeg(frame);
      if (spp === 3) {
        const rgb = new Uint8Array(rows * cols * 3);
        for (let i = 0; i < rows * cols; i++) { rgb[3 * i] = img.rgba[4 * i]; rgb[3 * i + 1] = img.rgba[4 * i + 1]; rgb[3 * i + 2] = img.rgba[4 * i + 2]; }
        return { rgb, w: cols, h: rows, spp: 3 };
      }
      const values = new Float64Array(rows * cols);
      for (let i = 0; i < values.length; i++) values[i] = img.rgba[4 * i];
      return { values, w: cols, h: rows, spp: 1 };
    } else {
      throw new DicomError(`${UNSUPPORTED} (transfer syntax ${d.ts}). Export the slice as PNG or JPG in a DICOM viewer and open that.`);
    }
  }
  const n1 = rows * cols;
  if (spp === 3) {
    if (ba !== 8) throw new DicomError("16-bit colour DICOM images are not supported.");
    const rgb = new Uint8Array(n1 * 3);
    for (let i = 0; i < n1; i++) for (let c = 0; c < 3; c++) rgb[3 * i + c] = px.planar ? px.bytes[c * n1 + i] : px.bytes[3 * i + c];
    const pi = t.PhotometricInterpretation;
    // JPEG 2000 decoders undo their own colour transform (YBR_RCT / YBR_ICT).
    if (pi === "YBR_FULL" && d.pixel.native) ybrToRgb(rgb);
    else if (!(pi === "RGB" || pi === "YBR_RCT" || pi === "YBR_ICT" || (!d.pixel.native && pi.startsWith("YBR")))) throw new DicomError(`Colour DICOM images in ${t.PhotometricInterpretation} are not supported.`);
    return { rgb, w: cols, h: rows, spp: 3 };
  }
  const values = new Float64Array(n1);
  const bv = new DataView(px.bytes.buffer, px.bytes.byteOffset, px.bytes.byteLength);
  const mask = bs >= 32 ? 0xffffffff : (2 ** bs) - 1;
  for (let i = 0; i < n1; i++) {
    let x;
    if (ba === 8) x = px.bytes[i];
    else if (ba === 16) x = bv.getUint16(2 * i, px.little);
    else if (ba === 32) x = bv.getUint32(4 * i, px.little);
    else throw new DicomError(`DICOM images with ${ba} bits per pixel are not supported.`);
    x = ba === 32 ? x : x & mask;
    if (signed && x >= 2 ** (bs - 1)) x -= 2 ** bs;
    values[i] = x;
  }
  return { values, w: cols, h: rows, spp: 1 };
}

// pydicom's YBR_FULL -> RGB (ITU-R BT.601 full range), rounded and clipped.
function ybrToRgb(a) {
  for (let i = 0; i < a.length; i += 3) {
    const y = a[i], cb = a[i + 1] - 128, cr = a[i + 2] - 128;
    a[i] = Math.min(255, Math.max(0, Math.round(y + 1.402 * cr)));
    a[i + 1] = Math.min(255, Math.max(0, Math.round(y - 0.344136 * cb - 0.714136 * cr)));
    a[i + 2] = Math.min(255, Math.max(0, Math.round(y + 1.772 * cb)));
  }
}

// ------------------------------------------------------------------ to gray
function firstNumber(s) {
  if (s === undefined || s === null || s === "") return null;
  const x = parseFloat(String(s).split("\\")[0]);
  return Number.isFinite(x) ? x : null;
}

export function applyWindow(v, c, w, fn) {
  const f = (fn || "LINEAR").toUpperCase();
  if (f === "SIGMOID") return 255.0 / (1.0 + Math.exp(-4.0 * (v - c) / w));
  if (f === "LINEAR_EXACT") {
    if (v <= c - w / 2) return 0.0;
    if (v > c + w / 2) return 255.0;
    return ((v - c) / w + 0.5) * 255.0;
  }
  if (v <= c - 0.5 - (w - 1) / 2) return 0.0;
  if (v > c - 0.5 + (w - 1) / 2) return 255.0;
  return ((v - (c - 0.5)) / (w - 1) + 0.5) * 255.0;
}

export function windowOf(tags) {
  const c = firstNumber(tags.WindowCenter), w = firstNumber(tags.WindowWidth);
  if (c === null || w === null) return null;
  const f = (tags.VOILUTFunction || "LINEAR").toUpperCase();
  if ((f === "LINEAR" && w < 1) || w <= 0) return null;
  return [c, w];
}

export function toGray(values, w, h, { slope = 1, intercept = 0, window = null, fn = "LINEAR", monochrome1 = false } = {}) {
  const n = w * h;
  const v = new Float64Array(n);
  for (let i = 0; i < n; i++) v[i] = values[i] * slope + intercept;
  const out = new Uint8Array(n);
  let mn = Infinity, mx = -Infinity;
  if (!window) for (let i = 0; i < n; i++) { if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i]; }
  for (let i = 0; i < n; i++) {
    let y = window ? applyWindow(v[i], window[0], window[1], fn) : (mx > mn ? (v[i] - mn) / (mx - mn) * 255.0 : 0);
    if (monochrome1) y = 255.0 - y;
    out[i] = Math.min(255, Math.max(0, Math.floor(y + 0.5)));
  }
  return { w, h, data: out };
}

// -> {gray: {w,h,data}, rgb (Uint8Array, colour files only), info}
export async function dicomToGray(buffer, { frame = null, codecs = defaultCodecs } = {}) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  let d;
  try { d = await parseDicom(bytes); } catch (e) {
    if (e instanceof DicomError) throw e;
    throw new DicomError("This DICOM file could not be read (it may be damaged or truncated).");
  }
  const t = d.tags;
  if (!d.pixel || !t.Rows || !t.Columns) throw new DicomError("This DICOM file holds no image (it may be a report, a DICOMDIR index or a structured document).");
  const n = parseInt(t.NumberOfFrames || "1", 10) || 1;
  const k = frame === null ? Math.floor(n / 2) : frame;
  if (k < 0 || k >= n) throw new DicomError(`Frame ${k} is out of range: the file has ${n} frame(s).`);
  const photometric = t.PhotometricInterpretation || "MONOCHROME2";
  const info = { frames: n, frame: k, modality: t.Modality || "", series: t.SeriesDescription || "",
    photometric, rows: t.Rows, columns: t.Columns, transfer_syntax: d.ts, window: null, colour: false };
  let f;
  try { f = await decodeFrame(d, k, n, codecs); } catch (e) {
    if (e instanceof DicomError) throw e;
    throw new DicomError(`The image in this DICOM file could not be decoded (${e && e.message ? e.message : e}). Export the slice as PNG or JPG and open that.`);
  }
  if (f.spp === 3) {
    info.colour = true;
    const g = new Uint8Array(f.w * f.h);
    for (let i = 0; i < g.length; i++) {
      g[i] = (19595 * f.rgb[3 * i] + 38470 * f.rgb[3 * i + 1] + 7471 * f.rgb[3 * i + 2] + 0x8000) >> 16;
    }
    return { gray: { w: f.w, h: f.h, data: g }, rgb: f.rgb, info };
  }
  const win = windowOf(t);
  info.window = win;
  const slope = firstNumber(t.RescaleSlope) || 1, intercept = firstNumber(t.RescaleIntercept) || 0;
  const gray = toGray(f.values, f.w, f.h, { slope, intercept, window: win, fn: t.VOILUTFunction || "LINEAR",
    monochrome1: photometric === "MONOCHROME1" });
  return { gray, rgb: null, info };
}
