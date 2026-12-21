// File -> pixels, as close to brain_tumor.data.load_grayscale as a browser allows.
// 8-bit images are decoded by the browser without colour management (Pillow
// ignores ICC profiles too). 16-bit grayscale PNGs, which browsers would cut to
// their high byte, are decoded here and scaled by their maximum like Python.
import { rgbaToGray, colourFraction } from "./pipeline.js";
import { isDicom, dicomToGray } from "./dicom.js";

const PHOTOMETRIC = { MONOCHROME1: "inverted grayscale" };

function dicomNote(info) {
  const parts = [`DICOM${info.modality ? ` ${info.modality}` : ""}`];
  if (info.frames > 1) parts.push(`frame ${info.frame + 1} of ${info.frames} (the middle one)`);
  parts.push(info.window ? `the file's window (centre ${+info.window[0].toFixed(1)}, width ${+info.window[1].toFixed(1)})`
    : info.colour ? "colour" : "scaled from its darkest to its brightest value");
  if (PHOTOMETRIC[info.photometric]) parts.push(PHOTOMETRIC[info.photometric]);
  return `${parts.join(", ")}. The models were trained on PNG and JPG exports, so results on DICOM files are not validated`;
}

async function inflate(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function paeth(a, b, c) {
  const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

// 16-bit grayscale, non-interlaced PNG -> {w, h, data: Uint8Array} or null if not that kind.
export async function decodePng16Gray(buf) {
  const b = new Uint8Array(buf);
  const sig = [137, 80, 78, 71, 13, 10, 26, 10];
  if (b.length < 33 || sig.some((v, i) => b[i] !== v)) return null;
  const dv = new DataView(buf);
  let pos = 8, w = 0, h = 0, idat = [];
  while (pos + 8 <= b.length) {
    const len = dv.getUint32(pos), type = String.fromCharCode(...b.subarray(pos + 4, pos + 8));
    const body = b.subarray(pos + 8, pos + 8 + len);
    if (type === "IHDR") {
      w = dv.getUint32(pos + 8); h = dv.getUint32(pos + 12);
      const depth = body[8], ctype = body[9], interlace = body[12];
      if (depth !== 16 || ctype !== 0 || interlace !== 0) return null;
    } else if (type === "IDAT") idat.push(body);
    else if (type === "IEND") break;
    pos += 12 + len;
  }
  if (!w || !idat.length) return null;
  const raw = await inflate(new Uint8Array(await new Blob(idat).arrayBuffer()));
  const stride = w * 2, out = new Uint8Array(stride * h);
  let prev = new Uint8Array(stride);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (stride + 1)], line = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    const cur = out.subarray(y * stride, (y + 1) * stride);
    for (let x = 0; x < stride; x++) {
      const a = x >= 2 ? cur[x - 2] : 0, up = prev[x], c = x >= 2 ? prev[x - 2] : 0;
      const v = line[x];
      cur[x] = (f === 0 ? v : f === 1 ? v + a : f === 2 ? v + up : f === 3 ? v + ((a + up) >> 1) : v + paeth(a, up, c)) & 255;
    }
    prev = cur;
  }
  const vals = new Float64Array(w * h);
  let peak = 0;
  for (let i = 0; i < vals.length; i++) { vals[i] = (out[2 * i] << 8) | out[2 * i + 1]; if (vals[i] > peak) peak = vals[i]; }
  const data = new Uint8Array(w * h);
  if (peak > 0) for (let i = 0; i < data.length; i++) data[i] = Math.trunc(Math.min(255, (vals[i] / peak) * 255.0));
  return { w, h, data };
}

// -> {gray, colour, rgba (for display), w, h, note}
export async function decodeFile(file) {
  const buf = await file.arrayBuffer();
  const name = (file.name || "").toLowerCase();
  const head = new Uint8Array(buf, 0, Math.min(buf.byteLength, 132));
  if (isDicom(name, head)) {
    const { gray, rgb, info } = await dicomToGray(buf);
    const { w, h } = gray;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      if (rgb) rgba.set([rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2], 255], 4 * i);
      else rgba.set([gray.data[i], gray.data[i], gray.data[i], 255], 4 * i);
    }
    return { gray, colour: rgb ? colourFraction(rgba, w, h) : 0, rgba, w, h, note: dicomNote(info), dicom: info };
  }
  if (name.endsWith(".heic") || name.endsWith(".heif")) {
    throw new Error("HEIC photos (the iPhone default) cannot be read by most browsers. "
      + "Convert the photo to JPG first, or take a screenshot of the slice and open that.");
  }
  const g16 = await decodePng16Gray(buf);
  if (g16) {
    const rgba = new Uint8ClampedArray(g16.w * g16.h * 4);
    for (let i = 0; i < g16.data.length; i++) rgba.set([g16.data[i], g16.data[i], g16.data[i], 255], i * 4);
    return { gray: g16, colour: 0, rgba, w: g16.w, h: g16.h, note: "16-bit PNG, scaled by its maximum" };
  }
  let bmp;
  try {
    bmp = await createImageBitmap(new Blob([buf]), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  } catch {
    throw new Error(`“${file.name || "This file"}” could not be read as an image. Use a PNG or JPG of one MRI slice.`);
  }
  const { width: w, height: h } = bmp;
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  const rgba = ctx.getImageData(0, 0, w, h).data;
  return { gray: rgbaToGray(rgba, w, h), colour: colourFraction(rgba, w, h), rgba, w, h, note: "" };
}
