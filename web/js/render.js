// Drawing helpers for the viewer: grayscale, Grad-CAM overlay (jet, as in
// brain_tumor/app.py) and the tumor outline in red.

export function grayToImageData(img) {
  const out = new ImageData(img.w, img.h);
  for (let i = 0; i < img.data.length; i++) {
    const v = img.data[i];
    out.data[i * 4] = v; out.data[i * 4 + 1] = v; out.data[i * 4 + 2] = v; out.data[i * 4 + 3] = 255;
  }
  return out;
}

// matplotlib "jet" (LinearSegmentedColormap data)
const JET = {
  r: [[0, 0], [0.35, 0], [0.66, 1], [0.89, 1], [1, 0.5]],
  g: [[0, 0], [0.125, 0], [0.375, 1], [0.64, 1], [0.91, 0], [1, 0]],
  b: [[0, 0.5], [0.11, 1], [0.34, 1], [0.65, 0], [1, 0]],
};
function seg(points, x) {
  for (let i = 1; i < points.length; i++) {
    const [x1, y1] = points[i];
    if (x <= x1) { const [x0, y0] = points[i - 1]; return y0 + ((y1 - y0) * (x - x0)) / (x1 - x0 || 1); }
  }
  return points[points.length - 1][1];
}

export function camOverlay(base, cam, alpha = 0.4) {
  const out = new ImageData(base.w, base.h);
  for (let i = 0; i < base.data.length; i++) {
    const g = base.data[i] / 255, c = cam[i];
    const rgb = [seg(JET.r, c), seg(JET.g, c), seg(JET.b, c)];
    for (let k = 0; k < 3; k++) out.data[i * 4 + k] = Math.round(Math.min(1, (1 - alpha) * g + alpha * rgb[k]) * 255);
    out.data[i * 4 + 3] = 255;
  }
  return out;
}

export function outlineImage(img, mask) {
  const { w, h } = img;
  const out = grayToImageData(img);
  // edge = mask & ~erosion(mask) with the cross structure, border 0
  let edge = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x;
    if (!mask[p]) continue;
    const inner = x > 0 && x < w - 1 && y > 0 && y < h - 1 && mask[p - 1] && mask[p + 1] && mask[p - w] && mask[p + w];
    if (!inner) edge[p] = 1;
  }
  const iters = Math.max(1, Math.floor(Math.min(w, h) / 256));
  for (let it = 0; it < iters; it++) {
    const grown = edge.slice();
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const p = y * w + x;
      if (edge[p]) continue;
      if ((x > 0 && edge[p - 1]) || (x < w - 1 && edge[p + 1]) || (y > 0 && edge[p - w]) || (y < h - 1 && edge[p + w])) grown[p] = 1;
    }
    edge = grown;
  }
  for (let i = 0; i < edge.length; i++) if (edge[i]) out.data.set([255, 40, 40, 255], i * 4);
  return out;
}

export function paint(canvas, imageData) {
  canvas.width = imageData.width;
  canvas.height = imageData.height;
  canvas.getContext("2d").putImageData(imageData, 0, 0);
}
