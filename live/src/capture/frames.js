// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Small helpers for camera frames, shared by the one-tab demo (main.js) and the two-device call.

// Normalised face points to pixels.
export const toFrame = (L, W, H) => {
  const out = new Float32Array(L.length);
  for (let i = 0; i < L.length; i += 3) {
    out[i] = L[i] * W;
    out[i + 1] = L[i + 1] * H;
    out[i + 2] = L[i + 2] * W;
  }
  return out;
};

// x and y only, rounded to the quarter pixels that are sent.
export const xyOf = (L3) => {
  const out = new Float32Array((L3.length / 3) * 2);
  for (let i = 0, j = 0; i < L3.length; i += 3, j += 2) {
    out[j] = Math.round(L3[i] * 4) / 4;
    out[j + 1] = Math.round(L3[i + 1] * 4) / 4;
  }
  return out;
};

export const jpeg = (canvas, q) => new Promise((res) => canvas.toBlob(res, 'image/jpeg', q));

// The part of a frame a face sample needs: the face plus the hair and neck ring the mesh bends.
export function patchBox(model, xy, W, H) {
  const src = model.sourcePositions(xy);
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let j = 0; j < model.nV; j++) {
    if (model.kind[j] === 3) continue;
    x0 = Math.min(x0, src[j * 2]); x1 = Math.max(x1, src[j * 2]);
    y0 = Math.min(y0, src[j * 2 + 1]); y1 = Math.max(y1, src[j * 2 + 1]);
  }
  x0 = Math.max(0, Math.floor(x0 - 6)); y0 = Math.max(0, Math.floor(y0 - 6));
  x1 = Math.min(W, Math.ceil(x1 + 6)); y1 = Math.min(H, Math.ceil(y1 + 6));
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}
