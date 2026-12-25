// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// The trained cartoon network (kaggle/toon_student): a 4.4 M-parameter U-Net that learned to copy
// SD-Turbo's film-style cartoon in one pass. It runs on the SENDER's device (WebGPU, else WASM),
// on the key photo and on every face sample, so the receiver only ever gets cartoon pictures,
// and they keep the real face's shape: the live mouth, teeth and expressions come through.
import { asset } from '../base.js';
import * as ort from 'onnxruntime-web';

const MODEL_URL = asset('models/toon_student.onnx');
ort.env.wasm.wasmPaths = { wasm: asset('ort-wasm/ort-wasm-simd-threaded.jsep.wasm') }; // the JS glue is bundled
ort.env.wasm.numThreads = 1; // no cross-origin isolation here, so no threads

let session = null, loading = null, backend = '';

export function toonNetReady() {
  return !!session;
}
export function toonNetBackend() {
  return backend;
}

// Resolves to true when the model is loaded, false when it is missing or cannot run here.
export function loadToonNet() {
  if (!loading) {
    loading = (async () => {
      const head = await fetch(MODEL_URL, { method: 'HEAD' }).catch(() => null);
      if (!head || !head.ok) return false;
      for (const ep of navigator.gpu ? ['webgpu', 'wasm'] : ['wasm']) {
        try {
          session = await ort.InferenceSession.create(MODEL_URL, { executionProviders: [ep] });
          backend = ep;
          return true;
        } catch (e) {
          console.warn('toon net:', ep, 'failed', e);
        }
      }
      return false;
    })();
  }
  return loading;
}

// Cartoon of a picture, same size. The network is fully convolutional; sizes are padded to /16.
export async function stylize(src, W, H) {
  if (!session) throw new Error('toon net not loaded');
  const w = Math.ceil(W / 16) * 16, h = Math.ceil(H / 16) * 16;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(src, 0, 0, W, H);
  if (w > W) g.drawImage(c, W - 1, 0, 1, H, W, 0, w - W, H); // repeat the edge into the padding
  if (h > H) g.drawImage(c, 0, H - 1, w, 1, 0, H, w, h - H);
  const px = g.getImageData(0, 0, w, h).data;
  const n = w * h, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    x[i] = px[i * 4] / 255;
    x[n + i] = px[i * 4 + 1] / 255;
    x[2 * n + i] = px[i * 4 + 2] / 255;
  }
  const out = await session.run({ image: new ort.Tensor('float32', x, [1, 3, h, w]) });
  const y = out.cartoon.data;
  const img = g.createImageData(w, h);
  for (let i = 0; i < n; i++) {
    img.data[i * 4] = y[i] * 255;
    img.data[i * 4 + 1] = y[n + i] * 255;
    img.data[i * 4 + 2] = y[2 * n + i] * 255;
    img.data[i * 4 + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  const r = document.createElement('canvas');
  r.width = W;
  r.height = H;
  r.getContext('2d').drawImage(c, 0, 0, W, H, 0, 0, W, H);
  return r;
}
