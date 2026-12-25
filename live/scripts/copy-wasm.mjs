// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Copies the MediaPipe WASM runtime into public/ so the app works offline.
import { cpSync, existsSync, mkdirSync } from 'node:fs';
const src = 'node_modules/@mediapipe/tasks-vision/wasm';
const dst = 'public/mediapipe-wasm';
if (existsSync(src)) {
  mkdirSync(dst, { recursive: true });
  cpSync(src, dst, { recursive: true });
  console.log('copied MediaPipe wasm to', dst);
}

// The face-api age/gender model (MIT), used once per call to pick the cartoon avatar's look.
const fa = 'node_modules/@vladmandic/face-api/model';
if (existsSync(fa)) {
  mkdirSync('public/models/face-api', { recursive: true });
  for (const f of ['age_gender_model-weights_manifest.json', 'age_gender_model.bin']) cpSync(`${fa}/${f}`, `public/models/face-api/${f}`);
  console.log('copied face-api age/gender model');
}

// onnxruntime-web (MIT): runs the trained cartoon network on the sender's device.
const ort = 'node_modules/onnxruntime-web/dist';
if (existsSync(ort)) {
  mkdirSync('public/ort-wasm', { recursive: true });
  for (const f of ['ort-wasm-simd-threaded.jsep.mjs', 'ort-wasm-simd-threaded.jsep.wasm', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'])
    if (existsSync(`${ort}/${f}`)) cpSync(`${ort}/${f}`, `public/ort-wasm/${f}`);
  console.log('copied onnxruntime-web wasm');
}
