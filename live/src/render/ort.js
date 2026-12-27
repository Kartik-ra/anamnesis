// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// One browser runtime for all our networks (ONNX Runtime Web). It works on one network at a time,
// so every run waits its turn here.
import { asset } from '../base.js';
import * as ort from 'onnxruntime-web';

ort.env.wasm.wasmPaths = { wasm: asset('ort-wasm/ort-wasm-simd-threaded.jsep.wasm') }; // the JS glue is bundled
ort.env.webgpu.powerPreference = 'high-performance'; // the fast graphics chip, on a computer that has two
ort.env.wasm.numThreads = 1; // no cross-origin isolation here, so no threads

let last = Promise.resolve();
export function inTurn(work) {
  const r = last.then(work);
  last = r.catch(() => {});
  return r;
}

export { fileExists } from './faceFiles.js';
export { ort };
