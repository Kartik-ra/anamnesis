// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// One browser runtime for all our networks (ONNX Runtime Web). It works on one network at a time,
// so every run waits its turn here.
import { asset } from '../base.js';
import * as ort from 'onnxruntime-web';

ort.env.wasm.wasmPaths = { wasm: asset('ort-wasm/ort-wasm-simd-threaded.jsep.wasm') }; // the JS glue is bundled
ort.env.wasm.numThreads = 1; // no cross-origin isolation here, so no threads

let last = Promise.resolve();
export function inTurn(work) {
  const r = last.then(work);
  last = r.catch(() => {});
  return r;
}

// True if the file is really there: a development server answers with a web page when it is not.
export async function fileExists(url) {
  const r = await fetch(url, { method: 'HEAD' }).catch(() => null);
  return !!r?.ok && !(r.headers.get('content-type') || '').includes('text/html');
}

export { ort };
