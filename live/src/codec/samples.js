// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// The face-sample dictionary: "the codec that remembers you".
//
// Borrowed from music samplers: instead of synthesising every sound from scratch, a sampler
// stores a few real recordings and pitch-shifts the nearest one. Here the "recordings" are
// real patches of the caller's face (mouth open, smile, eyes closed, head turned...). The
// receiver always bends the *nearest* real sample, so teeth, smiles and closed eyes are the
// caller's own pixels rather than invented ones. Sender and receiver keep the same list, so
// which sample to use is never transmitted; a new sample is sent only when the sender sees
// an expression far from everything already sent, so the cost falls as the call goes on
// (an LZ77-style adaptive dictionary, applied to faces).

import { PHOTO, KEYPOINTS, GLOBAL_CHANNELS } from './photoProfile.js';

export const MAX_SAMPLES = 24;
export const ADD_DISTANCE = 0.3; // expression change (eye-distance units) worth a new sample

// Eyelids matter more than their size suggests: a blink is small in pixels but obvious to people.
const WEIGHT = new Float32Array(PHOTO.N);
KEYPOINTS.forEach((k, m) => {
  const w = [160, 159, 158, 145, 387, 386, 385, 374].includes(k) ? 3 : k === 468 || k === 473 ? 0.5 : 1;
  WEIGHT[GLOBAL_CHANNELS + 2 * m] = w;
  WEIGHT[GLOBAL_CHANNELS + 2 * m + 1] = w;
});

// Expression and out-of-plane head pose; position, roll and scale are handled exactly by the warp.
export function sampleDistance(a, b) {
  let d = 0;
  for (let i = GLOBAL_CHANNELS; i < PHOTO.N; i++) {
    const x = a[i] - b[i];
    d += WEIGHT[i] * x * x;
  }
  const dy = a[4] - b[4], dp = a[5] - b[5];
  return Math.sqrt(d + 4 * (dy * dy + dp * dp));
}

export function nearestSample(samples, values) {
  let best = -1, dist = Infinity;
  for (let k = 0; k < samples.length; k++) {
    const d = sampleDistance(samples[k].values, values);
    if (d < dist) { dist = d; best = k; }
  }
  return { index: best, dist };
}

// Round values to what the stream can carry, so both ends hold identical sample values.
export function quantizeValues(v) {
  const q = new Float32Array(PHOTO.N);
  for (let i = 0; i < PHOTO.N; i++) q[i] = PHOTO.dequantize(i, PHOTO.quantize(i, v[i]));
  return q;
}
