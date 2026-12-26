// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// The realistic live face: the browser must compute exactly what the Python code computes.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { FACE, faceBox, facePoints } from '../codec/faceProfile.js';
import { SemanticEncoder } from '../codec/encoder.js';
import { SemanticDecoder } from '../codec/decoder.js';
import { motionOk } from './wire.js';
import { DelayMeter } from './delay.js';

const py = JSON.parse(readFileSync(new URL('./faceCheck.json', import.meta.url))); // written by the Python code

test('69 numbers give the same key points and the same bytes as in Python', () => {
  facePoints(py.v, py.kp).forEach((x, i) => assert.ok(Math.abs(x - py.kd[i]) < 1e-4, `point ${i}`));
  py.v.forEach((x, i) => assert.ok(Math.abs(FACE.quantize(i, x) - py.q[i]) <= 1, `number ${i}`));
  [0, 3, 5, 6].forEach((c, i) => {
    assert.ok(Math.abs(FACE.MIN[c] - py.lo[i]) < 1e-3);
    assert.ok(Math.abs(FACE.MAX[c] - py.hi[i]) < 1e-3);
  });
});

test('the face square stays inside the picture', () => {
  for (const [x, y, w] of [[320, 240, 120], [30, 30, 100], [620, 460, 200], [320, 240, 500]]) {
    const L = new Float32Array(478 * 3);
    for (let i = 0; i < 478; i++) { L[i * 3] = x + (w / 2) * Math.cos(i); L[i * 3 + 1] = y + 0.65 * w * Math.sin(i); }
    const b = faceBox(L, 640, 480);
    assert.ok(b.x >= 0 && b.y >= 0 && b.x + b.side <= 640 && b.y + b.side <= 480 && b.side > 0);
  }
});

test('the 69 numbers travel through packets', () => {
  const enc = new SemanticEncoder({ profile: FACE }), dec = new SemanticDecoder();
  let out, bytes = 0;
  const at = (k) => Float32Array.from(py.v, (x, i) => x + (i < 3 ? 5 : 0.02) * Math.sin(k * 0.1 + i));
  for (let k = 0; k < 60; k++) {
    const p = enc.step(at(k), k * 83);
    if (p) { assert.ok(motionOk(p)); bytes += p.length; dec.onPacket(p, k * 83 + 40); }
    for (let j = 0; j < 5; j++) out = dec.frame(k * 83 + 40 + j * 16, 0.016);
  }
  const want = at(59);
  assert.ok(out.length === 69 && bytes > 0);
  for (let i = 0; i < 69; i++) assert.ok(Math.abs(out[i] - want[i]) < (i < 3 ? 1.5 : i < 6 ? 0.03 : 0.012), `number ${i}: ${out[i]} ${want[i]}`);
});

test('the delay meter finds the delay although the two clocks differ', () => {
  const m = new DelayMeter(), skew = 123456;
  for (let k = 0; k < 10; k++) { const t = 1000 + k * 500, up = 10 + (k % 3) * 20, down = 10 + (k % 4) * 15; m.pong(t, t + up + skew, t + up + down); }
  for (let k = 0; k < 20; k++) { m.packet(5000 + k * 80 + skew); m.shown(5000 + k * 80 + 150, 0); m.shown(5000 + k * 80 + 170, 0); }
  assert.equal(m.median(), 150);
  assert.equal(new DelayMeter().median(), null);
});
