// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Run with: npm test
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { AVATAR, CHANNELS } from './schema.js';
import { PHOTO, KEYPOINTS, GLOBAL_CHANNELS } from './photoProfile.js';
import { PhotoModel, eulerToMatrix } from './photoModel.js';
import { Predictor, MODE_DR, MODE_HOLD } from './predictor.js';
import { encodeMotion, decodePacket, encodeText, Unwrapper, T_P_PAIRS, T_P_MASK, T_I_FULL } from './packet.js';
import { SemanticEncoder } from './encoder.js';
import { SemanticDecoder } from './decoder.js';

function talkingFace(tMs) {
  const v = Float32Array.from(AVATAR.REST);
  const s = tMs / 1000;
  v[CHANNELS.indexOf('jawOpen')] = 0.3 + 0.25 * Math.sin(s * 9);
  v[CHANNELS.indexOf('mouthSmileLeft')] = 0.4 + 0.1 * Math.sin(s * 0.7);
  v[CHANNELS.indexOf('mouthSmileRight')] = 0.4 + 0.1 * Math.sin(s * 0.7);
  v[CHANNELS.indexOf('yaw')] = 0.2 * Math.sin(s * 0.8);
  v[CHANNELS.indexOf('pitch')] = 0.05 * Math.sin(s * 1.3);
  return v;
}

test('quantisation round trip is exact on the grid', () => {
  for (const P of [AVATAR, PHOTO]) {
    for (let i = 0; i < P.N; i++) assert.equal(P.quantize(i, P.dequantize(i, 137)), 137);
  }
});

test('packets round trip in every format and profile', () => {
  const small = [[3, 10], [24, 200]];
  const p1 = decodePacket(encodeMotion(AVATAR, 5, 1234, MODE_DR, small));
  assert.equal(p1.type, T_P_PAIRS);
  assert.deepEqual(p1.updates, small);
  assert.equal(p1.mode, MODE_DR);
  assert.equal(p1.profile, AVATAR);
  const many = Array.from({ length: 30 }, (_, k) => [k, k * 3]);
  const p2 = decodePacket(encodeMotion(AVATAR, 6, 99, MODE_HOLD, many));
  assert.equal(p2.type, T_P_MASK);
  assert.deepEqual(p2.updates, many);
  const all = Array.from({ length: PHOTO.N }, (_, k) => [k, 255 - (k % 256)]);
  const p3 = decodePacket(encodeMotion(PHOTO, 7, 70000, MODE_DR, all, true));
  assert.equal(p3.type, T_I_FULL);
  assert.equal(p3.profile, PHOTO);
  assert.deepEqual(p3.updates, all);
  const t = decodePacket(encodeText(8, 5, 'hi', 'नमस्ते'));
  assert.equal(t.text, 'नमस्ते');
  assert.equal(t.lang, 'hi');
});

test('timestamps unwrap past 65 seconds', () => {
  const u = new Unwrapper();
  for (let t = 0; t < 200000; t += 777) assert.equal(u.unwrap(t & 0xffff), t);
});

test('with no loss the decoder predictor mirrors the encoder exactly', () => {
  const enc = new SemanticEncoder({ profile: AVATAR });
  const dec = new SemanticDecoder();
  for (let t = 0; t < 10000; t += 80) {
    const pkt = enc.step(talkingFace(t), t);
    if (pkt) dec.onPacket(pkt, t);
    for (let i = 0; i < AVATAR.N; i++) assert.equal(dec.predictor.predict(i, t + 40), enc.mirror.predict(i, t + 40));
  }
});

test('dead reckoning sends fewer bytes than zero-order hold', () => {
  const bytes = (mode) => {
    const enc = new SemanticEncoder({ profile: AVATAR, mode });
    let n = 0;
    for (let t = 0; t < 20000; t += 80) {
      const pkt = enc.step(talkingFace(t), t);
      if (pkt) n += pkt.length;
    }
    return n;
  };
  const dr = bytes(MODE_DR);
  const hold = bytes(MODE_HOLD);
  console.log(`20 s synthetic talker: hold ${hold} B, dead reckoning ${dr} B`);
  assert.ok(dr < hold);
});

test('predictor extrapolation is bounded', () => {
  const p = new Predictor(AVATAR, MODE_DR);
  const jaw = CHANNELS.indexOf('jawOpen');
  p.update(jaw, 0.1, 0);
  p.update(jaw, 0.9, 50);
  assert.ok(p.predict(jaw, 5000) <= 1);
});

// A crude 478-point "face": points on an ellipsoid, with the named landmarks we rely on placed sensibly.
function fakeFace() {
  const pts = new Float32Array(478 * 3);
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < 478; i++) {
    const u = rnd() * Math.PI - Math.PI / 2, v = rnd() * Math.PI * 0.9 - Math.PI * 0.45;
    pts[i * 3] = 200 + 70 * Math.sin(u);
    pts[i * 3 + 1] = 200 + 90 * Math.sin(v);
    pts[i * 3 + 2] = -40 * Math.cos(u) * Math.cos(v);
  }
  const put = (i, x, y, z = -30) => { pts[i * 3] = x; pts[i * 3 + 1] = y; pts[i * 3 + 2] = z; };
  put(33, 165, 180); put(133, 185, 180); put(362, 215, 180); put(263, 235, 180);
  put(61, 180, 250); put(291, 220, 250); put(78, 185, 250); put(308, 215, 250);
  return pts;
}

function transform(pts, pitch, yaw, roll, s, tx, ty, centre) {
  const R = eulerToMatrix(pitch, yaw, roll);
  const out = new Float32Array(pts.length);
  for (let i = 0; i < 478; i++) {
    const x = pts[i * 3] - centre[0], y = pts[i * 3 + 1] - centre[1], z = pts[i * 3 + 2] - centre[2];
    out[i * 3] = s * (R[0] * x + R[1] * y + R[2] * z) + centre[0] + tx;
    out[i * 3 + 1] = s * (R[3] * x + R[4] * y + R[5] * z) + centre[1] + ty;
    out[i * 3 + 2] = s * (R[6] * x + R[7] * y + R[8] * z) + centre[2];
  }
  return out;
}

test('photo model recovers rigid head motion and rebuilds key points', () => {
  const ref = fakeFace();
  const model = new PhotoModel(ref, 400, 400);
  const still = model.measure(ref);
  for (let i = 0; i < PHOTO.N; i++) assert.ok(Math.abs(still[i]) < 1e-4, `channel ${i} should be 0, got ${still[i]}`);

  const cur = transform(ref, 0.15, -0.3, 0.1, 1.2, 12, -8, model.mu);
  const jawKey = KEYPOINTS.indexOf(152);
  cur[152 * 3 + 1] += 25; // the jaw drops on top of the head motion
  const v = model.measure(cur);
  console.log('recovered pitch, yaw, roll, scale:', v[5].toFixed(3), v[4].toFixed(3), v[2].toFixed(3), Math.exp(v[3]).toFixed(3));
  assert.ok(Math.abs(v[5] - 0.15) < 0.12 && Math.abs(v[4] + 0.3) < 0.12 && Math.abs(v[2] - 0.1) < 0.03, 'angles');
  assert.ok(Math.abs(Math.exp(v[3]) - 1.2) < 0.08, 'scale');
  assert.ok(v[GLOBAL_CHANNELS + 2 * jawKey + 1] > 0.1, 'jaw residual is measured');

  const out = new Float32Array(model.nV * 2);
  model.pose(v, out);
  let worst = 0;
  for (const k of KEYPOINTS) {
    const err = Math.hypot(out[k * 2] - cur[k * 3], out[k * 2 + 1] - cur[k * 3 + 1]);
    worst = Math.max(worst, err);
    assert.ok(err < 4, `key point ${k} rebuilt within 4 px, error ${err.toFixed(2)}`);
  }
  console.log(`worst key point error ${worst.toFixed(2)} px (eye distance ${model.iod.toFixed(0)} px)`);
  assert.ok(model.triangles.length > 900);
});

test('rendering with a face sample reproduces that sample exactly', () => {
  const ref = fakeFace();
  const model = new PhotoModel(ref, 400, 400);
  const cur = transform(ref, -0.1, 0.25, -0.05, 0.9, -15, 6, model.mu);
  for (const k of [14, 17, 152, 148, 377, 87, 178, 402]) cur[k * 3 + 1] += 18; // mouth open
  const v = model.measure(cur);
  const xy = new Float32Array(478 * 2);
  for (let i = 0; i < 478; i++) { xy[i * 2] = cur[i * 3]; xy[i * 2 + 1] = cur[i * 3 + 1]; }
  const field = model.residualField(xy, v);
  const out = new Float32Array(model.nV * 2);
  model.pose(v, out, { field, values: v });
  let worst = 0;
  for (let j = 0; j < 478; j++) worst = Math.max(worst, Math.hypot(out[j * 2] - xy[j * 2], out[j * 2 + 1] - xy[j * 2 + 1]));
  console.log(`sample reproduced: worst error over all 478 points ${worst.toFixed(3)} px`);
  assert.ok(worst < 0.01);
  assert.ok(model.mouthOpen(v) > model.mouthOpen(model.measure(ref)) + 0.1);
});

test('display smoothing stays stable even with very slow frames', () => {
  const enc = new SemanticEncoder({ profile: AVATAR });
  const dec = new SemanticDecoder();
  for (let t = 0; t < 3000; t += 80) {
    const pkt = enc.step(talkingFace(t), t);
    if (pkt) dec.onPacket(pkt, t);
    const shown = dec.frame(t, 0.2); // 5 frames per second
    for (let i = 0; i < AVATAR.N; i++) assert.ok(Math.abs(shown[i]) < 200, `channel ${i} stays bounded`);
  }
});
