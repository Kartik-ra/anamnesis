// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Sender side: measure the person's "look" for the cartoon avatar, once per call, from one still
// frame. Everything runs on this device; the picture never leaves it. Only 14 bytes are sent:
//
//   skin RGB, hair RGB, eye RGB, top (shirt) RGB   12 bytes
//   flags: hair length (2 bits), look (2 bits), beard (3 bits)   1 byte
//   face width / height                          1 byte
//
// Male/female look is an estimate from a small age/gender network (face-api, MIT licence,
// 420 kB, run locally) combined with beard and hair length. It can be wrong, it is never stored,
// and the receiver's menu overrides it.
import { asset } from '../base.js';

export const LOOK_BYTES = 14;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// Median colour of the pixels inside small discs (robust to specular highlights and shadows).
function sampleColour(data, W, H, points, r, accept = null) {
  const R = [], G = [], B = [];
  for (const [px, py] of points) {
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        if (dx * dx + dy * dy > r * r) continue;
        const x = Math.round(px + dx), y = Math.round(py + dy);
        if (x < 0 || y < 0 || x >= W || y >= H) continue;
        if (accept && !accept(x, y)) continue;
        const i = (y * W + x) * 4;
        R.push(data[i]); G.push(data[i + 1]); B.push(data[i + 2]);
      }
    }
  }
  if (R.length < 6) return null;
  const med = (a) => a.sort((p, q) => p - q)[a.length >> 1];
  return [med(R), med(G), med(B)];
}

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const lum = (c) => 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];

// Grey-world white balance: webcams under room light are often green or orange tinted.
function balance(data) {
  const m = [0, 0, 0];
  let n = 0;
  for (let i = 0; i < data.length; i += 4 * 7) { m[0] += data[i]; m[1] += data[i + 1]; m[2] += data[i + 2]; n++; }
  const grey = (m[0] + m[1] + m[2]) / 3;
  const gain = m.map((v) => clamp(grey / (v || 1), 0.8, 1.25));
  return (c) => (c ? c.map((v, i) => clamp(v * gain[i], 0, 255)) : c);
}

// Animated-film skin tones from light to deep. The measured tone picks a place on this ramp
// (by lightness) and keeps a little of its own warmth, so odd lighting cannot give green skin.
const SKIN_RAMP = [[255, 224, 205], [244, 203, 172], [232, 182, 145], [212, 158, 120], [186, 128, 92], [150, 98, 68], [112, 72, 50], [84, 54, 40]];
function skinTone(c) {
  const t = clamp((235 - lum(c)) / 175, 0, 1) * (SKIN_RAMP.length - 1);
  const i = Math.min(SKIN_RAMP.length - 2, Math.floor(t)), f = t - i;
  const ramp = SKIN_RAMP[i].map((v, k) => v + (SKIN_RAMP[i + 1][k] - v) * f);
  return ramp.map((v, k) => v * 0.8 + c[k] * 0.2);
}

// Hair: keep the lightness and a gentle hue; very dark hair reads as a deep brown-black.
function hairTone(c) {
  const L = lum(c);
  if (L < 45) return [42 + L * 0.3, 32 + L * 0.25, 28 + L * 0.2];
  return stylise(c, 1.2, 1.0);
}

// Eyes: most webcam irises read as near-black; give them an eye-like colour.
function eyeTone(c) {
  const L = lum(c);
  const blue = c[2] > c[0] + 12 && c[2] > c[1];
  const green = c[1] > c[0] + 8 && c[1] > c[2] + 8 && L > 60;
  if (blue) return [70, 120, 175];
  if (green) return [96, 130, 80];
  if (L > 95) return [140, 100, 60]; // hazel / light brown
  return [98, 62, 38]; // brown
}

// Webcam colours are dull and often tinted; push them a little towards a stylised palette.
function stylise(c, sat = 1.25, lift = 1.05) {
  const m = (c[0] + c[1] + c[2]) / 3;
  return c.map((v) => clamp((m + (v - m) * sat) * lift, 0, 255));
}

let genderNet = null;
async function loadGenderNet() {
  if (genderNet) return genderNet;
  const faceapi = await import('@vladmandic/face-api/dist/face-api.esm.js');
  // On the processor: preparing a graphics chip for this one small answer froze a slow phone for 5 s.
  await faceapi.tf.setBackend('cpu');
  await faceapi.tf.ready();
  await faceapi.nets.ageGenderNet.loadFromUri(asset('models/face-api'));
  genderNet = faceapi.nets.ageGenderNet;
  return genderNet;
}

// frame: canvas with the picture; L3: 478 landmarks in pixels (x, y, z triples);
// mask: { width, height, data } person segmentation (person high).
export async function measureLook(frame, L3, mask) {
  const W = frame.width, H = frame.height;
  const data = frame.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, W, H).data;
  const P = (k) => [L3[k * 3], L3[k * 3 + 1]];
  const faceW = Math.hypot(...[0, 1].map((j) => L3[454 * 3 + j] - L3[234 * 3 + j]));
  const faceH = Math.hypot(...[0, 1].map((j) => L3[152 * 3 + j] - L3[10 * 3 + j]));
  const isPerson = (x, y) => {
    const mx = Math.floor((x / W) * mask.width), my = Math.floor((y / H) * mask.height);
    return mask.data[my * mask.width + mx] > 140;
  };
  const r = Math.max(2, Math.round(faceW / 40));
  const wb = balance(data);

  // Skin: cheeks and forehead.
  const skin = wb(sampleColour(data, W, H, [P(50), P(280), P(101), P(330), P(151)], r)) || [220, 180, 150];

  // Eyes: the iris centres (MediaPipe's 478-point model has iris landmarks 468 and 473).
  const eye = eyeTone(wb(sampleColour(data, W, H, [P(468), P(473)], Math.max(1, Math.round(r / 2)))) || [40, 30, 25]);

  // Hair: above the forehead, inside the person mask, and not skin coloured.
  const top = P(10), up = [top[0] - P(152)[0], top[1] - P(152)[1]].map((v) => v / faceH);
  const hairPts = [];
  for (const k of [0.1, 0.16, 0.22]) for (const s of [-0.18, 0, 0.18]) hairPts.push([top[0] + up[0] * k * faceH + s * faceW, top[1] + up[1] * k * faceH]);
  let hair = wb(sampleColour(data, W, H, hairPts, r, (x, y) => isPerson(x, y)));
  const bald = !!hair && dist(hair, skin) < 28; // only skin above the forehead
  if (!hair || bald) hair = [70, 50, 35];

  // Top (shirt): below the chin.
  const chin = P(152);
  const shirt = wb(sampleColour(data, W, H, [[chin[0], chin[1] + faceH * 0.75], [chin[0] - faceW * 0.4, chin[1] + faceH * 0.8], [chin[0] + faceW * 0.4, chin[1] + faceH * 0.8]], r * 2, isPerson));

  // Hair length: hair-coloured person pixels beside the face at ear level (medium) and beside
  // the neck below the jaw (long).
  const hairLike = (pts) => {
    let hit = 0, n = 0;
    for (const [x, y] of pts) {
      if (x < 0 || y < 0 || x >= W || y >= H) continue;
      n++;
      if (!isPerson(x, y)) continue;
      const c = wb(sampleColour(data, W, H, [[x, y]], r));
      if (c && dist(c, hair) < 55 && dist(c, skin) > 30) hit++;
    }
    return n ? hit / n : 0;
  };
  const L = P(234), R = P(454);
  const ear = hairLike([[L[0] - faceW * 0.1, L[1]], [R[0] + faceW * 0.1, R[1]], [L[0] - faceW * 0.12, L[1] + faceH * 0.15], [R[0] + faceW * 0.12, R[1] + faceH * 0.15]]);
  const neck = hairLike([[L[0] - faceW * 0.02, chin[1] + faceH * 0.15], [R[0] + faceW * 0.02, chin[1] + faceH * 0.15], [L[0] - faceW * 0.06, chin[1] + faceH * 0.35], [R[0] + faceW * 0.06, chin[1] + faceH * 0.35]]);
  // Clothing beside the neck (a hood or a dark collar) can look like hair: if the clothes at the
  // shoulders are hair-coloured, long hair cannot be told apart and medium is assumed.
  const cloth = wb(sampleColour(data, W, H, [[L[0] - faceW * 0.35, chin[1] + faceH * 0.6], [R[0] + faceW * 0.35, chin[1] + faceH * 0.6]], r, isPerson));
  const clothLikeHair = cloth && dist(cloth, hair) < 50;
  const hairLen = neck >= 0.5 && !clothLikeHair ? 2 : ear >= 0.5 || neck >= 0.5 ? 1 : 0;

  // Beard: the chin and jaw darker than the cheeks and nearer the hair colour.
  const jaw = wb(sampleColour(data, W, H, [P(152), P(175), P(199), P(208), P(428)], r)) || skin;
  const beard = clamp((lum(skin) - lum(jaw) - 12) / 40, 0, 1) * (dist(jaw, hair) < dist(jaw, skin) ? 1 : 0.4);

  // Male/female look: the network's estimate, nudged by beard and hair length.
  let gender = 0, pFemale = 0.5, age = null;
  try {
    const net = await loadGenderNet();
    const x0 = clamp(Math.round(L[0] - faceW * 0.25), 0, W), x1 = clamp(Math.round(R[0] + faceW * 0.25), 0, W);
    const y0 = clamp(Math.round(top[1] - faceH * 0.3), 0, H), y1 = clamp(Math.round(chin[1] + faceH * 0.15), 0, H);
    const crop = document.createElement('canvas');
    crop.width = crop.height = 112;
    crop.getContext('2d').drawImage(frame, x0, y0, x1 - x0, y1 - y0, 0, 0, 112, 112);
    const res = await net.predictAgeAndGender(crop);
    pFemale = res.gender === 'female' ? res.genderProbability : 1 - res.genderProbability;
    age = res.age;
  } catch (e) {
    console.warn('gender estimate unavailable', e);
  }
  const score = pFemale - 0.35 * beard + (hairLen === 2 ? 0.08 : hairLen === 0 ? -0.05 : 0);
  gender = score >= 0.5 ? 2 : 1;

  return {
    skin: skinTone(skin), hair: hairTone(hair), eye, shirt: stylise(shirt || [86, 124, 160], 1.2, 1.0),
    hairLen, gender, beard: Math.round(beard * 7) / 7, faceRatio: clamp(faceW / faceH, 0.6, 1.0), bald,
    // For the on-screen explanation only; none of these leave the device.
    confidence: clamp(Math.abs(score - 0.5) * 2, 0, 1), age,
  };
}

export function encodeLook(look) {
  const b = new Uint8Array(LOOK_BYTES);
  [...look.skin, ...look.hair, ...look.eye, ...look.shirt].forEach((v, i) => (b[i] = Math.round(v)));
  b[12] = (look.hairLen & 3) | ((look.gender & 3) << 2) | ((Math.round(look.beard * 7) & 7) << 4);
  b[13] = Math.round(((look.faceRatio - 0.6) / 0.4) * 255);
  return b;
}

export function decodeLook(b) {
  return {
    skin: [b[0], b[1], b[2]], hair: [b[3], b[4], b[5]], eye: [b[6], b[7], b[8]], shirt: [b[9], b[10], b[11]],
    hairLen: b[12] & 3, gender: (b[12] >> 2) & 3, beard: ((b[12] >> 4) & 7) / 7, faceRatio: 0.6 + (b[13] / 255) * 0.4,
  };
}
