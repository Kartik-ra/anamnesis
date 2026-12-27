// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Profile 2, "face": the 69 motion numbers of the offline codec (genai/codec.py), for the realistic live face.
//   0-2 pitch, yaw, roll in degrees   3-4 position   5 scale   6-68 expression: 21 points, x y z
// Same ranges and same just-noticeable steps as the offline codec, so both speak one language.

import { makeProfile, registerProfile } from './profile.js';

const ch = (name, min, max, steps, maxVel, rest) => ({ name, min, max, jnd: ((steps - 0.5) * (max - min)) / 255, maxVel, rest });
const channels = [
  ...['pitch', 'yaw', 'roll'].map((n) => ch(n, -45, 45, 1, 250, 0)),
  ...['x', 'y'].map((n) => ch(n, -1, 1, 1, 4, 0)),
  ch('scale', 0.6, 2.2, 1, 3, 1.4),
  ...Array.from({ length: 63 }, (_, i) => ch(`e${Math.floor(i / 3)}${'xyz'[i % 3]}`, -0.24, 0.24, 2, 2, 0)),
];
export const FACE = registerProfile(makeProfile(2, 'face', channels));

// The square around the face that the networks see. Both ends compute it from the same face points
// of the key photo, so it costs no bytes. 2.4 times the face, moved up a little, as in training.
export function faceBox(L3, W, H) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < L3.length; i += 3) {
    x0 = Math.min(x0, L3[i]); x1 = Math.max(x1, L3[i]);
    y0 = Math.min(y0, L3[i + 1]); y1 = Math.max(y1, L3[i + 1]);
  }
  const side = Math.floor(Math.min((x1 - x0) * 2.4, W, H));
  const at = (c, n) => Math.floor(Math.min(Math.max(c - side / 2, 0), n - side));
  return { x: at((x0 + x1) / 2, W), y: at((y0 + y1) / 2 - 0.06 * side, H), side };
}

// The detail code: two bytes that say what the 69 numbers cannot, such as teeth, creases and light.
// Four numbers from 0 to 7 and one from 0 to 15, written by a network at the sender (kaggle/realtime/realface.py).
export const DETAIL_BYTES = 2;
const DETAIL_BITS = [3, 3, 3, 3, 4];
export function packDetail(code) {
  let w = 0, at = 0;
  DETAIL_BITS.forEach((n, i) => { w |= Math.max(0, Math.min((1 << n) - 1, Math.round(code[i]) || 0)) << at; at += n; });
  return new Uint8Array([w & 255, w >> 8]);
}
export function unpackDetail(b, out = new Float32Array(15)) {
  let w = b[0] | (b[1] << 8);
  DETAIL_BITS.forEach((n, i) => { out[i] = w & ((1 << n) - 1); w >>= n; });
  return out;
}

// One photo does not show the far side of a head. Beyond about 20 degrees from it the drawing smears, so the drawn head
// turns less and less, and never further than MOST. [pitch, yaw, roll] in degrees; v0: the numbers of the photo.
const FREE = [9, 9, 8], MOST = [17, 17, 14];
export function tamed(v, v0) {
  const o = Float32Array.from(v);
  for (let i = 0; i < 3; i++) {
    const d = v[i] - v0[i], over = Math.abs(d) - FREE[i], room = MOST[i] - FREE[i];
    if (over > 0) o[i] = v0[i] + Math.sign(d) * (FREE[i] + room * (1 - Math.exp(-over / room)));
  }
  return o;
}

const RAD = Math.PI / 180;
// Motion numbers and the key photo's 21 points -> where those points are now (as fastface.py's keypoints()).
export function facePoints(v, kp, out = new Float32Array(63)) {
  const cx = Math.cos(v[0] * RAD), sx = Math.sin(v[0] * RAD), cy = Math.cos(v[1] * RAD), sy = Math.sin(v[1] * RAD), cz = Math.cos(v[2] * RAD), sz = Math.sin(v[2] * RAD);
  // R = Rz Ry Rx; a point p becomes R p (written there as p times R transposed).
  const R = [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx, sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx, -sy, cy * sx, cy * cx];
  for (let i = 0; i < 63; i += 3) {
    for (let a = 0; a < 3; a++) {
      const p = R[a * 3] * kp[i] + R[a * 3 + 1] * kp[i + 1] + R[a * 3 + 2] * kp[i + 2];
      out[i + a] = (p + v[6 + i + a]) * v[5] + (a < 2 ? v[3 + a] : 0);
    }
  }
  return out;
}
