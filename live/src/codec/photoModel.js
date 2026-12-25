// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Shared geometry of the "photo" profile. The sender uses measure() to turn tracked face
// points into channel values; the receiver uses pose() to turn channel values back into
// positions for every vertex of a mesh laid over the caller's reference photo.
// Both run exactly the same maths, so the receiver rebuilds what the sender measured.
//
// Rigid head motion is found with Horn's closed-form absolute-orientation method (1987,
// photogrammetry): the best 3-D rotation and scale between the reference and current points.

import Delaunator from 'delaunator';
import {
  PHOTO, KEYPOINTS, STABLE, GLOBAL_CHANNELS, FACE_OVAL, MOUTH_CORNERS, JAW,
  LIP_INNER_UPPER, LIP_INNER_LOWER, LIP_OUTER_UPPER, LIP_OUTER_LOWER,
  EYE_R_UPPER, EYE_R_LOWER, EYE_L_UPPER, EYE_L_LOWER,
} from './photoProfile.js';

const N_FACE = 478;
const KIND_FACE = 0;
const KIND_RING_IN = 1; // just outside the face: hair, ears; moves with the head
const KIND_RING_OUT = 2; // further out: follows the head partly (neck, shoulders)
const KIND_FIXED = 3; // frame border: background stays put
// A 2-D warp cannot hide the far cheek when the head turns, so the face is treated as a
// slightly flatter shape than it is: fewer fold-overs, and the sender uses the same value.
const DEPTH = 0.65;
const RELIEF = 0.9;

// ---- small linear algebra ----------------------------------------------------------------

// Rotation matrix (row-major 3x3) from Euler angles in three.js 'YXZ' order: R = Ry * Rx * Rz.
export function eulerToMatrix(pitch, yaw, roll, m = new Float64Array(9)) {
  const a = Math.cos(pitch), b = Math.sin(pitch);
  const c = Math.cos(yaw), d = Math.sin(yaw);
  const e = Math.cos(roll), f = Math.sin(roll);
  const ce = c * e, cf = c * f, de = d * e, df = d * f;
  m[0] = ce + df * b; m[1] = de * b - cf; m[2] = a * d;
  m[3] = a * f; m[4] = a * e; m[5] = -b;
  m[6] = cf * b - de; m[7] = df + ce * b; m[8] = a * c;
  return m;
}

function matrixToEuler(m) {
  const pitch = Math.asin(-Math.max(-1, Math.min(1, m[5])));
  let yaw, roll;
  if (Math.abs(m[5]) < 0.9999999) {
    yaw = Math.atan2(m[2], m[8]);
    roll = Math.atan2(m[3], m[4]);
  } else {
    yaw = Math.atan2(-m[6], m[0]);
    roll = 0;
  }
  return { pitch, yaw, roll };
}

// Largest eigenvector of a symmetric 4x4 matrix (cyclic Jacobi rotations).
function maxEigenvector4(A) {
  const a = A.map((r) => r.slice());
  const V = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
  for (let sweep = 0; sweep < 30; sweep++) {
    let off = 0;
    for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) off += a[p][q] * a[p][q];
    if (off < 1e-18) break;
    for (let p = 0; p < 4; p++) {
      for (let q = p + 1; q < 4; q++) {
        if (Math.abs(a[p][q]) < 1e-30) continue;
        const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < 4; k++) {
          const akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < 4; k++) {
          const apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < 4; k++) {
          const vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  let best = 0;
  for (let i = 1; i < 4; i++) if (a[i][i] > a[best][best]) best = i;
  return [V[0][best], V[1][best], V[2][best], V[3][best]];
}

function quatToMatrix([w, x, y, z]) {
  return new Float64Array([
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ]);
}

// ---- the model ---------------------------------------------------------------------------

export class PhotoModel {
  // ref: Float32Array(478*3), the reference frame's face points in pixels (x, y, z).
  // width, height: size of the reference frame (the whole camera picture).
  constructor(refIn, width, height = width) {
    this.width = width;
    this.height = height;
    const ref = Float32Array.from(refIn);
    for (let i = 2; i < ref.length; i += 3) ref[i] *= DEPTH;
    this.ref = ref;
    const P = (i, a) => ref[i * 3 + a];
    // Rigid-motion anchor points.
    this.mu = [0, 0, 0];
    for (const i of STABLE) for (let a = 0; a < 3; a++) this.mu[a] += P(i, a) / STABLE.length;
    this.refSpread = 0;
    for (const i of STABLE) for (let a = 0; a < 3; a++) this.refSpread += (P(i, a) - this.mu[a]) ** 2;
    this.iod = Math.hypot(P(33, 0) - P(263, 0), P(33, 1) - P(263, 1));

    // Vertices: 478 face points, two rings around the face, and the frame border.
    const xs = [], ys = [], zs = [], kind = [];
    for (let i = 0; i < N_FACE; i++) { xs.push(P(i, 0)); ys.push(P(i, 1)); zs.push(P(i, 2)); kind.push(KIND_FACE); }
    const [mx, my] = this.mu;
    this.ringAnchor = [];
    for (const [k, f] of [[KIND_RING_IN, 1.28], [KIND_RING_OUT, 1.85]]) {
      for (const i of FACE_OVAL) {
        xs.push(mx + (P(i, 0) - mx) * f);
        ys.push(my + (P(i, 1) - my) * f);
        zs.push(P(i, 2));
        kind.push(k);
        this.ringAnchor.push(i);
      }
    }
    const steps = 8;
    const W = width, H = height;
    for (let s = 0; s < steps; s++) {
      const u = s / steps;
      for (const [x, y] of [[u * W, 0], [W, u * H], [W - u * W, H], [0, H - u * H]]) {
        xs.push(x); ys.push(y); zs.push(0); kind.push(KIND_FIXED);
      }
    }
    // Bas-relief depth: height above the face outline, not absolute depth. The outline then
    // turns only in the image plane, so the face can never fold over its own edge; the nose
    // and cheeks still shift when the head turns.
    this.zr = new Float32Array(N_FACE);
    for (let j = 0; j < N_FACE; j++) {
      let wsum = 0, zb = 0;
      for (const i of FACE_OVAL) {
        const d2 = (P(j, 0) - P(i, 0)) ** 2 + (P(j, 1) - P(i, 1)) ** 2 + 1;
        const w = 1 / (d2 * d2);
        wsum += w;
        zb += w * P(i, 2);
      }
      this.zr[j] = RELIEF * (P(j, 2) - zb / wsum);
    }
    this.nV = xs.length;
    this.vx = Float32Array.from(xs);
    this.vy = Float32Array.from(ys);
    this.vz = Float32Array.from(zs);
    this.kind = Uint8Array.from(kind);

    // Triangulate, leaving the mouth opening empty so the inside of the mouth can show.
    const inner = new Set([...LIP_INNER_UPPER, ...LIP_INNER_LOWER]);
    const tri = new Delaunator(Float64Array.from({ length: this.nV * 2 }, (_, k) => (k & 1 ? ys[k >> 1] : xs[k >> 1]))).triangles;
    const keep = [], hole = [];
    for (let t = 0; t < tri.length; t += 3) {
      const a = tri[t], b = tri[t + 1], c = tri[t + 2];
      if (inner.has(a) && inner.has(b) && inner.has(c)) hole.push(a, b, c);
      else keep.push(a, b, c);
    }
    this.triangles = Uint32Array.from(keep);
    this.holeTriangles = Uint32Array.from(hole); // the mouth opening, drawn from a sample that has one
    this.mouthRing = [...LIP_INNER_UPPER, ...LIP_INNER_LOWER.slice().reverse()];
    this.mouthUpper = new Set(LIP_INNER_UPPER);

    // Interpolation weights: each face vertex follows its nearest key points, but never
    // across the mouth or an eye (opening the jaw must not drag the upper lip along).
    this.keyIndex = new Int16Array(N_FACE).fill(-1);
    KEYPOINTS.forEach((k, m) => (this.keyIndex[k] = m));
    const side = this.classify();
    const sigma = 0.22 * this.iod;
    this.wK = new Int16Array(N_FACE * 4).fill(-1);
    this.wW = new Float32Array(N_FACE * 4);
    for (let j = 0; j < N_FACE; j++) {
      if (this.keyIndex[j] >= 0) continue;
      const cand = [];
      KEYPOINTS.forEach((k, m) => {
        const [cj, sj] = side[j], [ck, sk] = side[k];
        if (cj === ck && cj !== 0 && sj !== 0 && sk !== 0 && sj !== sk) return;
        const d = Math.hypot(xs[j] - xs[k], ys[j] - ys[k]);
        if (d < 1.1 * this.iod) cand.push([d, m]);
      });
      cand.sort((p, q) => p[0] - q[0]);
      let sum = 0;
      const n = Math.min(4, cand.length);
      for (let q = 0; q < n; q++) sum += Math.exp(-((cand[q][0] / sigma) ** 2));
      for (let q = 0; q < n; q++) {
        this.wK[j * 4 + q] = cand[q][1];
        this.wW[j * 4 + q] = Math.exp(-((cand[q][0] / sigma) ** 2)) / (sum + 0.04);
      }
    }
    this.R = new Float64Array(9);
    this.res = new Float32Array(N_FACE * 2);
  }

  // For each face vertex: [cut, side]. cut 1 = mouth, 2 = right eye, 3 = left eye; side -1 above, +1 below, 0 either.
  classify() {
    const xs = this.vx, ys = this.vy, iod = this.iod;
    const out = Array.from({ length: N_FACE }, () => [0, 0]);
    const lists = [
      [1, -1, [...LIP_INNER_UPPER, ...LIP_OUTER_UPPER]], [1, 1, [...LIP_INNER_LOWER, ...LIP_OUTER_LOWER, ...JAW]],
      [2, -1, EYE_R_UPPER], [2, 1, EYE_R_LOWER], [3, -1, EYE_L_UPPER], [3, 1, EYE_L_LOWER],
    ];
    const cuts = [
      [1, 61, 291, 0.5, 0.75], // mouth: corners, horizontal extension (x half-width), vertical band (x IOD)
      [2, 33, 133, 0.15, 0.16],
      [3, 362, 263, 0.15, 0.16],
    ];
    for (let j = 0; j < N_FACE; j++) {
      for (const [cut, a, b, ext, band] of cuts) {
        const x0 = Math.min(xs[a], xs[b]), x1 = Math.max(xs[a], xs[b]);
        const w = x1 - x0;
        if (xs[j] < x0 - w * ext || xs[j] > x1 + w * ext) continue;
        const t = (xs[j] - xs[a]) / (xs[b] - xs[a] || 1);
        const yLine = ys[a] + t * (ys[b] - ys[a]);
        const dy = ys[j] - yLine;
        if (Math.abs(dy) > band * iod) continue;
        out[j] = [cut, dy < 0 ? -1 : 1];
      }
    }
    for (const [cut, s, list] of lists) for (const j of list) out[j] = [cut, s];
    for (const j of MOUTH_CORNERS) out[j] = [1, 0];
    for (const j of [33, 133]) out[j] = [2, 0];
    for (const j of [362, 263]) out[j] = [3, 0];
    return out;
  }

  // cur: Float32Array(478*3) of current face points, in the reference photo's pixel frame.
  measure(cur, out = new Float32Array(PHOTO.N)) {
    const P = this.ref, mu = this.mu;
    const C = this.cur || (this.cur = new Float32Array(cur.length));
    for (let i = 0; i < cur.length; i++) C[i] = (i % 3 === 2 ? DEPTH : 1) * cur[i];
    cur = C;
    const muC = [0, 0, 0];
    for (const i of STABLE) for (let a = 0; a < 3; a++) muC[a] += cur[i * 3 + a] / STABLE.length;
    // Horn's method: cross-covariance of reference (p) and current (c) anchor points.
    const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    let spread = 0;
    for (const i of STABLE) {
      const p = [P[i * 3] - mu[0], P[i * 3 + 1] - mu[1], P[i * 3 + 2] - mu[2]];
      const c = [cur[i * 3] - muC[0], cur[i * 3 + 1] - muC[1], cur[i * 3 + 2] - muC[2]];
      for (let r = 0; r < 3; r++) for (let q = 0; q < 3; q++) S[r][q] += p[r] * c[q];
      spread += c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
    }
    const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = S;
    const N = [
      [xx + yy + zz, yz - zy, zx - xz, xy - yx],
      [yz - zy, xx - yy - zz, xy + yx, zx + xz],
      [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
      [xy - yx, zx + xz, yz + zy, -xx - yy + zz],
    ];
    const e = matrixToEuler(quatToMatrix(maxEigenvector4(N)));
    const iod = this.iod;
    out[0] = PHOTO.clamp(0, (muC[0] - mu[0]) / iod);
    out[1] = PHOTO.clamp(1, (muC[1] - mu[1]) / iod);
    out[2] = PHOTO.clamp(2, e.roll);
    out[3] = PHOTO.clamp(3, 0.5 * Math.log(spread / this.refSpread));
    out[4] = PHOTO.clamp(4, e.yaw);
    out[5] = PHOTO.clamp(5, e.pitch);
    // Residual of each key point once the head motion the receiver will apply is removed.
    const R = eulerToMatrix(out[5], out[4], out[2], this.R);
    const s = Math.exp(out[3]);
    const cx = mu[0] + out[0] * iod, cy = mu[1] + out[1] * iod;
    KEYPOINTS.forEach((k, m) => {
      const [rx, ry] = this.canonicalOffset(k, cur[k * 3], cur[k * 3 + 1], R, s, cx, cy);
      out[GLOBAL_CHANNELS + 2 * m] = PHOTO.clamp(GLOBAL_CHANNELS + 2 * m, rx / iod);
      out[GLOBAL_CHANNELS + 2 * m + 1] = PHOTO.clamp(GLOBAL_CHANNELS + 2 * m + 1, ry / iod);
    });
    return out;
  }

  // Offset (pixels, reference frame) that makes pose() put face point j at image point (x, y)
  // under head rotation R, scale s and centre (cx, cy). An exact 2x2 solve.
  canonicalOffset(j, x, y, R, s, cx, cy) {
    const z = this.zr[j];
    const bx = (x - cx) / s - R[2] * z;
    const by = (y - cy) / s - R[5] * z;
    const det = R[0] * R[4] - R[1] * R[3];
    const qx = (R[4] * bx - R[1] * by) / det;
    const qy = (R[0] * by - R[3] * bx) / det;
    return [qx + this.mu[0] - this.ref[j * 3], qy + this.mu[1] - this.ref[j * 3 + 1]];
  }

  // For a face sample (its points L, xy in frame pixels, and its channel values v):
  // the offset of every face point from the reference, in eye-distance units. pose() adds it,
  // so that rendering with this sample reproduces the sample's true shape exactly.
  residualField(L, v) {
    const R = eulerToMatrix(v[5], v[4], v[2], new Float64Array(9));
    const s = Math.exp(v[3]);
    const cx = this.mu[0] + v[0] * this.iod, cy = this.mu[1] + v[1] * this.iod;
    const f = new Float32Array(N_FACE * 2);
    for (let j = 0; j < N_FACE; j++) {
      const [rx, ry] = this.canonicalOffset(j, L[j * 2], L[j * 2 + 1], R, s, cx, cy);
      f[j * 2] = rx / this.iod;
      f[j * 2 + 1] = ry / this.iod;
    }
    return f;
  }

  // Where every mesh vertex sits in a sample's own picture (texture coordinates, in pixels).
  sourcePositions(L) {
    const out = new Float32Array(this.nV * 2);
    for (let j = 0; j < N_FACE; j++) {
      out[j * 2] = L[j * 2];
      out[j * 2 + 1] = L[j * 2 + 1];
    }
    const iodL = Math.hypot(L[33 * 2] - L[263 * 2], L[33 * 2 + 1] - L[263 * 2 + 1]);
    const k = iodL / this.iod;
    for (let j = N_FACE, r = 0; j < this.nV; j++) {
      if (this.kind[j] === KIND_FIXED) {
        out[j * 2] = this.vx[j];
        out[j * 2 + 1] = this.vy[j];
        continue;
      }
      const a = this.ringAnchor[r++];
      out[j * 2] = L[a * 2] + (this.vx[j] - this.vx[a]) * k;
      out[j * 2 + 1] = L[a * 2 + 1] + (this.vy[j] - this.vy[a]) * k;
    }
    return out;
  }

  // Inner-lip gap, in eye-distance units, for a set of channel values.
  mouthOpen(values) {
    const a = KEYPOINTS.indexOf(13), b = KEYPOINTS.indexOf(14);
    return (this.ref[14 * 3 + 1] - this.ref[13 * 3 + 1]) / this.iod
      + values[GLOBAL_CHANNELS + 2 * b + 1] - values[GLOBAL_CHANNELS + 2 * a + 1];
  }

  // values: Float32Array(PHOTO.N). Writes 2-D positions of every vertex into out (length nV*2).
  // base (optional): { field, values } of a face sample: non-key points then start from that
  // sample's true shape and only the difference from it is interpolated.
  pose(values, out, base = null) {
    const iod = this.iod, mu = this.mu, res = this.res;
    for (let j = 0; j < N_FACE; j++) {
      const m = this.keyIndex[j];
      if (m >= 0) {
        res[j * 2] = values[GLOBAL_CHANNELS + 2 * m] * iod;
        res[j * 2 + 1] = values[GLOBAL_CHANNELS + 2 * m + 1] * iod;
        continue;
      }
      let rx = base ? base.field[j * 2] : 0, ry = base ? base.field[j * 2 + 1] : 0;
      for (let q = 0; q < 4; q++) {
        const k = this.wK[j * 4 + q];
        if (k < 0) break;
        const w = this.wW[j * 4 + q];
        const c = GLOBAL_CHANNELS + 2 * k;
        rx += w * (values[c] - (base ? base.values[c] : 0));
        ry += w * (values[c + 1] - (base ? base.values[c + 1] : 0));
      }
      res[j * 2] = rx * iod;
      res[j * 2 + 1] = ry * iod;
    }
    const R = eulerToMatrix(values[5], values[4], values[2], this.R);
    const s = Math.exp(values[3]);
    const cx = mu[0] + values[0] * iod, cy = mu[1] + values[1] * iod;
    for (let j = 0; j < N_FACE; j++) {
      const px = this.vx[j] + res[j * 2] - mu[0];
      const py = this.vy[j] + res[j * 2 + 1] - mu[1];
      const pz = this.zr[j];
      out[j * 2] = s * (R[0] * px + R[1] * py + R[2] * pz) + cx;
      out[j * 2 + 1] = s * (R[3] * px + R[4] * py + R[5] * pz) + cy;
    }
    // Hair, ears and neck: keep their offset from the face edge, turned only in the image plane,
    // so they can never be overtaken by the moving face outline.
    const cr = Math.cos(values[2]), sr = Math.sin(values[2]);
    for (let j = N_FACE, r = 0; j < this.nV; j++) {
      const kind = this.kind[j];
      if (kind === KIND_FIXED) {
        out[j * 2] = this.vx[j];
        out[j * 2 + 1] = this.vy[j];
        continue;
      }
      const a = this.ringAnchor[r++];
      const ox = this.vx[j] - this.vx[a], oy = this.vy[j] - this.vy[a];
      const x = out[a * 2] + s * (cr * ox - sr * oy);
      const y = out[a * 2 + 1] + s * (sr * ox + cr * oy);
      const f = kind === KIND_RING_OUT ? 0.45 : 1;
      out[j * 2] = this.vx[j] + f * (x - this.vx[j]);
      out[j * 2 + 1] = this.vy[j] + f * (y - this.vy[j]);
    }
    return out;
  }
}
