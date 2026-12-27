// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Sender-side perception. MediaPipe Face Landmarker runs in a worker thread; the page only
// hands it a frame when the previous one is done, so tracking can never build a backlog.

import { Matrix4, Quaternion, Vector3, Euler } from 'three';
import { AVATAR, BLENDSHAPES, POSE_OFFSET } from '../codec/schema.js';

const INDEX = new Map(BLENDSHAPES.map((n, i) => [n, i]));

export class FaceTracker {
  constructor(onResult) {
    this.onResult = onResult;
    this.busy = false;
    this.ready = false;
    this.delegate = '';
    this.lastMs = 0;
    this.pendingMasks = new Map();
    this.maskId = 0;
  }

  // Person segmentation of one picture: resolves to { width, height, data: Uint8Array (0..255) }.
  async segment(source) {
    const bitmap = await createImageBitmap(source);
    const id = ++this.maskId;
    return new Promise((resolve, reject) => {
      this.pendingMasks.set(id, (m) => (m.data ? resolve(m) : reject(new Error(m.error || 'segmentation failed'))));
      this.worker.postMessage({ type: 'segment', id, bitmap }, [bitmap]);
    });
  }

  // Face points (normalised x, y, z) of one still picture, or null if no face is found.
  async still(source) {
    const bitmap = await createImageBitmap(source);
    const id = ++this.maskId;
    return new Promise((resolve) => {
      this.pendingMasks.set(id, (m) => resolve(m.landmarks || null));
      this.worker.postMessage({ type: 'still', id, bitmap }, [bitmap]);
    });
  }

  init() {
    return new Promise((resolve, reject) => {
      this.worker = new Worker(new URL('./faceWorker.js', import.meta.url), { type: 'module' });
      this.worker.onmessage = (e) => {
        const m = e.data;
        if (m.type === 'ready') {
          this.ready = true;
          this.delegate = m.delegate;
          resolve(m.delegate);
        } else if (m.type === 'error') {
          reject(new Error('Face tracker failed to start: ' + m.message));
        } else if (m.type === 'mask' || m.type === 'still') {
          const cb = this.pendingMasks.get(m.id);
          this.pendingMasks.delete(m.id);
          if (cb) cb(m);
        } else if (m.type === 'result') {
          this.busy = false;
          this.lastMs = m.ms;
          m.snapshot = this.snapshot;
          this.onResult(m);
        }
      };
      this.worker.onerror = (e) => reject(new Error('Face tracker worker: ' + e.message));
      this.worker.postMessage({ type: 'init' });
    });
  }

  // Offer a frame; ignored while the previous frame is still being processed.
  // copyTo: optional canvas that receives this exact frame (used for the identity photo).
  async offer(source, tMs, copyTo = null) {
    if (!this.ready || this.busy) return false;
    this.busy = true;
    try {
      const bitmap = await createImageBitmap(source);
      if (copyTo) {
        copyTo.width = bitmap.width;
        copyTo.height = bitmap.height;
        copyTo.getContext('2d').drawImage(bitmap, 0, 0);
      }
      this.snapshot = !!copyTo;
      this.worker.postMessage({ type: 'frame', bitmap, t: tMs }, [bitmap]);
      return true;
    } catch {
      this.busy = false;
      return false;
    }
  }
}

const m4 = new Matrix4();
const pos = new Vector3();
const quat = new Quaternion();
const scl = new Vector3();
const eul = new Euler();

// How far the lips are apart, 0..1, from the tracked points: inner lips (13, 14) against forehead to chin (10, 152).
// The jaw score alone misses most speech, where the lips part while the jaw hardly drops.
export function lipGap({ landmarks: L, width: W = 1, height: H = 1 }) {
  const d = (a, b) => Math.hypot((L[a * 3] - L[b * 3]) * W, (L[a * 3 + 1] - L[b * 3 + 1]) * H);
  return Math.max(0, Math.min(1, (d(13, 14) / Math.max(1e-6, d(10, 152)) - 0.008) / 0.17));
}

// Avatar-profile channel values from a tracker result.
export function avatarValues(r) {
  const values = Float32Array.from(AVATAR.REST);
  if (r.blendshapes) {
    for (const [name, score] of r.blendshapes) {
      const i = INDEX.get(name);
      if (i !== undefined) values[i] = score;
    }
  }
  if (r.landmarks) values[INDEX.get('jawOpen')] = Math.max(values[INDEX.get('jawOpen')], lipGap(r));
  if (r.matrix) {
    m4.fromArray(r.matrix);
    m4.decompose(pos, quat, scl);
    eul.setFromQuaternion(quat, 'YXZ');
    values[POSE_OFFSET] = eul.x;
    values[POSE_OFFSET + 1] = eul.y;
    values[POSE_OFFSET + 2] = eul.z;
    values[POSE_OFFSET + 3] = pos.x;
    values[POSE_OFFSET + 4] = pos.y;
    values[POSE_OFFSET + 5] = pos.z;
  }
  for (let i = 0; i < AVATAR.N; i++) values[i] = AVATAR.clamp(i, values[i]);
  return values;
}

// A test talker for machines without a camera: avatar-profile values over time.
export function syntheticFace(tMs) {
  const v = Float32Array.from(AVATAR.REST);
  const s = tMs / 1000;
  const set = (name, x) => { v[INDEX.get(name)] = Math.max(0, Math.min(1, x)); };
  const syllable = Math.max(0, Math.sin(s * 9.5) * Math.sin(s * 2.1 + 1));
  const talking = Math.sin(s * 0.45) > -0.3;
  set('jawOpen', talking ? 0.05 + 0.45 * syllable : 0.03);
  set('mouthFunnel', talking ? 0.25 * Math.max(0, Math.sin(s * 4.3)) : 0);
  const smile = 0.35 + 0.3 * Math.sin(s * 0.33);
  set('mouthSmileLeft', smile);
  set('mouthSmileRight', smile);
  set('cheekSquintLeft', smile * 0.5);
  set('cheekSquintRight', smile * 0.5);
  const phase = s % 4.1;
  const blink = phase < 0.16 ? Math.sin((phase / 0.16) * Math.PI) : 0;
  set('eyeBlinkLeft', blink);
  set('eyeBlinkRight', blink);
  set('browInnerUp', 0.2 + 0.25 * Math.max(0, Math.sin(s * 0.9)));
  set('eyeLookOutLeft', 0.3 * Math.max(0, Math.sin(s * 0.5)));
  set('eyeLookInRight', 0.3 * Math.max(0, Math.sin(s * 0.5)));
  v[POSE_OFFSET] = 0.06 * Math.sin(s * 1.7) + (talking ? 0.04 * syllable : 0);
  v[POSE_OFFSET + 1] = 0.28 * Math.sin(s * 0.6);
  v[POSE_OFFSET + 2] = 0.07 * Math.sin(s * 0.8 + 0.5);
  v[POSE_OFFSET + 3] = 2 * Math.sin(s * 0.6);
  v[POSE_OFFSET + 4] = 1 * Math.sin(s * 1.1);
  v[POSE_OFFSET + 5] = -45;
  return v;
}
