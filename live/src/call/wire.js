// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// What travels between two devices, besides the motion packets of codec/packet.js.
//
//   motion channel    epoch (1 B) then one motion packet. The epoch names the key photo the numbers
//                     refer to, so a packet for a picture the receiver does not have is never used.
//                     A packet for the realistic face may end with two bytes of detail (faceProfile.js).
//   picture channel   messages cut into chunks: flag (1 B: 1 = last chunk, 2 = forget this message,
//                     3 = a whole small message that may overtake a picture) then bytes
//     PHOTO   key photo: size, 478 face points (x, y, z), JPEG
//     SAMPLE  a face sample: position, expression values, face points (x, y), JPEG
//     LOOK    14 bytes that choose and colour a drawn character

import { PHOTO } from '../codec/photoProfile.js';
import { getProfile } from '../codec/profile.js';
import '../codec/schema.js';
import { FACE, DETAIL_BYTES } from '../codec/faceProfile.js';
import { HEADER_BYTES, T_P_PAIRS, T_P_MASK, T_I_FULL } from '../codec/packet.js';

export const M_PHOTO = 1, M_SAMPLE = 2, M_LOOK = 3;
const POINTS = 478;
const MAX_MESSAGE = 1_000_000;
const MAX_SIDE = 2000;
const MAX_CHUNKS = 20_000;

// Points are sent as 1/16 pixel; the sender builds its own mesh from the rounded values too,
// so both ends hold exactly the same mesh.
export const roundPoints = (L3) => Float32Array.from(L3, (v) => Math.round(v * 16) / 16);

export function packPhoto({ epoch, W, H, L3, jpeg }) {
  const b = new Uint8Array(6 + POINTS * 6 + jpeg.length), d = new DataView(b.buffer);
  b[0] = M_PHOTO;
  b[1] = epoch;
  d.setUint16(2, W, true);
  d.setUint16(4, H, true);
  for (let i = 0; i < POINTS * 3; i++) d.setInt16(6 + i * 2, Math.round(L3[i] * 16), true);
  b.set(jpeg, 6 + POINTS * 6);
  return b;
}

export function packSample({ epoch, x, y, values, xy, jpeg }) {
  const b = new Uint8Array(6 + PHOTO.N + POINTS * 4 + jpeg.length), d = new DataView(b.buffer);
  b[0] = M_SAMPLE;
  b[1] = epoch;
  d.setUint16(2, x, true);
  d.setUint16(4, y, true);
  for (let i = 0; i < PHOTO.N; i++) b[6 + i] = PHOTO.quantize(i, values[i]);
  for (let i = 0; i < POINTS * 2; i++) d.setInt16(6 + PHOTO.N + i * 2, Math.round(xy[i] * 4), true);
  b.set(jpeg, 6 + PHOTO.N + POINTS * 4);
  return b;
}

export function packLook(bytes) {
  const b = new Uint8Array(1 + bytes.length);
  b[0] = M_LOOK;
  b.set(bytes, 1);
  return b;
}

// Width and height written in a JPEG's header, or null. Read before decoding, so a small file that
// claims to be an enormous picture is never opened.
export function jpegSize(b) {
  if (b[0] !== 0xff || b[1] !== 0xd8) return null;
  for (let o = 2; o + 9 < b.length && b[o] === 0xff;) {
    const m = b[o + 1];
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) return { w: (b[o + 7] << 8) | b[o + 8], h: (b[o + 5] << 8) | b[o + 6] };
    o += 2 + ((b[o + 2] << 8) | b[o + 3]);
  }
  return null;
}

// The face points must describe a face of some size whose middle is in the picture.
function faceInside(L3, W, H) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < L3.length; i += 3) {
    x0 = Math.min(x0, L3[i]); x1 = Math.max(x1, L3[i]);
    y0 = Math.min(y0, L3[i + 1]); y1 = Math.max(y1, L3[i + 1]);
  }
  const x = (x0 + x1) / 2, y = (y0 + y1) / 2;
  return x1 - x0 > 16 && y1 - y0 > 16 && x > 0 && x < W && y > 0 && y < H;
}

// A control message: only the fields this program knows, each in the shape it should have.
const byte = (v) => Number.isInteger(v) && v >= 0 && v < 256;
const CONTROL = {
  have: byte, face: byte, refused: byte, limit: byte, ask: Number.isFinite, asked: Number.isFinite, clock: Number.isFinite,
  match: (v) => byte(v) && v <= 100,
  lost: (v) => Array.isArray(v) && v.length < 128,
};
export function readControl(text) {
  let m;
  try { m = typeof text === 'string' && text.length <= 4000 ? JSON.parse(text) : null; } catch { return null; }
  if (!m || typeof m !== 'object' || Array.isArray(m)) return null;
  const out = {};
  for (const [k, ok] of Object.entries(CONTROL)) if (Object.hasOwn(m, k) && ok(m[k])) out[k] = m[k];
  if (out.lost) out.lost = out.lost.filter(byte);
  for (const k of ['plain', 'resync', 'key', 'bye', 'compare', 'direct', 'weak', 'slides']) if (Object.hasOwn(m, k)) out[k] = !!m[k];
  return out;
}

// A piece of comparison video (VP8): whole pictures carry their size, which is read before anything opens them.
export function videoOk(key, b) {
  if (!b.length || (b[0] & 1) === (key ? 1 : 0)) return false;
  if (!key) return true;
  const w = (b[6] | (b[7] << 8)) & 0x3fff, h = (b[8] | (b[9] << 8)) & 0x3fff;
  return b.length > 10 && b[3] === 0x9d && b[4] === 1 && b[5] === 0x2a && w > 0 && h > 0 && w <= 1280 && h <= 1280;
}

// Returns the message, or null if it is not a valid one: the other side is never trusted blindly.
export function unpack(b) {
  const d = new DataView(b.buffer, b.byteOffset, b.byteLength);
  if (b[0] === M_LOOK) return b.length === 15 ? { type: M_LOOK, look: b.slice(1) } : null;
  if (b[0] === M_PHOTO && b.length > 6 + POINTS * 6) {
    const W = d.getUint16(2, true), H = d.getUint16(4, true);
    if (W < 64 || H < 64 || W > MAX_SIDE || H > MAX_SIDE) return null;
    const jpeg = b.slice(6 + POINTS * 6), size = jpegSize(jpeg);
    if (size?.w !== W || size.h !== H) return null;
    const L3 = new Float32Array(POINTS * 3);
    for (let i = 0; i < L3.length; i++) L3[i] = d.getInt16(6 + i * 2, true) / 16;
    return faceInside(L3, W, H) ? { type: M_PHOTO, epoch: b[1], W, H, L3, jpeg } : null;
  }
  const head = 6 + PHOTO.N + POINTS * 4;
  if (b[0] === M_SAMPLE && b.length > head) {
    const jpeg = b.slice(head), size = jpegSize(jpeg);
    if (!size?.w || !size.h || size.w > MAX_SIDE || size.h > MAX_SIDE) return null;
    const values = new Float32Array(PHOTO.N), xy = new Float32Array(POINTS * 2);
    for (let i = 0; i < PHOTO.N; i++) values[i] = PHOTO.dequantize(i, b[6 + i]);
    for (let i = 0; i < xy.length; i++) xy[i] = d.getInt16(6 + PHOTO.N + i * 2, true) / 4;
    return { type: M_SAMPLE, epoch: b[1], x: d.getUint16(2, true), y: d.getUint16(4, true), w: size.w, h: size.h, values, xy, jpeg };
  }
  return null;
}

// True if a motion packet is complete and names only channels that exist.
export function motionOk(b) {
  if (b.length < HEADER_BYTES + 1) return false;
  let P;
  try { P = getProfile((b[0] >> 4) & 7); } catch { return false; }
  const type = b[0] & 7;
  if (type === T_I_FULL) return b.length === HEADER_BYTES + P.N;
  if (type === T_P_PAIRS) {
    if (b.length !== HEADER_BYTES + 1 + 2 * b[HEADER_BYTES]) return false;
    for (let o = HEADER_BYTES + 1; o < b.length; o += 2) if (b[o] >= P.N) return false;
    return true;
  }
  if (type === T_P_MASK) {
    let n = 0;
    for (let ch = 0; ch < P.N; ch++) n += (b[HEADER_BYTES + (ch >> 3)] >> (ch & 7)) & 1;
    return b.length === HEADER_BYTES + P.maskBytes + n;
  }
  return false;
}

// { epoch, packet, detail } of one message on the motion channel, or null if it is not a valid one.
// A packet's own length is known from its first bytes, so two bytes more can only be the detail code.
export function splitMotion(b) {
  const p = b.subarray(1), cut = p.length - DETAIL_BYTES;
  if (motionOk(p)) return { epoch: b[0], packet: p, detail: null };
  if (cut > 0 && ((p[0] >> 4) & 7) === FACE.id && motionOk(p.subarray(0, cut))) return { epoch: b[0], packet: p.subarray(0, cut), detail: p.slice(cut) };
  return null;
}

// Sender: sends pictures a chunk at a time, only when the link has nothing more urgent to carry,
// so a photo never delays a motion packet.
export class Outbox {
  // as: which channel the chunks leave on.
  constructor(link, as = 'picture') {
    this.as = as;
    this.link = link; // send(bytes, size, now) → false when the packet was lost, then it is sent again
    this.queue = [];
    this.pos = 0;
    this.quick = null; // one small message that does not wait for a picture
  }
  get pending() { return this.queue.length; }
  get left() { return this.queue.reduce((n, m) => n + m.length, 0) - this.pos; }
  push(message) { this.queue.push(message); }
  // Drop what has not started. A message half-way through must finish, or the receiver would
  // glue its first half to the next one.
  cancelWaiting() { this.queue.length = Math.min(this.queue.length, this.pos ? 1 : 0); }
  // Stop at once, even half-way through: the receiver is told to forget what it has of that message.
  abort() { this.queue = []; this.quick = null; this.forget = this.forget || this.pos > 0; this.pos = 0; }
  pump(now) {
    if (this.forget) {
      if (!this.link.send({ [this.as]: new Uint8Array([2]) }, 1, now)) return;
      this.forget = false;
    }
    if (this.quick) {
      const c = new Uint8Array(1 + this.quick.length);
      c[0] = 3;
      c.set(this.quick, 1);
      if (!this.link.send({ [this.as]: c }, c.length, now)) return;
      this.quick = null;
    }
    // About 50 ms of the link per chunk; several small steps per call on a fast link.
    const size = Math.max(100, Math.min(1000, Math.round((this.link.capacityBps * 0.05) / 8)));
    for (let k = 0; k < 8 && this.queue.length && this.link.queueDelay(now) < 10; k++) {
      const m = this.queue[0], end = Math.min(m.length, this.pos + size);
      const c = new Uint8Array(1 + end - this.pos);
      c[0] = end === m.length ? 1 : 0;
      c.set(m.subarray(this.pos, end), 1);
      if (!this.link.send({ [this.as]: c }, c.length, now)) return;
      this.pos = end;
      if (end === m.length) { this.queue.shift(); this.pos = 0; }
    }
  }
}

// Receiver: chunks arrive complete and in order; returns the message when its last chunk is in.
export class Inbox {
  constructor() { this.parts = []; this.size = 0; }
  add(c) {
    if (c[0] === 2) { this.parts = []; this.size = 0; }
    if (c.length < 2) return null;
    if (c[0] === 3) return c.slice(1);
    this.parts.push(c.subarray(1));
    this.size += c.length - 1;
    if (this.size > MAX_MESSAGE || this.parts.length > MAX_CHUNKS) { this.parts = []; this.size = 0; return null; }
    if (!c[0]) return null;
    const b = new Uint8Array(this.size);
    let o = 0;
    for (const p of this.parts) { b.set(p, o); o += p.length; }
    this.parts = [];
    this.size = 0;
    return b;
  }
}
