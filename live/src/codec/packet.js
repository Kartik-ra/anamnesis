// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Binary packet format (all multi-byte fields little-endian).
//
//   byte 0   bits 0-2 packet type · bit 3 predictor mode (1 = dead reckoning) · bits 4-6 profile id
//   byte 1   sequence number (mod 256), lets the receiver count losses
//   byte 2-3 sender timestamp in ms since stream start (mod 65536; receiver unwraps)
//   body     depends on type:
//     P_PAIRS  : count (1 B) then count x [channel (1 B), value (1 B)]
//     P_MASK   : channel bitmask (ceil(N/8) B), then one value byte per set bit
//     I_FULL   : one value byte for every channel (a resync "keyframe", like an I-frame)
//     TEXT     : language (2 B ASCII) then UTF-8 text (captions)
//
// The encoder picks P_PAIRS or P_MASK, whichever is smaller for that packet.

import { getProfile } from './profile.js';

export const T_P_PAIRS = 1;
export const T_P_MASK = 2;
export const T_I_FULL = 3;
export const T_TEXT = 4;
export const HEADER_BYTES = 4;

function header(buf, type, mode, profileId, seq, tMs) {
  buf[0] = (type & 7) | ((mode & 1) << 3) | ((profileId & 7) << 4);
  buf[1] = seq & 255;
  buf[2] = tMs & 255;
  buf[3] = (tMs >>> 8) & 255;
}

// updates: array of [channel, quantisedValue], sorted by channel.
export function encodeMotion(profile, seq, tMs, mode, updates, full = false) {
  const N = profile.N;
  if (full) {
    const buf = new Uint8Array(HEADER_BYTES + N);
    header(buf, T_I_FULL, mode, profile.id, seq, tMs);
    for (const [ch, q] of updates) buf[HEADER_BYTES + ch] = q;
    return buf;
  }
  const pairsSize = 1 + updates.length * 2;
  const maskSize = profile.maskBytes + updates.length;
  if (pairsSize <= maskSize) {
    const buf = new Uint8Array(HEADER_BYTES + pairsSize);
    header(buf, T_P_PAIRS, mode, profile.id, seq, tMs);
    buf[HEADER_BYTES] = updates.length;
    let o = HEADER_BYTES + 1;
    for (const [ch, q] of updates) {
      buf[o++] = ch;
      buf[o++] = q;
    }
    return buf;
  }
  const buf = new Uint8Array(HEADER_BYTES + maskSize);
  header(buf, T_P_MASK, mode, profile.id, seq, tMs);
  let o = HEADER_BYTES + profile.maskBytes;
  for (const [ch, q] of updates) {
    buf[HEADER_BYTES + (ch >> 3)] |= 1 << (ch & 7);
    buf[o++] = q;
  }
  return buf;
}

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

export function encodeText(seq, tMs, lang, text) {
  const body = textEncoder.encode(text);
  const buf = new Uint8Array(HEADER_BYTES + 2 + body.length);
  header(buf, T_TEXT, 0, 0, seq, tMs);
  buf[4] = lang.charCodeAt(0) || 101;
  buf[5] = lang.charCodeAt(1) || 110;
  buf.set(body, 6);
  return buf;
}

// Returns { type, mode, profile, seq, t16, updates?: [[ch, q]], lang?, text? }
export function decodePacket(buf) {
  const type = buf[0] & 7;
  const mode = (buf[0] >> 3) & 1;
  const profileId = (buf[0] >> 4) & 7;
  const seq = buf[1];
  const t16 = buf[2] | (buf[3] << 8);
  const out = { type, mode, seq, t16 };
  if (type === T_TEXT) {
    out.lang = String.fromCharCode(buf[4], buf[5]);
    out.text = textDecoder.decode(buf.subarray(6));
    return out;
  }
  const profile = getProfile(profileId);
  out.profile = profile;
  out.updates = [];
  if (type === T_P_PAIRS) {
    const n = buf[HEADER_BYTES];
    for (let k = 0, o = HEADER_BYTES + 1; k < n; k++, o += 2) out.updates.push([buf[o], buf[o + 1]]);
  } else if (type === T_P_MASK) {
    let o = HEADER_BYTES + profile.maskBytes;
    for (let ch = 0; ch < profile.N; ch++) {
      if (buf[HEADER_BYTES + (ch >> 3)] & (1 << (ch & 7))) out.updates.push([ch, buf[o++]]);
    }
  } else if (type === T_I_FULL) {
    for (let ch = 0; ch < profile.N; ch++) out.updates.push([ch, buf[HEADER_BYTES + ch]]);
  }
  return out;
}

// Turns a wrapping 16-bit timestamp back into a full millisecond count.
export class Unwrapper {
  constructor() {
    this.last = null;
  }
  unwrap(t16) {
    if (this.last === null) {
      this.last = t16;
      return t16;
    }
    const base = this.last - (this.last & 0xffff);
    let t = base + t16;
    if (t < this.last - 32768) t += 65536;
    else if (t > this.last + 32768) t -= 65536;
    if (t > this.last) this.last = t;
    return t;
  }
}
