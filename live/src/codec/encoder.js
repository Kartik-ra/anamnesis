// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Semantic encoder: turns per-frame face measurements into tiny motion packets.
//
// Ideas from other fields meet here:
//  * psychophysics: a channel is sent only when it moves past its just-noticeable difference;
//  * game networking: the threshold is measured against the receiver's own dead-reckoning
//    prediction (a mirror of the decoder runs inside the encoder), so predictable motion is free;
//  * telephony: discontinuous transmission. If nothing is worth sending, nothing is sent,
//    plus a periodic full "I-packet" so a receiver that lost packets resynchronises;
//  * congestion control: a PI controller holds the bitrate under the link capacity, and a
//    rising queue (delay-based, like WebRTC's congestion control) backs off immediately.
//    Lag comes from queues, so we never let one build;
//  * selective repeat (TCP SACK), with a twist: when the receiver reports a lost packet, the channels
//    it carried are sent again with their value *now*. The old value would arrive already wrong.

import { Predictor, MODE_DR } from './predictor.js';
import { encodeMotion, encodeText } from './packet.js';

export class SemanticEncoder {
  constructor({ profile, mode = MODE_DR, detail = 1, iPacketMs = 3000 }) {
    this.profile = profile;
    this.mode = mode;
    this.detail = detail; // multiplies every JND: >1 = coarser and cheaper
    this.iPacketMs = iPacketMs;
    this.mirror = new Predictor(profile, mode);
    this.seq = 0;
    this.lastI = -Infinity;
    this.forceI = true;
    this.rc = { integral: 0, kp: 0.9, ki: 0.35 };
    this.carried = new Array(256); // channels each recent packet carried
    this.newest = new Map(); // channel → the packet that last carried it
    this.owed = new Set(); // channels the receiver is known to have missed
  }

  // The receiver reports packets that never came. Channels sent again since then are fine already.
  lost(seqs) {
    for (const s of seqs) {
      if (!Number.isInteger(s) || s < 0 || s > 255) continue; // from the other side: not trusted
      for (const ch of this.carried[s] || []) if (this.newest.get(ch) === s) this.owed.add(ch);
      this.carried[s] = null;
    }
  }

  forget() {
    this.carried.fill(null);
    this.newest.clear();
    this.owed.clear();
  }

  setMode(mode) {
    this.mode = mode;
    this.mirror = new Predictor(this.profile, mode);
    this.forget();
    this.forceI = true;
  }

  setProfile(profile) {
    this.profile = profile;
    this.mirror = new Predictor(profile, this.mode);
    this.forget();
    this.forceI = true;
  }

  // values: Float32Array(profile.N); tMs: integer ms since stream start.
  // Returns a packet (Uint8Array) or null when nothing needs sending.
  step(values, tMs) {
    const P = this.profile;
    const updates = [];
    const full = this.forceI || tMs - this.lastI >= this.iPacketMs;
    for (let i = 0; i < P.N; i++) {
      const q = P.quantize(i, values[i]);
      if (full) {
        updates.push([i, q]);
        continue;
      }
      const err = Math.abs(P.dequantize(i, q) - this.mirror.predict(i, tMs));
      if (err > P.JND[i] * this.detail || this.owed.has(i)) updates.push([i, q]);
    }
    if (updates.length === 0) return null;
    for (const [i, q] of updates) this.mirror.update(i, P.dequantize(i, q), tMs);
    if (full) {
      this.lastI = tMs;
      this.forceI = false;
    }
    const pkt = encodeMotion(P, this.seq, tMs, this.mode, updates, full);
    this.owed.clear();
    this.carried[this.seq] = updates.map((u) => u[0]);
    for (const [i] of updates) this.newest.set(i, this.seq);
    this.seq = (this.seq + 1) & 255;
    return pkt;
  }

  text(tMs, lang, s) {
    const pkt = encodeText(this.seq, tMs, lang, s);
    this.seq = (this.seq + 1) & 255;
    return pkt;
  }

  // Called about twice a second. PI control in log space with anti-windup, plus an
  // immediate back-off when the link queue grows (delay-based congestion signal).
  controlRate(measuredBps, targetBps, queueMs = 0) {
    if (!(targetBps > 0) || !(measuredBps >= 0)) return this.detail;
    const e = Math.log((measuredBps + 1) / targetBps) + (queueMs > 120 ? Math.log(1 + queueMs / 120) : 0);
    this.rc.integral = Math.max(-3, Math.min(3, this.rc.integral + e * 0.5));
    const logDetail = this.rc.kp * e + this.rc.ki * this.rc.integral;
    this.detail = Math.max(0.5, Math.min(10, Math.exp(logDetail)));
    return this.detail;
  }
}
