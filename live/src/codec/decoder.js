// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Semantic decoder: rebuilds a continuous face from sparse packets.
//
// Packets update the shared predictor; every display frame asks the predictor where each
// channel should be *now* (dead reckoning), then a critically damped spring (physics) moves
// the displayed face there, so a late correction glides into place instead of snapping.
// If the link goes silent the face stays alive (blinks, breathes), the way game characters idle.

import { Predictor, MODE_DR, MODE_HOLD } from './predictor.js';
import { decodePacket, Unwrapper, T_TEXT } from './packet.js';

export class SemanticDecoder {
  constructor() {
    this.profile = null;
    this.predictor = null;
    this.unwrap = new Unwrapper();
    this.anchor = null; // maps sender clock to local clock
    this.lastArrival = -Infinity;
    this.lastSeq = null;
    this.stats = { received: 0, lost: 0, bytes: 0 };
    this.onText = null;
    this.onLost = null; // (sequence numbers that never came) => void, so the sender can repair them
    this.idle = null; // (profile, target, localMs) => void, adds idle motion during outages
  }

  setProfile(profile, mode, tMs = 0) {
    const old = this.predictor;
    this.profile = profile;
    this.predictor = new Predictor(profile, mode);
    if (old && old.profile === profile) {
      for (let i = 0; i < profile.N; i++) if (old.has[i]) this.predictor.update(i, old.value[i], tMs);
    }
    this.target = Float32Array.from(profile.REST);
    this.display = Float32Array.from(this.predictor.value);
    this.velocity = new Float32Array(profile.N);
    this.started = false;
  }

  onPacket(buf, localMs) {
    const p = decodePacket(buf);
    this.stats.received++;
    this.stats.bytes += buf.length;
    if (this.late(p)) return p; // overtaken on the way: its values are older than what is on screen
    if (this.lastSeq !== null) {
      const gap = (p.seq - this.lastSeq - 1 + 256) & 255;
      if (gap < 128) this.stats.lost += gap;
      if (gap && gap < 128 && this.onLost) this.onLost(Array.from({ length: gap }, (_, k) => (this.lastSeq + 1 + k) & 255));
    }
    this.lastSeq = p.seq;
    this.lastT16 = p.t16;
    this.lastArrival = localMs;
    const t = this.unwrap.unwrap(p.t16);
    if (p.type === T_TEXT) {
      if (this.onText) this.onText(p.text, p.lang);
      return p;
    }
    if (p.profile !== this.profile || p.mode !== this.predictor.mode) this.setProfile(p.profile, p.mode, t);
    const P = this.profile;
    for (const [ch, q] of p.updates) this.predictor.update(ch, P.dequantize(ch, q), t);
    if (!this.anchor || t >= this.anchor.ts) this.anchor = { ts: t, local: localMs };
    if (!this.started) {
      this.predictor.predictAll(t, this.display);
      this.started = true;
    }
    return p;
  }

  late(p) {
    if (this.lastSeq === null || p.type === T_TEXT || ((p.seq - this.lastSeq) & 255) < 128) return false;
    const age = (this.lastT16 - p.t16) & 0xffff;
    return age > 0 && age < 2000;
  }

  senderNow(localMs) {
    return this.anchor ? this.anchor.ts + (localMs - this.anchor.local) : 0;
  }

  silenceMs(localMs) {
    return localMs - this.lastArrival;
  }

  // Advances the displayed face to local time localMs; returns the display values.
  frame(localMs, dtS, stiffness = 34) {
    if (!this.started) return null;
    this.predictor.predictAll(this.senderNow(localMs), this.target);
    if (this.predictor.mode === MODE_DR && this.silenceMs(localMs) > 700 && this.idle) {
      this.idle(this.profile, this.target, localMs);
    }
    // Critically damped spring, solved exactly (x = target + (c1 + c2 t) e^-wt), so it is
    // stable at any frame rate: a slow or throttled frame can never make the face explode.
    const dt = Math.min(Math.max(dtS, 0), 0.25);
    const w = stiffness;
    const e = Math.exp(-w * dt);
    for (let i = 0; i < this.profile.N; i++) {
      const c1 = this.display[i] - this.target[i];
      const c2 = this.velocity[i] + w * c1;
      this.display[i] = this.target[i] + (c1 + c2 * dt) * e;
      this.velocity[i] = (c2 - w * (c1 + c2 * dt)) * e;
    }
    return this.display;
  }
}

export { MODE_DR, MODE_HOLD };
