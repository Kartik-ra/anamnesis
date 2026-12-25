// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Enhancement layer: a tiny real video of only the face, stabilised by the head motion the
// base layer already measures (so the codec never spends bits on head movement or on the
// background), and put back in place by the receiver. "Foveated" coding: nearly all bits go
// to the eyes and mouth, the part of a call people actually look at.
//
// Sender: crop a C x C window that follows the head (position, roll, scale), encode with the
// best browser codec. Each packet carries the 4 bytes of the window transform it was cut with,
// so the receiver can put it back exactly, whatever the motion stream is doing.
// Receiver: decode; the renderer pastes the window back with a soft oval edge.

import { PHOTO } from '../codec/photoProfile.js';

export const C = 128; // crop size in pixels
export const SPAN = 3.9; // crop side, in eye distances (face, hairline, chin)
export const DROP = 0.45; // crop centre below the eye/nose anchor, in eye distances

export async function bestCodec() {
  for (const codec of ['av01.0.04M.08', 'vp09.00.10.08', 'vp8']) {
    try {
      const e = await VideoEncoder.isConfigSupported({ codec, width: C, height: C, bitrate: 5000, framerate: 15, latencyMode: 'realtime' });
      const d = await VideoDecoder.isConfigSupported({ codec });
      if (e.supported && d.supported) return codec;
    } catch {}
  }
  return null;
}

export const codecName = (c) => (c.startsWith('av01') ? 'AV1' : c.startsWith('vp09') ? 'VP9' : 'VP8');

// Window transform from (quantised) global channels: frame = A * crop + b.
export function cropTransform(model, q) {
  const tx = PHOTO.dequantize(0, q[0]), ty = PHOTO.dequantize(1, q[1]);
  const roll = PHOTO.dequantize(2, q[2]), s = Math.exp(PHOTO.dequantize(3, q[3]));
  const iod = model.iod, k = (s * SPAN * iod) / C;
  const cr = Math.cos(roll) * k, sr = Math.sin(roll) * k;
  // Crop centre in the frame: the anchor moved by the head, plus the drop rotated with the head.
  const ax = model.mu[0] + tx * iod, ay = model.mu[1] + ty * iod;
  const dx = -Math.sin(roll) * DROP * iod * s, dy = Math.cos(roll) * DROP * iod * s;
  const cx = ax + dx, cy = ay + dy;
  // frame = [cr -sr; sr cr] * (u - C/2, v - C/2) + (cx, cy)
  return { a: cr, b: sr, c: -sr, d: cr, e: cx - (cr * C) / 2 + (sr * C) / 2, f: cy - (sr * C) / 2 - (cr * C) / 2 };
}

export class FaceVideo {
  constructor(link, codec) {
    this.link = link;
    this.codec = codec;
    this.crop = document.createElement('canvas');
    this.crop.width = this.crop.height = C;
    this.cctx = this.crop.getContext('2d');
    this.out = document.createElement('canvas'); // receiver: latest decoded face window
    this.out.width = this.out.height = C;
    this.octx = this.out.getContext('2d');
    this.seq = 0;
    this.expect = 0;
    this.needKey = true;
    this.waitingKey = true;
    this.bitrate = 0;
    this.lastEncode = 0;
    this.lastDecoded = 0;
    this.xf = null; // transform of the frame being shown
    this.pendingXf = new Map();
    this.log = [];
    this.onFrame = null;
    this.enabled = true;
    this.prev = null;
    this.configured = false;
    this.lastConfig = 0;
    // Token bucket (as in network traffic shaping): bytes are earned at the target bitrate and
    // spent by each encoded frame. Codecs overshoot at tiny bitrates; the bucket never lets the
    // layer exceed its share, it skips frames instead.
    this.tokens = 0;
    this.lastRefill = performance.now();
    this.encoder = new VideoEncoder({
      output: (chunk, meta) => {
        const data = new Uint8Array(chunk.byteLength);
        chunk.copyTo(data);
        const q = this.pendingXf.get(chunk.timestamp);
        this.pendingXf.delete(chunk.timestamp);
        // Fragment (like RTP): no single packet may hold the link for more than ~40 ms, so
        // motion packets can always slip in between the pieces of a large frame.
        const frag = Math.max(40, Math.round((this.link.capacityBps * 0.04) / 8));
        const total = Math.ceil(data.length / frag);
        const seq = this.seq++;
        const frags = [];
        for (let i = 0; i < total; i++) {
          frags.push({ face: true, seq, idx: i, total, type: chunk.type, ts: chunk.timestamp,
            data: data.subarray(i * frag, (i + 1) * frag), q });
        }
        this.outQueue.push(...frags);
        this.sent.set(seq, frags); // kept briefly, for resending lost pieces
        for (const k of this.sent.keys()) if (k < seq - 40) this.sent.delete(k);
        this.tokens -= data.length + 8 + 4 * (total - 1);
      },
      error: (e) => console.warn('face video encoder', e),
    });
    this.decoder = new VideoDecoder({
      output: (frame) => {
        const ts = frame.timestamp;
        this.octx.drawImage(frame, 0, 0, C, C);
        frame.close();
        this.sharpen();
        this.xf = this.decodingXf.get(ts) || this.xf;
        this.decodingXf.delete(ts);
        this.lastDecoded = performance.now();
        if (this.onFrame) this.onFrame(this.out, this.xf);
      },
      error: () => this.resetDecoder(),
    });
    this.decodingXf = new Map();
    this.outQueue = [];
    this.partial = new Map();
    this.sent = new Map();
    this.ready = new Map();
    this.nacked = new Map();
    this.highest = -1;
    this.gapSince = 0;
    this.resetDecoder();
  }

  resetDecoder() {
    this.waitingKey = true;
    try {
      if (this.decoder.state === 'configured') this.decoder.reset();
      this.decoder.configure({ codec: this.codec, optimizeForLatency: true });
    } catch (e) {
      console.warn('face video decoder', e);
    }
  }

  setBitrate(bps) {
    const target = Math.round(bps);
    const wasEnabled = this.enabled && this.configured;
    this.enabled = target >= 2000;
    if (!this.enabled) return;
    // The token bucket follows the target exactly. The encoder itself is reconfigured only on
    // big, lasting changes: every reconfigure costs a keyframe, ~5x a normal frame.
    const now = performance.now();
    const big = !this.encBitrate || Math.abs(target - this.encBitrate) / this.encBitrate > 0.5;
    this.bitrate = target;
    if (wasEnabled && !(big && now - this.lastConfig > 5000)) return;
    this.encBitrate = target;
    this.lastConfig = now;
    this.configured = true;
    try {
      this.encoder.configure({
        codec: this.codec, width: C, height: C, bitrate: target, framerate: 8,
        latencyMode: 'realtime', bitrateMode: 'variable',
      });
      this.needKey = true;
    } catch (e) {
      console.warn('face video config', e);
      this.enabled = false;
    }
  }

  // Sender: one tracked frame (source = the exact frame), q = quantised global channels [0..3].
  // tMs: sender time on the motion stream's clock, so the receiver can look up the face shape
  // (from the motion stream) at the instant this picture was taken.
  encode(source, model, q, now, tMs = 0) {
    if (!this.enabled || this.encoder.state !== 'configured') return;
    if (now - this.lastEncode < 66) return; // 15 fps at most
    const burst = (this.bitrate / 8) * 0.5; // at most half a second of bytes saved up
    this.tokens = Math.min(burst, this.tokens + ((now - this.lastRefill) / 1000) * (this.bitrate / 8));
    this.lastRefill = now;
    if (this.tokens < 0) return; // over budget: skip this frame
    if (this.encoder.encodeQueueSize > 1 || this.outQueue.length || this.link.queueDelay(now) > 60) return; // never build a queue
    this.lastEncode = now;
    const t = cropTransform(model, q);
    // Inverse of frame = M * crop, so drawing the frame lands the window on the canvas.
    const det = t.a * t.d - t.b * t.c;
    const ia = t.d / det, ib = -t.b / det, ic = -t.c / det, id = t.a / det;
    const ie = -(ia * t.e + ic * t.f), iff = -(ib * t.e + id * t.f);
    this.cctx.setTransform(ia, ib, ic, id, ie, iff);
    this.cctx.drawImage(source, 0, 0);
    this.cctx.setTransform(1, 0, 0, 1, 0, 0);
    this.denoise();
    const ts = Math.round(now * 1000);
    const xq = Uint8Array.from(q.slice(0, 4));
    xq.t = tMs; // 2 more bytes on the wire
    this.pendingXf.set(ts, xq);
    const frame = new VideoFrame(this.crop, { timestamp: ts });
    this.encoder.encode(frame, { keyFrame: this.needKey });
    this.needKey = false;
    frame.close();
  }

  // Sender: release queued fragments when the link is nearly idle. Call often.
  pump(now) {
    while (this.outQueue.length && this.link.queueDelay(now) < 30) {
      const p = this.outQueue.shift();
      const size = p.data.length + (p.idx === 0 ? 10 : 4); // header (+ window transform on the first)
      this.link.send(p, size, now);
      this.log.push([now, size]);
    }
  }

  // Sender: motion-adaptive temporal denoising (as in broadcast noise reducers). Where a pixel
  // barely changed, it is pulled towards its previous value, so webcam grain stops costing
  // bits; where it really moved (mouth, eyes), it passes through untouched.
  denoise() {
    const img = this.cctx.getImageData(0, 0, C, C);
    const d = img.data;
    if (!this.prev) {
      this.prev = new Float32Array(d.length);
      for (let i = 0; i < d.length; i++) this.prev[i] = d[i];
      return;
    }
    const p = this.prev;
    for (let i = 0; i < d.length; i += 4) {
      const diff = (Math.abs(d[i] - p[i]) + Math.abs(d[i + 1] - p[i + 1]) + Math.abs(d[i + 2] - p[i + 2])) / 3;
      const k = diff < 5 ? 0.25 : diff < 12 ? 0.5 : diff < 24 ? 0.8 : 1;
      for (let c = 0; c < 3; c++) {
        p[i + c] += (d[i + c] - p[i + c]) * k;
        d[i + c] = p[i + c];
      }
    }
    this.cctx.putImageData(img, 0, 0);
  }

  // Receiver: gentle unsharp mask, restoring edge contrast the low bitrate softened.
  sharpen(amount = 0.55) {
    const img = this.octx.getImageData(0, 0, C, C);
    const s = img.data;
    const src = new Uint8ClampedArray(s);
    const row = C * 4;
    for (let y = 1; y < C - 1; y++) {
      for (let x = 1; x < C - 1; x++) {
        const i = y * row + x * 4;
        for (let c = 0; c < 3; c++) {
          const blur = (src[i + c - 4] + src[i + c + 4] + src[i + c - row] + src[i + c + row]) / 4;
          s[i + c] = src[i + c] + amount * (src[i + c] - blur);
        }
      }
    }
    this.octx.putImageData(img, 0, 0);
  }

  // Sender: the receiver reports pieces missing (like RTCP NACK); resend them first.
  resend(seq, idxs) {
    const frags = this.sent.get(seq);
    if (!frags) { this.needKey = true; return; } // too old: a fresh keyframe instead
    const again = (idxs === 'all' ? frags : idxs.map((i) => frags[i]))
      .filter((p) => p && !this.outQueue.includes(p));
    this.outQueue.unshift(...again);
    for (const p of again) this.tokens -= p.data.length + 4;
  }

  // Receiver: a fragment arrived. Frames are reassembled, lost pieces requested again, and
  // frames decoded strictly in order; only a gap that resending cannot close within a second
  // costs a keyframe.
  receive(f) {
    const now = performance.now();
    if (f.seq < this.expect || this.ready.has(f.seq)) return; // late duplicate
    this.highest = Math.max(this.highest, f.seq);
    let part = this.partial.get(f.seq);
    if (!part) this.partial.set(f.seq, (part = { got: 0, maxIdx: -1, pieces: new Array(f.total) }));
    part.maxIdx = Math.max(part.maxIdx, f.idx);
    if (!part.pieces[f.idx]) {
      part.pieces[f.idx] = f.data;
      part.got++;
    }
    if (part.got === f.total) {
      this.partial.delete(f.seq);
      const n = part.pieces.reduce((a, b) => a + b.length, 0);
      const data = new Uint8Array(n);
      let o = 0;
      for (const b of part.pieces) { data.set(b, o); o += b.length; }
      this.ready.set(f.seq, { seq: f.seq, type: f.type, ts: f.ts, data, q: f.q });
    }
    this.drain();
    if (this.highest < this.expect) { this.gapSince = 0; return; }
    // Something before the newest piece is missing: ask for it again.
    for (let k = this.expect; k <= this.highest; k++) {
      if (this.ready.has(k)) continue;
      const pp = this.partial.get(k);
      let missing = 'all';
      if (pp) {
        const lim = k < this.highest ? pp.pieces.length : pp.maxIdx;
        missing = [];
        for (let i = 0; i < lim; i++) if (!pp.pieces[i]) missing.push(i);
        if (!missing.length) continue;
      }
      const last = this.nacked.get(k) || 0;
      if (now - last < 2 * this.link.latencyMs + 60) continue;
      this.nacked.set(k, now);
      setTimeout(() => this.resend(k, missing), this.link.latencyMs);
    }
    if (!this.gapSince) this.gapSince = now;
    if (now - this.gapSince > 1000) {
      // Resending did not close the gap: jump to the next complete keyframe, or ask for one.
      const keys = [...this.ready.values()].filter((r) => r.type === 'key').map((r) => r.seq);
      if (keys.length) this.expect = Math.min(...keys);
      else {
        this.expect = this.highest + 1;
        this.waitingKey = true;
        setTimeout(() => { this.needKey = true; }, this.link.latencyMs);
      }
      for (const k of [...this.ready.keys()]) if (k < this.expect) this.ready.delete(k);
      for (const k of [...this.partial.keys()]) if (k < this.expect) this.partial.delete(k);
      this.gapSince = 0;
      this.drain();
    }
  }

  drain() {
    while (this.ready.has(this.expect)) {
      const r = this.ready.get(this.expect);
      this.ready.delete(this.expect);
      this.receiveFrame(r);
      this.gapSince = 0;
    }
    for (const k of this.nacked.keys()) if (k < this.expect) this.nacked.delete(k);
  }

  receiveFrame(p) {
    if (p.seq !== this.expect) {
      // A gap breaks the chain until the next keyframe; ask for one (like RTCP PLI).
      this.waitingKey = true;
      setTimeout(() => { this.needKey = true; }, this.link.latencyMs);
    }
    this.expect = p.seq + 1;
    if (this.waitingKey && p.type !== 'key') return;
    this.waitingKey = false;
    this.decodingXf.set(p.ts, p.q);
    try {
      this.decoder.decode(new EncodedVideoChunk({ type: p.type, timestamp: p.ts, data: p.data }));
    } catch {
      this.resetDecoder();
    }
  }

  bps(now, windowMs = 2000) {
    while (this.log.length && this.log[0][0] < now - windowMs) this.log.shift();
    let b = 0;
    for (const [, n] of this.log) b += n;
    return (b * 8 * 1000) / windowMs;
  }

  staleMs(now) {
    return this.lastDecoded ? now - this.lastDecoded : Infinity;
  }
}
