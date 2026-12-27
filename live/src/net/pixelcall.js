// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// The comparison: an ordinary pixel video call (VP8 via WebCodecs) over the *same* simulated
// link. It behaves like a real call: lost or late frames break the decoding chain, so the
// receiver must wait for the next keyframe (it asks for one, like an RTCP PLI), and the picture freezes.

// Resolution and frame rate follow the bitrate, the way real WebRTC calls adapt
// (more pixels than the bitrate can feed only makes every frame blurrier).
const LADDER = [
  { minBps: 0, w: 320, h: 240, fps: 15 },
  { minBps: 250_000, w: 480, h: 360, fps: 24 },
  { minBps: 600_000, w: 640, h: 480, fps: 30 },
  { minBps: 1_500_000, w: 960, h: 720, fps: 30 },
];
const rungFor = (bps) => LADDER.filter((r) => bps >= r.minBps).pop();


// The rung's number of pixels in the shape of the source, never more than the source has: a phone held upright sends an upright picture.
export function shaped(rung, sw, sh) {
  const k = Math.min(1, Math.sqrt((rung.w * rung.h) / (sw * sh))), even = (x) => 2 * Math.round((x * k) / 2);
  return { ...rung, w: even(sw), h: even(sh) };
}

export class PixelCall {
  constructor(outCanvas, link) {
    this.out = outCanvas;
    this.ctx = outCanvas.getContext('2d');
    this.link = link;
    this.supported = typeof VideoEncoder !== 'undefined' && typeof VideoDecoder !== 'undefined';
    this.src = null;
    this.grab = document.createElement('canvas');
    this.gctx = this.grab.getContext('2d');
    this.ctx.imageSmoothingQuality = 'high';
    this.rung = LADDER[0];
    this.seq = 0;
    this.expectSeq = 0;
    this.needKey = true;
    this.waitingKey = true;
    this.lastFrameAt = 0;
    this.lastCapture = 0;
    this.shown = [];
    this.bitrateBps = 0;
    this.codec = 'vp8'; // set to the same codec as Anamnesis's face layer, for a fair comparison
    link.onDeliver = (payload, size, now) => this.receive(payload, now);
  }

  async start(sourceEl, bitrateBps) {
    if (!this.supported) return false;
    this.src = sourceEl;
    this.makeDecoder();
    this.resetDecoder();
    this.encoder = new VideoEncoder({
      output: (chunk) => {
        const data = new Uint8Array(chunk.byteLength);
        chunk.copyTo(data);
        const pkt = { seq: this.seq++, type: chunk.type, ts: chunk.timestamp, data };
        this.link.send(pkt, chunk.byteLength, performance.now());
      },
      error: (e) => console.warn('pixel encoder', e),
    });
    this.setBitrate(bitrateBps);
    return true;
  }

  makeDecoder() {
    this.decoder = new VideoDecoder({
      output: (frame) => {
        // Show the decoded picture at its own resolution; the page scales it once.
        if (this.out.width !== frame.displayWidth || this.out.height !== frame.displayHeight) {
          this.out.width = frame.displayWidth;
          this.out.height = frame.displayHeight;
          this.ctx.imageSmoothingQuality = 'high';
        }
        this.ctx.drawImage(frame, 0, 0);
        frame.close();
        this.lastFrameAt = performance.now();
        this.shown.push(this.lastFrameAt);
      },
      error: () => {
        // An error closes a decoder for good: go on with a new one.
        if (!this.decoder) return;
        this.waitingKey = true;
        this.makeDecoder();
        this.resetDecoder();
      },
    });
  }

  // End of call: release the encoder and decoder and blank the picture.
  stop() {
    for (const c of [this.encoder, this.decoder]) {
      try { if (c && c.state !== 'closed') c.close(); } catch { /* already closed */ }
    }
    this.encoder = this.decoder = this.src = null;
    this.bitrateBps = 0;
    this.seq = this.expectSeq = 0;
    this.needKey = this.waitingKey = true;
    this.lastFrameAt = 0;
    this.shown = [];
    this.ctx.clearRect(0, 0, this.out.width, this.out.height);
  }

  resetDecoder() {
    try {
      if (this.decoder.state === 'configured') this.decoder.reset();
      this.decoder.configure({ codec: this.codec });
    } catch (e) {
      console.warn('pixel decoder', e);
    }
  }

  setBitrate(bps) {
    if (!this.encoder) return;
    const target = Math.max(1000, Math.round(bps * 0.9));
    if (Math.abs(target - this.bitrateBps) < 50) return;
    this.bitrateBps = target;
    const r = rungFor(target);
    // Never encode more pixels than the source has.
    const sw = this.src?.videoWidth || 640, sh = this.src?.videoHeight || this.src?.height || 480, most = Math.max(sw, sh);
    this.shape = sw + 'x' + sh;
    this.rung = shaped(r.w > most ? LADDER.filter((x) => x.w <= most).pop() || LADDER[0] : r, sw, sh);
    this.grab.width = this.rung.w;
    this.grab.height = this.rung.h;
    try {
      this.encoder.configure({
        codec: this.codec, width: this.rung.w, height: this.rung.h, bitrate: target, framerate: this.rung.fps,
        latencyMode: 'realtime', bitrateMode: 'constant',
      });
      this.needKey = true;
    } catch (e) {
      console.warn('pixel encoder config', e);
    }
  }

  tick(nowMs) {
    if (!this.encoder || !this.src || this.encoder.state !== 'configured') return;
    if (nowMs - this.lastCapture < 1000 / this.rung.fps) return;
    if (this.src.readyState < 2) return;
    this.lastCapture = nowMs;
    if (this.src.videoWidth && this.shape !== this.src.videoWidth + 'x' + (this.src.videoHeight || this.src.height)) { // the phone was turned
      const bps = this.bitrateBps / 0.9;
      this.bitrateBps = 0;
      this.setBitrate(bps);
    }
    if (this.encoder.encodeQueueSize > 2) return; // encoder is behind: drop the frame
    if (this.preprocess) this.preprocess(this.gctx, this.src, this.rung.w, this.rung.h);
    else this.gctx.drawImage(this.src, 0, 0, this.rung.w, this.rung.h);
    const frame = new VideoFrame(this.grab, { timestamp: Math.round(nowMs * 1000) });
    this.encoder.encode(frame, { keyFrame: this.needKey });
    this.needKey = false;
    frame.close();
  }

  receive(pkt, nowMs) {
    if (!this.decoder) return; // call ended while packets were still on the link
    if (pkt.seq !== this.expectSeq) {
      // Gap: the decoding chain is broken until the next keyframe arrives.
      this.waitingKey = true;
      this.requestKey();
    }
    this.expectSeq = pkt.seq + 1;
    if (this.waitingKey && pkt.type !== 'key') return;
    this.waitingKey = false;
    try {
      this.decoder.decode(new EncodedVideoChunk({ type: pkt.type, timestamp: pkt.ts, data: pkt.data }));
    } catch {
      this.waitingKey = true;
    }
  }

  // Ask the sender for a keyframe (in a two-device call this goes over the network).
  requestKey() {
    setTimeout(() => { this.needKey = true; }, this.link.latencyMs);
  }

  fps(nowMs) {
    while (this.shown.length && this.shown[0] < nowMs - 2000) this.shown.shift();
    return this.shown.length / 2;
  }

  get resolution() {
    return `${this.rung.w}×${this.rung.h} @ ${this.rung.fps} fps`;
  }

  frozenMs(nowMs) {
    return this.lastFrameAt ? nowMs - this.lastFrameAt : Infinity;
  }
}
