// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// The voice of a relayed call: Opus at 12 kb/s in pieces of 60 ms, with the browser's own codec.

const RATE = 48000, WAIT_S = 0.15, MAX_WAIT_S = 0.8;

export class VoiceOut {
  constructor(track, send) {
    if (typeof MediaStreamTrackProcessor === 'undefined' || typeof AudioEncoder === 'undefined') throw new Error('this browser cannot send sound on a network that blocks direct calls. Use Chrome or Edge.');
    this.reader = new MediaStreamTrackProcessor({ track }).readable.getReader();
    this.enc = new AudioEncoder({ output: (p) => { const b = new Uint8Array(p.byteLength); p.copyTo(b); if (!this.closed) send(b); }, error: () => this.close() });
    this.run().catch(() => this.close());
  }
  async run() {
    for (;;) {
      const { value: d, done } = await this.reader.read();
      if (done || this.closed) { d?.close(); return; }
      const data = new Float32Array(d.numberOfFrames), { sampleRate, numberOfFrames, timestamp } = d;
      d.copyTo(data, { planeIndex: 0, format: 'f32-planar' });
      d.close();
      if (this.enc.state === 'unconfigured') this.enc.configure({ codec: 'opus', sampleRate, numberOfChannels: 1, bitrate: 12_000, opus: { frameDuration: 60_000, application: 'voip' } });
      this.enc.encode(new AudioData({ format: 'f32-planar', sampleRate, numberOfFrames, numberOfChannels: 1, timestamp, data }));
    }
  }
  close() {
    if (this.closed) return;
    this.closed = true;
    this.reader.cancel().catch(() => {});
    if (this.enc.state !== 'closed') this.enc.close();
  }
}

export class VoiceIn {
  constructor(ready) {
    this.ctx = new AudioContext({ sampleRate: RATE });
    this.out = this.ctx.createMediaStreamDestination();
    this.at = 0;
    this.i = 0;
    ready(this.out.stream);
  }
  add(data) {
    if (this.closed || data.length < 1 || data.length > 1500) return;
    if (!this.dec || this.dec.state === 'closed') {
      this.dec = new AudioDecoder({ output: (d) => this.play(d), error: () => {} }); // damaged sound: the next piece gets a new decoder
      this.dec.configure({ codec: 'opus', sampleRate: RATE, numberOfChannels: 1 });
    }
    this.dec.decode(new EncodedAudioChunk({ type: 'key', timestamp: this.i++ * 60_000, data }));
  }
  play(d) {
    const x = new Float32Array(d.numberOfFrames), now = this.ctx.currentTime;
    d.copyTo(x, { planeIndex: 0, format: 'f32-planar' });
    d.close();
    if (this.closed || this.at > now + MAX_WAIT_S) return; // too far behind: leave a piece out
    if (this.at < now + 0.01) this.at = now + WAIT_S;
    const buf = this.ctx.createBuffer(1, x.length, RATE), s = this.ctx.createBufferSource();
    buf.copyToChannel(x, 0);
    s.buffer = buf;
    s.connect(this.out);
    s.start(this.at);
    this.at += buf.duration;
  }
  close() {
    this.closed = true;
    if (this.dec && this.dec.state !== 'closed') this.dec.close();
    this.ctx.close();
  }
}
