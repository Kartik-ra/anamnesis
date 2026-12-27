// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Voice pitch on the sender, to pick the avatar's look. Autocorrelation pitch tracking (the
// classic speech-processing method); the median fundamental frequency of voiced speech over the
// last seconds decides: typical adult male voices sit around 85-155 Hz, female around 165-255 Hz.
// This is a guess from the voice only and can be wrong; the receiver can always override it.

export class VoiceStyle {
  constructor(onStyle) {
    this.onStyle = onStyle;
    this.f0 = [];
    this.style = null;
  }

  // node: a WebAudio source node (microphone or the test clip's audio).
  start(ctx, node) {
    this.stop();
    this.ctx = ctx;
    this.an = ctx.createAnalyser();
    this.an.fftSize = 2048;
    node.connect(this.an);
    // The browser only processes audio that reaches an output: feed a silent one.
    const mute = ctx.createGain();
    mute.gain.value = 0;
    this.an.connect(mute).connect(ctx.destination);
    this.buf = new Float32Array(this.an.fftSize);
    this.timer = setInterval(() => this.step(), 60);
  }

  stop() {
    clearInterval(this.timer);
    this.timer = null;
    this.f0 = []; // a new speaker starts a fresh estimate
  }

  step() {
    const b = this.buf, sr = this.ctx.sampleRate;
    this.an.getFloatTimeDomainData(b);
    let rms = 0;
    for (const x of b) rms += x * x;
    rms = Math.sqrt(rms / b.length);
    if (rms < 0.015) return; // silence
    // Normalised autocorrelation over 70-350 Hz lags.
    const minLag = Math.floor(sr / 350), maxLag = Math.floor(sr / 70);
    let best = 0, bestLag = 0;
    for (let lag = minLag; lag <= maxLag; lag++) {
      let s = 0, e1 = 0, e2 = 0;
      for (let i = 0; i + lag < b.length; i += 2) {
        s += b[i] * b[i + lag];
        e1 += b[i] * b[i];
        e2 += b[i + lag] * b[i + lag];
      }
      const r = s / Math.sqrt(e1 * e2 + 1e-12);
      if (r > best) { best = r; bestLag = lag; }
    }
    if (best < 0.6) return; // not clearly voiced
    this.f0.push(sr / bestLag);
    if (this.f0.length > 60) this.f0.shift();
    if (this.f0.length < 12) return;
    const m = [...this.f0].sort((a, b2) => a - b2)[this.f0.length >> 1];
    this.median = m;
    const s = m >= 178 ? 'feminine' : m <= 162 ? 'masculine' : this.style;
    if (s && s !== this.style) {
      this.style = s;
      this.onStyle(s, m);
    }
  }
}
