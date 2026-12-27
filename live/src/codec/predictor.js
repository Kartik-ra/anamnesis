// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Shared dead-reckoning predictor.
//
// Borrowed from multiplayer-game networking (dead reckoning, IEEE 1278 DIS): the sender
// runs an exact copy of the receiver's predictor and transmits a channel only when the
// receiver's prediction would drift past the just-noticeable difference. When packets are
// lost, the receiver keeps predicting instead of freezing.
//
// It must be fully deterministic: the encoder's mirror and the decoder must compute the
// same numbers from the same updates. All times are integer milliseconds (sender clock).

export const MODE_HOLD = 0; // zero-order hold: what an ordinary keypoint stream does
export const MODE_DR = 1; // first-order dead reckoning with damped extrapolation

// Extrapolation decays: predictions level off instead of running away. 30 ms beat the earlier
// 140 ms at equal bit rate in 11 of 12 comparisons on recorded faces (tools/predictorBench.js, results/codec_v2/live_predictor.json); 140 ms overshot after lost packets.
const TAU_MS = 30;
const MAX_GAP_MS = 400; // updates further apart than this carry no velocity information

export class Predictor {
  constructor(profile, mode = MODE_DR, tauMs = TAU_MS) {
    this.profile = profile;
    this.tauMs = tauMs;
    this.mode = mode;
    const n = profile.N;
    this.value = Float32Array.from(profile.REST);
    this.vel = new Float32Array(n);
    this.t = new Float64Array(n);
    this.has = new Uint8Array(n);
  }

  // Record a received (or, on the sender, a transmitted) value for channel i at time tMs.
  update(i, v, tMs) {
    if (this.mode === MODE_DR && this.has[i]) {
      const dt = tMs - this.t[i];
      if (dt > 0 && dt <= MAX_GAP_MS) {
        let vel = ((v - this.value[i]) / dt) * 1000; // units per second
        const lim = this.profile.MAX_VEL[i];
        vel = vel > lim ? lim : vel < -lim ? -lim : vel;
        this.vel[i] = vel;
      } else {
        this.vel[i] = 0;
      }
    } else {
      this.vel[i] = 0;
    }
    this.value[i] = v;
    this.t[i] = tMs;
    this.has[i] = 1;
  }

  predict(i, tMs) {
    if (!this.has[i] || this.mode === MODE_HOLD || this.vel[i] === 0) return this.value[i];
    const dt = tMs - this.t[i];
    if (dt <= 0) return this.value[i];
    const ext = (this.vel[i] * this.tauMs * (1 - Math.exp(-dt / this.tauMs))) / 1000;
    return this.profile.clamp(i, this.value[i] + ext);
  }

  predictAll(tMs, out) {
    for (let i = 0; i < this.profile.N; i++) out[i] = this.predict(i, tMs);
    return out;
  }
}
