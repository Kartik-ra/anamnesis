// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Is dead reckoning worth it on real faces? Replays recorded channel values through the real encoder, packets and
// decoder, and compares predictors at the SAME bit rate (each one is swept over the detail setting).
// Record in the running app:  const m = await import('/tools/predictorBench.js'); const rec = await m.record(25000);
// Then:                       m.compare(rec)
import { SemanticEncoder } from '../src/codec/encoder.js';
import { SemanticDecoder } from '../src/codec/decoder.js';
import { Predictor, MODE_DR, MODE_HOLD } from '../src/codec/predictor.js';

export function record(ms) {
  const own = SemanticEncoder.prototype.step;
  const rec = { t: [], v: [], profile: null };
  SemanticEncoder.prototype.step = function (values, tMs) {
    if (rec.profile !== this.profile) Object.assign(rec, { t: [], v: [], profile: this.profile });
    rec.t.push(tMs);
    rec.v.push(Float32Array.from(values));
    return own.call(this, values, tMs);
  };
  return new Promise((done) => setTimeout(() => { SemanticEncoder.prototype.step = own; done(rec); }, ms));
}

function random(seed) {
  return () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32);
}

// One call: error is the RMS distance from the truth on screen, in just-noticeable differences.
export function run(rec, { mode, tauMs, detail, loss = 0, delayMs = 60, seed = 1, repair = 'none' }) {
  const P = rec.profile, rnd = random(seed), t0 = rec.t[0];
  const enc = new SemanticEncoder({ profile: P, mode, detail });
  const dec = new SemanticDecoder();
  enc.mirror = new Predictor(P, mode, tauMs);
  dec.setProfile(P, mode);
  dec.predictor = new Predictor(P, mode, tauMs);
  // repair: 'report' = the receiver reports lost packets (the report itself can be lost and is then sent again);
  //         'echo'   = every packet also repeats, with fresh values, the channels of the packet before it.
  const reports = [], rndBack = random(seed + 100);
  if (repair === 'report') {
    dec.onLost = (seqs) => {
      let at = dec.lastArrival + delayMs;
      while (rndBack() < loss) at += 2 * delayMs + 50;
      reports.push({ at, seqs });
      bytes += 1 + seqs.length;
    };
  }
  const queue = [];
  let repeated = new Set(), bytes = 0, err = 0, n = 0, k = 0, last = t0;
  const end = rec.t[rec.t.length - 1];
  for (let now = t0; now < end; now += 16) {
    while (k < rec.t.length && rec.t[k] <= now) {
      if (repair === 'echo') { for (const ch of enc.carried[(enc.seq - 1) & 255] || []) if (!repeated.has(ch)) enc.owed.add(ch); repeated = new Set(enc.owed); }
      const pkt = enc.step(rec.v[k], rec.t[k] - t0);
      if (pkt) {
        bytes += pkt.length;
        if (rnd() >= loss) queue.push({ at: now + delayMs, pkt });
      }
      k++;
    }
    while (queue.length && queue[0].at <= now) dec.onPacket(queue.shift().pkt, now);
    for (let i = reports.length - 1; i >= 0; i--) if (reports[i].at <= now) enc.lost(reports.splice(i, 1)[0].seqs);
    const shown = dec.frame(now, (now - last) / 1000);
    last = now;
    if (!shown || now - t0 < 1500) continue;
    // what the viewer should see now: the face at the sender time this display instant stands for
    const at = now - delayMs;
    let j = Math.min(k, rec.t.length) - 1;
    while (j > 0 && rec.t[j] > at) j--;
    const a = rec.v[j], b = rec.v[Math.min(j + 1, rec.v.length - 1)];
    const f = Math.min(1, Math.max(0, (at - rec.t[j]) / Math.max(1, rec.t[Math.min(j + 1, rec.t.length - 1)] - rec.t[j])));
    for (let i = 0; i < P.N; i++) {
      const d = (shown[i] - (a[i] + (b[i] - a[i]) * f)) / P.JND[i];
      err += d * d;
      n++;
    }
  }
  return { kbps: (bytes * 8) / (end - t0), err: Math.sqrt(err / n) };
}

const at = (curve, kbps) => { // error at a given rate, on a line between the two nearest measured rates
  const c = [...curve].sort((a, b) => a.kbps - b.kbps);
  for (let i = 1; i < c.length; i++) {
    if (c[i].kbps >= kbps && c[i - 1].kbps <= kbps) return c[i - 1].err + ((c[i].err - c[i - 1].err) * (kbps - c[i - 1].kbps)) / (c[i].kbps - c[i - 1].kbps);
  }
  return null;
};

export function compare(rec, { rates = [1.5, 3, 6], losses = [0, 0.1, 0.4], taus = [30, 60, 140] } = {}) {
  const ways = [['hold', MODE_HOLD, 140], ...taus.map((t) => [`predict ${t} ms`, MODE_DR, t])];
  const out = { seconds: (rec.t[rec.t.length - 1] - rec.t[0]) / 1000, frames: rec.t.length, channels: rec.profile.N, table: [] };
  for (const loss of losses) {
    for (const [name, mode, tauMs] of ways) {
      const curve = [0.5, 0.75, 1, 1.5, 2, 3, 4.5, 7, 11].map((detail) => {
        const r = [1, 2, 3].map((seed) => run(rec, { mode, tauMs, detail, loss, seed }));
        return { kbps: r[0].kbps, err: r.reduce((s, x) => s + x.err, 0) / r.length };
      });
      out.table.push({ loss, name, ...Object.fromEntries(rates.map((k) => [`${k} kb/s`, +(at(curve, k) ?? NaN).toFixed(2)])), kbpsAtDetail1: +curve[2].kbps.toFixed(2) });
    }
  }
  return out;
}

// Ways to survive loss, at the same bit rate (repair traffic is counted).
export function compareRepair(rec, { rates = [1.5, 3], losses = [0, 0.05, 0.1, 0.2, 0.35], delayMs = 60 } = {}) {
  const table = [];
  for (const loss of losses) {
    for (const repair of ['none', 'echo', 'report']) {
      const curve = [0.5, 0.75, 1, 1.5, 2, 3, 4.5, 7, 11].map((detail) => {
        const r = [1, 2, 3, 4, 5].map((seed) => run(rec, { mode: MODE_DR, tauMs: 30, detail, loss, seed, repair, delayMs }));
        return { kbps: r.reduce((s, x) => s + x.kbps, 0) / r.length, err: r.reduce((s, x) => s + x.err, 0) / r.length };
      });
      table.push({ loss, repair, ...Object.fromEntries(rates.map((k) => [`${k} kb/s`, +(at(curve, k) ?? NaN).toFixed(3)])) });
    }
  }
  return table;
}
