// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// A simulated network link, so both codecs can be tested on exactly the same conditions.
//
//  * capacity: bits per second; packets queue behind each other (serialisation delay)
//  * buffer: if the queue would delay a packet by more than maxQueueMs, it is dropped
//  * loss: random loss, either independent or bursty (Gilbert-Elliott model, as used to
//    model real wireless links)
//  * latency + jitter
//  * header model: bytes added per packet on the wire. ROHC (Robust Header Compression,
//    used by VoLTE) squeezes IP/UDP/RTP from 40 bytes to a few.

export const HEADER_MODELS = {
  payload: { label: 'Payload only', bytes: 0 },
  rohc: { label: 'ROHC headers (~4 B, as VoLTE)', bytes: 4 },
  rtp: { label: 'IPv4 + UDP + RTP (40 B)', bytes: 40 },
};

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class SimulatedLink {
  constructor({ seed = 7 } = {}) {
    this.capacityBps = 8000;
    this.lossRate = 0;
    this.bursty = false;
    this.latencyMs = 60;
    this.jitterMs = 15;
    this.maxQueueMs = 800;
    this.header = 'rohc';
    this.rand = mulberry32(seed);
    this.badState = false;
    this.busyUntil = 0;
    this.lastDelivery = 0;
    this.inFlight = [];
    this.onDeliver = null;
    this.history = []; // [timeMs, wireBytes] of everything offered, for bitrate meters
    this.stats = { sent: 0, delivered: 0, lostRandom: 0, lostOverflow: 0, payloadBytes: 0, wireBytes: 0 };
  }

  wireSize(payloadBytes) {
    return payloadBytes + HEADER_MODELS[this.header].bytes;
  }

  isLost() {
    if (!this.bursty) return this.rand() < this.lossRate;
    // Gilbert-Elliott: a "good" and a "bad" state; average loss equals lossRate, in bursts.
    const p = this.lossRate;
    const toBad = p * 0.25;
    const toGood = 0.25;
    if (this.badState) {
      if (this.rand() < toGood) this.badState = false;
    } else if (this.rand() < toBad / Math.max(1e-6, 1 - p)) {
      this.badState = true;
    }
    return this.badState;
  }

  send(payload, size, nowMs) {
    const wire = this.wireSize(size);
    this.stats.sent++;
    this.stats.payloadBytes += size;
    this.stats.wireBytes += wire;
    this.history.push([nowMs, wire]);
    const txMs = (wire * 8 * 1000) / Math.max(1, this.capacityBps);
    const start = Math.max(nowMs, this.busyUntil);
    if (start - nowMs > this.maxQueueMs) {
      this.stats.lostOverflow++;
      return false;
    }
    this.busyUntil = start + txMs;
    if (this.isLost()) {
      this.stats.lostRandom++;
      return false;
    }
    const jitter = (this.rand() * 2 - 1) * this.jitterMs;
    const at = Math.max(this.lastDelivery, this.busyUntil + this.latencyMs + jitter);
    this.lastDelivery = at;
    this.inFlight.push({ at, payload, size });
    return true;
  }

  // Call often (every animation frame); delivers everything that is due.
  pump(nowMs) {
    while (this.inFlight.length && this.inFlight[0].at <= nowMs) {
      const p = this.inFlight.shift();
      this.stats.delivered++;
      if (this.onDeliver) this.onDeliver(p.payload, p.size, nowMs);
    }
  }

  // Offered wire bitrate over the last windowMs.
  bitrate(nowMs, windowMs = 2000) {
    const from = nowMs - windowMs;
    while (this.history.length && this.history[0][0] < from - 10000) this.history.shift();
    let bytes = 0;
    for (let k = this.history.length - 1; k >= 0 && this.history[k][0] >= from; k--) bytes += this.history[k][1];
    return (bytes * 8 * 1000) / windowMs;
  }

  queueDelay(nowMs) {
    return Math.max(0, this.busyUntil - nowMs);
  }
}
