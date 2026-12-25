// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Reliable, low-priority delivery of face samples over the same link as the motion stream.
//
// Samples are cut into small chunks and sent only into spare capacity, and only while the
// link queue is nearly empty, so they can never delay a motion packet (the same idea as
// LEDBAT / "scavenger" background transfers). Lost chunks are re-sent after the receiver's
// acknowledgement fails to arrive. The receiver installs a sample only once it is complete.

// A chunk occupies the link for at most ~25 ms, so a motion packet never waits longer than that.
const CHUNK_AIRTIME_S = 0.025;
const CHUNK_OVERHEAD = 6; // sample id, chunk index, chunk count

export class SampleTransfer {
  constructor(link, onComplete) {
    this.link = link;
    this.onComplete = onComplete;
    this.queue = [];
    this.current = null;
    this.nextAllowed = 0;
    this.got = new Map(); // receiver: id -> Set of chunk indices
    this.log = []; // [time, bytes] of chunks sent, for the bitrate readout
    this.bytesSent = 0;
    this.delivered = 0;
  }

  reset() {
    this.queue = [];
    this.current = null;
    this.got.clear();
  }

  // sample.bytes: its full encoded size (JPEG patch + face points + values).
  send(sample) {
    this.queue.push(sample);
  }

  get pending() {
    return this.queue.length + (this.current ? 1 : 0);
  }

  // Call often. spareBps: the capacity the motion stream is not using.
  pump(now, spareBps) {
    if (!this.current) {
      const s = this.queue.shift();
      if (!s) return;
      const chunk = Math.round(Math.min(1200, Math.max(60, (this.link.capacityBps * CHUNK_AIRTIME_S) / 8)));
      const total = Math.ceil(s.bytes / chunk);
      this.current = { s, total, chunk, next: 0, acked: new Set(), lastSent: new Float64Array(total), retry: [] };
    }
    const c = this.current;
    if (c.acked.size === c.total) {
      this.current = null;
      return;
    }
    if (now < this.nextAllowed || this.link.queueDelay(now) > 10) return;
    let idx = -1;
    const rtt = 2 * this.link.latencyMs + 80;
    if (c.next < c.total) idx = c.next++;
    else {
      for (let i = 0; i < c.total; i++) {
        if (!c.acked.has(i) && now - c.lastSent[i] > rtt) { idx = i; break; }
      }
    }
    if (idx < 0) return;
    const size = Math.min(c.chunk, c.s.bytes - idx * c.chunk) + CHUNK_OVERHEAD;
    c.lastSent[idx] = now;
    this.link.send({ sample: c.s, idx, total: c.total }, size, now);
    this.log.push([now, size]);
    this.bytesSent += size;
    this.nextAllowed = now + ((size * 8) / Math.max(spareBps, 300)) * 1000;
  }

  // Receiver side: a chunk arrived.
  receive(p) {
    const id = p.sample.id;
    let set = this.got.get(id);
    if (!set) this.got.set(id, (set = new Set()));
    if (set.has(-1)) return; // already complete
    set.add(p.idx);
    // Acknowledgement on the reverse path (tiny, assumed to arrive after one-way latency).
    const c = this.current;
    setTimeout(() => { if (c && c.s.id === id) c.acked.add(p.idx); }, this.link.latencyMs);
    if (set.size === p.total) {
      set.clear();
      set.add(-1);
      this.delivered++;
      this.onComplete(p.sample);
    }
  }

  bitrate(now, windowMs = 2000) {
    while (this.log.length && this.log[0][0] < now - windowMs) this.log.shift();
    let b = 0;
    for (const [, n] of this.log) b += n;
    return (b * 8 * 1000) / windowMs;
  }
}
