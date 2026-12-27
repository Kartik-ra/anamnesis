// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// How old is the face on the screen? The two devices' clocks differ, so they are compared first
// the way NTP does it: of several question-and-answer trips, the fastest one is trusted.

export class DelayMeter {
  constructor() {
    this.trips = []; // [round trip, their clock minus ours]
    this.offset = null;
    this.log = [];
  }

  // We asked at t0, they answered with their clock, we heard it at t1.
  pong(t0, theirs, t1) {
    if (!(t1 >= t0) || !Number.isFinite(theirs)) return;
    this.trips.push([t1 - t0, theirs - (t0 + t1) / 2]);
    if (this.trips.length > 12) this.trips.shift();
    this.offset = this.trips.reduce((a, b) => (b[0] < a[0] ? b : a))[1];
  }

  // A motion packet came in. taken: when its camera frame was taken, on the sender's clock.
  packet(taken) { this.newest = taken; }

  // A picture showing the packet taken at that time is on the screen now. smoothMs: how far the smoothing trails behind.
  shown(now, smoothMs, taken = this.newest) {
    if (this.offset === null || taken === undefined || taken === this.counted) return;
    this.counted = taken;
    // Packets carry only 16 bits of time, so somebody who joined late is off by whole turns of 65.536 s.
    const d = now - (taken - this.offset);
    this.log.push(d - Math.round(d / 65536) * 65536 + smoothMs);
    if (this.log.length > 60) this.log.shift();
  }

  median() {
    if (this.log.length < 5) return null;
    const s = [...this.log].sort((a, b) => a - b);
    return s[s.length >> 1];
  }
}
