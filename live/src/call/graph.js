// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// The last minute of a call: how much this device sent, and how well the face it sent matched the camera.
// Two plots on one time axis, because the two have different units.

const SPAN = 60_000;
const W = 1000, LEFT = 74, RIGHT = 12, TOP = 10, H = 130, GAP = 34;
const X = (t, now) => LEFT + (W - LEFT - RIGHT) * (1 - (now - t) / SPAN);
const LOW = 500, HIGH = 2_000_000; // bits per second; a log scale, so 3 kb/s and 2 Mb/s fit on it
export const rateY = (bps) => TOP + H * (1 - Math.log(Math.min(HIGH, Math.max(LOW, bps)) / LOW) / Math.log(HIGH / LOW));
export const matchY = (score) => TOP + H + GAP + H * (1 - score / 100);

const SVG = 'http://www.w3.org/2000/svg';
const kbs = (b) => (b >= 1e6 ? `${b / 1e6} Mb/s` : `${b >= 1e4 ? Math.round(b / 1e3) : (b / 1e3).toFixed(1)} kb/s`);

export class LastMinute {
  constructor() { this.points = []; this.now = 0; }

  // sent: bits per second. limit: of the link. match, still: per cent, or null while there is no check.
  add(t, { sent, limit, match = null, still = null }) {
    this.now = t;
    this.points.push({ t, sent, limit, match, still });
    while (this.points[0].t < t - SPAN) this.points.shift();
  }

  // One line per unbroken stretch: where nothing was measured there is a gap.
  line(key, y) {
    let d = '', on = false;
    for (const p of this.points) {
      if (p[key] === null) { on = false; continue; }
      d += `${on ? 'L' : 'M'}${X(p.t, this.now).toFixed(1)} ${y(p[key]).toFixed(1)}`;
      on = true;
    }
    return d;
  }

  // The point measured nearest to a place on the drawing (x in its own units).
  near(x) {
    const t = this.now - SPAN * (1 - (x - LEFT) / (W - LEFT - RIGHT));
    return this.points.reduce((a, b) => (!a || Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a), null);
  }
}

export class Graph {
  constructor(svg, readout) {
    Object.assign(this, { svg, readout, at: null, data: new LastMinute() });
    const el = (tag, attrs, text) => {
      const e = document.createElementNS(SVG, tag);
      for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
      if (text) e.textContent = text;
      return svg.appendChild(e);
    };
    svg.setAttribute('viewBox', `0 0 ${W} ${TOP + 2 * H + GAP + 30}`);
    const row = (y, text) => {
      el('line', { x1: LEFT, x2: W - RIGHT, y1: y, y2: y, class: 'grid' });
      el('text', { x: LEFT - 10, y: y + 5, class: 'tick', 'text-anchor': 'end' }, text);
    };
    for (const [v, t] of [[1e3, '1 kb/s'], [1e4, '10'], [1e5, '100'], [1e6, '1000']]) row(rateY(v), t);
    for (const v of [0, 50, 100]) row(matchY(v), `${v} %`);
    for (const s of [60, 45, 30, 15, 0]) el('text', { x: X(-s * 1000, 0), y: matchY(0) + 24, class: 'tick', 'text-anchor': s === 60 ? 'start' : s ? 'middle' : 'end' }, s ? `${s} s ago` : 'now');
    this.lines = [['limit', rateY, 'back'], ['sent', rateY, 'sent'], ['still', matchY, 'back'], ['match', matchY, 'match']].map(([key, y, name]) => [key, y, el('path', { class: name })]);
    this.cross = el('line', { y1: TOP, y2: matchY(0), class: 'cross', visibility: 'hidden' });
    const move = (e) => { const b = svg.getBoundingClientRect(); this.at = ((e.clientX - b.left) / b.width) * W; this.tell(); };
    svg.addEventListener('pointermove', move);
    svg.addEventListener('pointerdown', move);
    svg.addEventListener('pointerleave', () => { this.at = null; this.tell(); });
  }

  clear() { this.data = new LastMinute(); this.draw(); }

  draw() {
    for (const [key, y, path] of this.lines) path.setAttribute('d', this.data.line(key, y));
    this.tell();
  }

  // The numbers under the pointer, or the newest ones.
  tell() {
    const p = this.at === null ? this.data.points.at(-1) : this.data.near(this.at);
    this.cross.setAttribute('visibility', this.at !== null && p ? 'visible' : 'hidden');
    if (!p) { this.readout.textContent = ''; return; }
    for (const k of ['x1', 'x2']) this.cross.setAttribute(k, X(p.t, this.data.now));
    const ago = Math.round((this.data.now - p.t) / 1000);
    this.readout.textContent = `${ago ? `${ago} s ago` : 'Now'}: sending ${kbs(p.sent)}, link limit ${kbs(p.limit).replace('.0 ', ' ')}` +
      (p.match === null ? '' : `, match ${p.match} %${p.still === null ? '' : ` (still photo ${p.still} %)`}`);
  }
}
