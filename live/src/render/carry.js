// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Keeps the realistic face moving between two pictures from the network. The motion numbers arrive far more often than a
// normal graphics chip can draw, so the last drawn head is moved, turned and resized to where the numbers say it is now.
const S = 512, MOST = 0.05, TURN = 0.09;
const most = (x, m) => Math.max(-m, Math.min(m, x));

// From the numbers a picture was drawn with to those of this moment, in parts of the square's side and radians.
// Kept small: a big movement needs a newly drawn picture, not a shifted one.
export function carried(drawn, now) {
  return {
    x: (drawn[3] + 1) / 2, y: (drawn[4] + 1) / 2,
    dx: most((now[3] - drawn[3]) / 2, MOST), dy: most((now[4] - drawn[4]) / 2, MOST),
    turn: most(((now[2] - drawn[2]) * Math.PI) / 180, TURN), grow: 1 + most(now[5] / drawn[5] - 1, MOST),
  };
}

// Is the network fast enough to be worth watching? Counts pictures over the last seconds, so one that hangs is noticed too.
export class Pace {
  constructor({ span = 4000, least = 4 } = {}) { Object.assign(this, { span, least, times: [], since: null, seen: null }); }
  // Called at every screen refresh. A pause (page hidden, other video shown) starts the count again.
  look(now) {
    if (this.seen === null || now - this.seen > 500) { this.since = now; this.times = []; }
    this.seen = now;
    this.times = this.times.filter((t) => now - t < this.span);
    return now - this.since < this.span || this.times.length >= this.least;
  }
  drew(now) { this.times.push(now); }
  restart() { this.seen = null; }
}

export class Carry {
  constructor() {
    this.head = Object.assign(document.createElement('canvas'), { width: S, height: S }).getContext('2d');
    const g = (this.soft = Object.assign(document.createElement('canvas'), { width: S, height: S }).getContext('2d'));
    const r = g.createRadialGradient(S / 2, S / 2, S * 0.3, S / 2, S / 2, S * 0.46);
    r.addColorStop(0, '#000');
    r.addColorStop(1, 'transparent');
    g.fillStyle = r;
    g.fillRect(0, 0, S, S);
  }
  // A new picture from the network, and the numbers it was drawn with.
  take(face, v) {
    const g = this.head;
    g.globalCompositeOperation = 'copy';
    g.drawImage(face, 0, 0);
    g.globalCompositeOperation = 'destination-in';
    g.drawImage(this.soft.canvas, 0, 0);
    this.drawn = Float32Array.from(v);
  }
  // Draws the moved head over what is already in the square.
  put(g, box, v) {
    const m = carried(this.drawn, v), k = box.side;
    g.save();
    g.beginPath();
    g.rect(box.x, box.y, k, k);
    g.clip();
    g.translate(box.x + (m.x + m.dx) * k, box.y + (m.y + m.dy) * k);
    g.rotate(m.turn);
    g.scale(m.grow, m.grow);
    g.drawImage(this.head.canvas, -m.x * k, -m.y * k, k, k);
    g.restore();
  }
}
