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

// The picture is bent as one piece: fully moved at the head, not at all at the edge. Nothing is drawn over anything, so no
// second outline can appear behind the head.
const VERTEX = 'attribute vec2 p; varying vec2 at; void main() { at = p * 0.5 + 0.5; at.y = 1.0 - at.y; gl_Position = vec4(p, 0.0, 1.0); }';
const PIXEL = `precision highp float; varying vec2 at; uniform sampler2D face; uniform vec4 m; uniform vec2 c;
void main() {
  float w = 1.0 - smoothstep(0.2, 0.48, distance(at, vec2(0.5)));
  vec2 d = at - c - m.xy * w;
  float a = -m.z * w, g = 1.0 / mix(1.0, m.w, w);
  gl_FragColor = texture2D(face, c + g * vec2(cos(a) * d.x - sin(a) * d.y, sin(a) * d.x + cos(a) * d.y));
}`;

export class Carry {
  constructor() {
    this.canvas = Object.assign(document.createElement('canvas'), { width: S, height: S });
    const g = (this.gl = this.canvas.getContext('webgl', { premultipliedAlpha: true, preserveDrawingBuffer: true, antialias: false }));
    if (!g) return; // the face is then shown as drawn
    const p = g.createProgram();
    for (const [type, text] of [[g.VERTEX_SHADER, VERTEX], [g.FRAGMENT_SHADER, PIXEL]]) {
      const s = g.createShader(type);
      g.shaderSource(s, text);
      g.compileShader(s);
      g.attachShader(p, s);
    }
    g.linkProgram(p);
    if (!g.getProgramParameter(p, g.LINK_STATUS)) { console.warn('carry', g.getProgramInfoLog(p)); this.gl = null; return; }
    g.useProgram(p);
    g.bindBuffer(g.ARRAY_BUFFER, g.createBuffer());
    g.bufferData(g.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), g.STATIC_DRAW);
    g.enableVertexAttribArray(0);
    g.vertexAttribPointer(g.getAttribLocation(p, 'p'), 2, g.FLOAT, false, 0, 0);
    g.bindTexture(g.TEXTURE_2D, g.createTexture());
    for (const [k, v] of [[g.TEXTURE_MIN_FILTER, g.LINEAR], [g.TEXTURE_MAG_FILTER, g.LINEAR], [g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE], [g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE]]) g.texParameteri(g.TEXTURE_2D, k, v);
    g.pixelStorei(g.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    this.m = g.getUniformLocation(p, 'm');
    this.c = g.getUniformLocation(p, 'c');
  }
  // A new picture from the network, and the numbers it was drawn with.
  take(face, v) {
    this.drawn = Float32Array.from(v);
    this.face = face;
    const g = this.gl;
    if (g && !g.isContextLost()) g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, g.RGBA, g.UNSIGNED_BYTE, face);
  }
  // That picture, moved to where the numbers say the head is now.
  at(v) {
    const g = this.gl;
    if (!g || g.isContextLost()) return this.face;
    const m = carried(this.drawn, v);
    g.uniform4f(this.m, m.dx, m.dy, m.turn, m.grow);
    g.uniform2f(this.c, m.x, m.y);
    g.drawArrays(g.TRIANGLES, 0, 3);
    return this.canvas;
  }
  close() { this.gl?.getExtension('WEBGL_lose_context')?.loseContext(); } // browsers allow only a few of these at a time
}
