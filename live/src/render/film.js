// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// The live 3D cartoon: a film-style character that moves with the received face.
//
// Eight characters were drawn once from text and painted with 20 mouths, 4 blinks, 4 gaze directions and 2 brow
// positions each (kaggle/avatar_characters, live/tools/build_characters.py). The receiver picks the character from the
// 14-byte look, recolours hair, skin and clothes to the caller's, blends the painted mouths and eyes to the received
// expression, and turns the head by moving a depth grid. The caller's own picture is never needed.
import { asset } from '../base.js';

import * as THREE from 'three';
import { AVATAR } from '../codec/schema.js';

const I = Object.fromEntries(AVATAR.names.map((n, i) => [n, i]));
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const DIR = asset('characters');

const VERT = /* glsl */`
attribute float follow, depth;
uniform vec3 rot;      // pitch, yaw, roll
uniform vec2 centre, shift;
uniform float zoom, lean;
varying vec2 vUv;
void main() {
  vUv = uv;
  vec2 p = position.xy - centre;
  float cy = cos(rot.y), sy = sin(rot.y), cp = cos(rot.x), sp = sin(rot.x), cr = cos(rot.z), sr = sin(rot.z);
  vec3 q = vec3(cy * p.x + sy * depth, p.y, cy * depth - sy * p.x);
  q = vec3(q.x, cp * q.y + sp * q.z, 0.0);
  q.xy = vec2(cr * q.x - sr * q.y, sr * q.x + cr * q.y);
  vec2 body = vec2(p.x + lean * p.y * 0.12, p.y);
  vec2 xy = mix(body, q.xy, follow) * zoom + centre + shift * mix(0.6, 1.0, follow);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(xy, 0.0, 1.0);
}`;

const FRAG = /* glsl */`
precision highp float;
uniform sampler2D base, atlas, parts;
uniform vec4 mouthBox, eyeBox;     // x, y, w, h in picture units, y down
uniform vec4 mouthCell, eyeCell;   // cell size and origin in the atlas
uniform vec4 mw;                   // row, row mix, smile column, smile mix
uniform float round_, browUp, browDown;
uniform vec2 blink;                // frame, mix
uniform vec4 gaze;                 // left, right, up, down
uniform vec3 hairGain, skinGain, clothGain;
varying vec2 vUv;

vec3 mouthAt(vec2 q, float col, float row) { return texture2D(atlas, mouthCell.zw + mouthCell.xy * (vec2(col, row) + q)).rgb; }
vec3 eyeAt(vec2 q, float k) { return texture2D(atlas, eyeCell.zw + eyeCell.xy * (vec2(mod(k, 3.0), floor(k / 3.0)) + q)).rgb; }
float inside(vec2 q, float f) { vec2 e = smoothstep(vec2(0.0), vec2(f), q) * smoothstep(vec2(0.0), vec2(f), 1.0 - q); return e.x * e.y; }

void main() {
  vec4 px = texture2D(base, vUv);
  vec3 c = px.rgb;
  vec2 p = vec2(vUv.x, 1.0 - vUv.y);

  vec2 q = (p - mouthBox.xy) / mouthBox.zw;
  if (q.x > 0.0 && q.y > 0.0 && q.x < 1.0 && q.y < 1.0) {
    vec2 s = clamp(q, 0.01, 0.99);
    vec3 a = mix(mix(mouthAt(s, mw.z, mw.x), mouthAt(s, mw.z + 1.0, mw.x), mw.w), mouthAt(s, 3.0, mw.x), round_);
    vec3 b = mix(mix(mouthAt(s, mw.z, mw.x + 1.0), mouthAt(s, mw.z + 1.0, mw.x + 1.0), mw.w), mouthAt(s, 3.0, mw.x + 1.0), round_);
    c = mix(c, mix(a, b, mw.y), inside(q, 0.16));
  }
  q = (p - eyeBox.xy) / eyeBox.zw;
  if (q.x > 0.0 && q.y > 0.0 && q.x < 1.0 && q.y < 1.0) {
    // Brows slide: the upper part of the picture is read from a little lower (raised) or higher (frowning).
    float lift = (1.0 - smoothstep(0.34, 0.56, q.y)) * smoothstep(0.0, 0.12, q.y);
    vec2 s = clamp(q + vec2(browDown * 0.035 * sign(q.x - 0.5) * lift, (browUp * 0.10 - browDown * 0.06) * lift), 0.01, 0.99);
    vec3 n = eyeAt(s, 0.0);
    vec3 e = n + gaze.x * (eyeAt(s, 5.0) - n) + gaze.y * (eyeAt(s, 6.0) - n) + gaze.z * (eyeAt(s, 7.0) - n) + gaze.w * (eyeAt(s, 8.0) - n);
    e = mix(e, mix(eyeAt(s, blink.x), eyeAt(s, blink.x + 1.0), blink.y), step(0.001, blink.x + blink.y) * min(1.0, 3.0 * (blink.x + blink.y)));
    c = mix(c, e, inside(q, 0.14));
  }
  vec3 m = texture2D(parts, vUv).rgb;
  vec3 k = mix(vec3(1.0), hairGain, m.r) * mix(vec3(1.0), skinGain, m.g) * mix(vec3(1.0), clothGain, m.b);
  c = c * k / (1.0 + (k - 1.0) * c);   // new colour in the shades and midtones, highlights stay highlights
  float side = smoothstep(0.0, 0.035, vUv.x) * smoothstep(0.0, 0.035, 1.0 - vUv.x);
  gl_FragColor = vec4(c, px.a * side);
}`;

let manifest = null;
export const characters = () => (manifest ||= fetch(`${DIR}/manifest.json`).then((r) => { if (!r.ok) throw new Error('no characters'); return r.json(); }));

// The character whose gender, hair length and beard are nearest to the look, or the one the receiver chose.
export function pick(list, look, chosen = null) {
  const own = list.find((c) => c.id === chosen);
  if (own) return own;
  const cost = (c) => (c.gender !== (look.gender === 2 ? 2 : 1) ? 100 : 0) + 3 * Math.abs(c.hairLen - look.hairLen)
    + 6 * Math.abs(c.beard - (look.beard > 0.45 ? 1 : 0)) + Math.abs((c.hair[0] - c.hair[2]) - (look.hair[0] - look.hair[2])) / 20 // warmth: brightness depends on the light
    + c.skin.reduce((s, x, i) => s + Math.abs(x - look.skin[i]), 0) / 150;
  return list.reduce((a, b) => (cost(b) < cost(a) ? b : a));
}

function texture(url, flip = true) {
  return new Promise((ok, bad) => new THREE.TextureLoader().load(url, (t) => {
    Object.assign(t, { flipY: flip, colorSpace: THREE.NoColorSpace, minFilter: THREE.LinearFilter, generateMipmaps: false, premultiplyAlpha: false });
    ok(t);
  }, undefined, bad));
}

export class FilmAvatar {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace; // the pictures are shown exactly as painted
    this.scene = new THREE.Scene();
    this.camera = new THREE.OrthographicCamera(0, 1, 0, 1, -10, 10);
    this.backdrop('#DCE6EF', '#9FB6CB');
    this.cache = new Map();
    this.look = null;
    this.chosen = null; // a character picked by hand; null = the nearest one
    this.mesh = null;
    this.v = new Float32Array(AVATAR.N);
    this.failed = false;
  }

  backdrop(a, b) {
    const c = document.createElement('canvas');
    c.width = c.height = 128;
    const g = c.getContext('2d'), r = g.createRadialGradient(64, 46, 8, 64, 64, 92);
    r.addColorStop(0, a);
    r.addColorStop(1, b);
    g.fillStyle = r;
    g.fillRect(0, 0, 128, 128);
    this.scene.background = new THREE.CanvasTexture(c);
  }

  clear() {
    if (this.mesh) this.scene.remove(this.mesh);
    this.mesh = this.look = null;
    this.renderer.clear();
  }

  async setLook(look) {
    this.look = look;
    try {
      const m = await characters();
      const c = pick(m.characters, look, this.chosen);
      if (!this.cache.has(c.id)) this.cache.set(c.id, this.build(m, c));
      const mesh = await this.cache.get(c.id);
      if (this.look !== look) return;
      if (this.mesh) this.scene.remove(this.mesh);
      this.mesh = mesh;
      this.char = c;
      this.scene.add(mesh);
      const gain = (want, mean, lo, hi, k) => new THREE.Vector3(...want.map((x, i) => 1 + k * (clamp((x + 6) / (mean[i] + 6), lo, hi) - 1)));
      const u = mesh.material.uniforms;
      u.hairGain.value = gain(look.hair, c.hair, 0.6, 1.9, 0.8);
      u.skinGain.value = gain(look.skin, c.skin, 0.62, 1.25, 0.75);
      u.clothGain.value = gain(look.shirt, c.cloth, 0.4, 1.8, 0.85);
      this.sized = null;
    } catch (e) {
      console.warn('film characters unavailable', e);
      this.failed = true;
    }
  }

  async build(m, c) {
    const [base, atlas, parts] = await Promise.all(['face.webp', 'atlas.webp', 'parts.webp'].map((f) => texture(`${DIR}/${c.id}/${f}`, f !== 'atlas.webp')));
    const n = m.grid, S = 1000, g = new THREE.BufferGeometry(), pos = [], uv = [], idx = [];
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      pos.push((x / (n - 1)) * S, (y / (n - 1)) * S, 0);
      uv.push(x / (n - 1), 1 - y / (n - 1));
      if (x && y) { const k = y * n + x; idx.push(k, k - 1, k - n, k - 1, k - n - 1, k - n); }
    }
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    g.setAttribute('follow', new THREE.Float32BufferAttribute(c.follow, 1));
    g.setAttribute('depth', new THREE.Float32BufferAttribute(c.depth, 1));
    g.setIndex(idx);
    const v4 = (a) => new THREE.Vector4(...a);
    const uniforms = {
      base: { value: base }, atlas: { value: atlas }, parts: { value: parts },
      mouthBox: { value: v4(c.mouthBox) }, eyeBox: { value: v4(c.eyeBox) }, mouthCell: { value: v4(m.mouthCell) }, eyeCell: { value: v4(m.eyeCell) },
      mw: { value: v4([0, 0, 0, 0]) }, round_: { value: 0 }, browUp: { value: 0 }, browDown: { value: 0 },
      blink: { value: new THREE.Vector2() }, gaze: { value: v4([0, 0, 0, 0]) },
      hairGain: { value: new THREE.Vector3(1, 1, 1) }, skinGain: { value: new THREE.Vector3(1, 1, 1) }, clothGain: { value: new THREE.Vector3(1, 1, 1) },
      rot: { value: new THREE.Vector3() }, centre: { value: new THREE.Vector2(...c.centre) }, shift: { value: new THREE.Vector2() },
      zoom: { value: 1 }, lean: { value: 0 },
    };
    const mesh = new THREE.Mesh(g, new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: FRAG, uniforms, transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide }));
    mesh.frustumCulled = false;
    return mesh;
  }

  resize() {
    const w = this.canvas.clientWidth || 320, h = this.canvas.clientHeight || 240;
    if (this.sized === `${w}x${h}`) return;
    this.sized = `${w}x${h}`;
    this.renderer.setSize(w, h, false);
    // The whole width of a square picture; wide stages show its middle, tall ones are cropped at the sides.
    const a = w / h, vh = a > 1 ? 1000 / Math.min(a, 1.03) : 1000, vw = vh * a, cy = a > 1 ? 1000 - vh / 2 : 500;
    Object.assign(this.camera, { left: 500 - vw / 2, right: 500 + vw / 2, top: cy - vh / 2, bottom: cy + vh / 2 });
    this.camera.updateProjectionMatrix();
  }

  apply(values) {
    for (let i = 0; i < this.v.length; i++) this.v[i] = values[i] || 0;
    if (!this.mesh) return;
    const v = this.v, u = this.mesh.material.uniforms;
    const both = (n) => (v[I[n + 'Left']] + v[I[n + 'Right']]) / 2;
    // Mouth: opening picks the row, smile the column, rounding the last column.
    // Cartoons exaggerate: the mouth is scaled to this speaker's own widest opening, which the receiver
    // learns as it goes (it halves in about 25 s), so quiet speech still shows. Costs no bits.
    const jaw = Math.max(0, v[I.jawOpen] - 0.6 * v[I.mouthClose] - 0.012);
    this.widest = clamp(Math.max(jaw, (this.widest || 0) * 0.9995), 0.14, 0.5);
    const open = Math.pow(clamp(jaw / this.widest, 0, 1), 0.7) * 3.6;
    const row = Math.min(3, Math.floor(open));
    const smile = clamp(both('mouthSmile') * 2.2 + both('mouthStretch') * 0.4 - both('mouthFrown') * 0.3, 0, 1) * 2;
    const col = Math.min(1, Math.floor(smile));
    u.mw.value.set(row, open - row, col, smile - col);
    u.round_.value = clamp(Math.max(v[I.mouthPucker], v[I.mouthFunnel] * 1.4) * 2 - 0.3, 0, 1) * (1 - Math.min(1, smile) * 0.7);
    // Eyes. Both close together: the painted blinks are of both eyes.
    const shut = clamp((Math.min(v[I.eyeBlinkLeft], v[I.eyeBlinkRight]) - 0.18) * 1.7, 0, 1) * 4;
    const f = Math.min(3, Math.floor(shut));
    u.blink.value.set(f, shut - f);
    const gx = (v[I.eyeLookOutLeft] + v[I.eyeLookInRight] - v[I.eyeLookInLeft] - v[I.eyeLookOutRight]) * 0.9;
    const gy = both('eyeLookUp') - both('eyeLookDown') + 0.15;
    u.gaze.value.set(clamp(-gx, 0, 1), clamp(gx, 0, 1), clamp(gy, 0, 1), clamp(-gy - 0.15, 0, 1));
    u.browUp.value = clamp(Math.max(v[I.browInnerUp], both('browOuterUp')) * 1.8, 0, 1);
    u.browDown.value = clamp(both('browDown') * 1.5, 0, 1) * (1 - u.browUp.value);
    // Head: turns are eased off past about 25 degrees, where a painted front view stops being believable.
    const soft = (x, m) => m * Math.tanh(x / m);
    u.rot.value.set(soft(v[I.pitch] * 1.15, 0.34), soft(v[I.yaw] * 1.3, 0.52), soft(-v[I.roll], 0.5));
    u.lean.value = -v[I.roll];
    u.shift.value.set(soft(v[I.tx] * 9, 120), soft(-v[I.ty] * 9, 40) + 14.0);
    u.zoom.value = clamp(45 / Math.max(20, -v[I.tz] || 45), 0.92, 1.05);
  }

  render() {
    if (this.mesh) this.renderer.render(this.scene, this.camera);
  }
}
