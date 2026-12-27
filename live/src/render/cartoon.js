// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Receiver-side cartoon avatar (privacy mode): a stylised, animated-film look drawn in 2D.
// It is personalised by a 14-byte "look" measured once from the sender's first picture
// (skin, hair, eyes, top, hair length, beard, face shape, male/female look; see
// capture/faceLook.js) and animated by the same 57 expression values as the 3D head.
// Nothing of the real picture is drawn: the receiver only ever has those 14 bytes.

import { CHANNELS, POSE_OFFSET } from '../codec/schema.js';

const I = Object.fromEntries(CHANNELS.map((n, i) => [n, i]));
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

export const DEFAULT_LOOK = {
  skin: [236, 196, 164], hair: [70, 48, 34], eye: [98, 62, 38], shirt: [86, 124, 160],
  hairLen: 0, gender: 1, beard: 0, faceRatio: 0.8,
};

const rgb = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
const shade = (c, k) => c.map((v) => clamp(v * k, 0, 255));
const mix = (c, d, t) => c.map((v, i) => v + (d[i] - v) * t);
const lum = (c) => 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];

export class CartoonAvatar {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.look = null; // nothing is drawn until the look has arrived
    this.v = new Float32Array(CHANNELS.length);
    this.baseTz = null;
    this.bg = null;
    this.px = 0.005;
  }

  setLook(look) {
    this.look = { ...DEFAULT_LOOK, ...look };
    this.baseTz = null;
  }

  clear() {
    this.look = null;
    this.baseTz = null;
    this.ctx.setTransform(1, 0, 0, 1, 0, 0);
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round((this.canvas.clientWidth || 480) * dpr), h = Math.round((this.canvas.clientHeight || 360) * dpr);
    if (w && h && (this.canvas.width !== w || this.canvas.height !== h)) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.bg = null;
    }
  }

  apply(values) {
    const n = this.v.length;
    for (let i = 0; i < n; i++) this.v[i] = values[i] || 0;
  }

  // A soft studio backdrop with out-of-focus lights, drawn once per size.
  background() {
    const { width: W, height: H } = this.canvas;
    const c = document.createElement('canvas');
    c.width = W;
    c.height = H;
    const g = c.getContext('2d');
    const grad = g.createLinearGradient(0, 0, 0, H);
    grad.addColorStop(0, '#E7E2D3');
    grad.addColorStop(1, '#C9D8CF');
    g.fillStyle = grad;
    g.fillRect(0, 0, W, H);
    g.filter = `blur(${Math.round(W / 45)}px)`;
    for (const [x, y, r, col] of [[0.12, 0.2, 0.09, '#F6E7C8'], [0.88, 0.16, 0.12, '#FFFDF5'], [0.82, 0.62, 0.08, '#E2EEF9'], [0.07, 0.68, 0.1, '#FDEBDD']]) {
      g.globalAlpha = 0.75;
      g.fillStyle = col;
      g.beginPath();
      g.arc(x * W, y * H, r * W, 0, 7);
      g.fill();
    }
    this.bg = c;
  }

  render() {
    const g = this.ctx;
    const { width: W, height: H } = this.canvas;
    g.setTransform(1, 0, 0, 1, 0, 0);
    if (!this.look) {
      g.clearRect(0, 0, W, H);
      return;
    }
    if (!this.bg) this.background();
    g.drawImage(this.bg, 0, 0);
    const v = this.v, L = this.look;
    const pitch = clamp(v[POSE_OFFSET], -0.6, 0.6), yaw = clamp(v[POSE_OFFSET + 1], -0.7, 0.7), roll = clamp(v[POSE_OFFSET + 2], -0.5, 0.5);
    const tz = v[POSE_OFFSET + 5];
    if (this.baseTz === null && tz < -5) this.baseTz = tz;
    const zoom = this.baseTz && tz < -5 ? clamp(this.baseTz / tz, 0.88, 1.15) : 1;
    const S = H * 0.45 * zoom;
    const cx = W / 2 + clamp(v[POSE_OFFSET + 3] * 0.01, -0.3, 0.3) * S;
    const cy = H * 0.47 - clamp(v[POSE_OFFSET + 4] * 0.01, -0.25, 0.25) * S;
    this.px = 1 / S; // one canvas pixel in head units
    const t = performance.now() / 1000;

    g.setTransform(S, 0, 0, S, cx, cy);
    // A short neck, as in animated films: the body sits a little higher.
    g.save();
    g.translate(0, -0.08);
    this.drawBody(g, L, yaw, t);
    g.restore();
    // The head turns about the neck.
    g.translate(0, 0.6);
    g.rotate(-roll);
    g.translate(0, -0.6);
    const f = { dx: Math.sin(yaw) * 0.12, dy: Math.sin(pitch) * 0.1, yaw: Math.sin(yaw) };
    // Back hair: long hair, or any medium/long feminine cut. A medium masculine cut has none
    // (it would read as a bob).
    if (L.hairLen >= 2 || (L.hairLen === 1 && L.gender === 2)) this.drawBackHair(g, L, f);
    this.drawNeck(g, L);
    this.drawEars(g, L, f);
    this.drawFace(g, L, f);
    if (L.beard > 0.12) this.drawBeard(g, L, f);
    this.drawEyes(g, L, f, v);
    this.drawBrows(g, L, f, v);
    this.drawNose(g, L, f);
    this.drawMouth(g, L, f, v);
    this.drawFrontHair(g, L, f);
  }

  // A soft elliptical light or shadow spot: the basic tool for painting volume
  // (form shadow, occlusion, highlights) the way a 3D render shades a round surface.
  softSpot(g, x, y, rx, ry, c, a, rot = 0) {
    g.save();
    g.translate(x, y);
    g.rotate(rot);
    g.scale(rx, ry);
    const gr = g.createRadialGradient(0, 0, 0, 0, 0, 1);
    gr.addColorStop(0, rgb(c, a));
    gr.addColorStop(0.55, rgb(c, a * 0.45));
    gr.addColorStop(1, rgb(c, 0));
    g.fillStyle = gr;
    g.beginPath();
    g.arc(0, 0, 1, 0, 7);
    g.fill();
    g.restore();
  }

  faceWidth(L) {
    return 0.4 + (L.faceRatio - 0.8) * 0.45;
  }

  // Animated-film head: a broad rounded cranium and soft cheeks narrowing to a small chin.
  facePath(g, L, f) {
    const fw = this.faceWidth(L);
    const o = f.dx * 0.25;
    const chinW = L.gender === 2 ? 0.34 : 0.42;
    g.beginPath();
    g.moveTo(o, -0.62);
    g.bezierCurveTo(o + fw * 0.78, -0.62, o + fw * 1.02, -0.35, o + fw, -0.05);
    g.bezierCurveTo(o + fw * 0.98, 0.2, o + fw * 0.78, 0.38, o + fw * chinW, 0.5);
    g.bezierCurveTo(o + fw * 0.18, 0.56, o - fw * 0.18, 0.56, o - fw * chinW, 0.5);
    g.bezierCurveTo(o - fw * 0.78, 0.38, o - fw * 0.98, 0.2, o - fw, -0.05);
    g.bezierCurveTo(o - fw * 1.02, -0.35, o - fw * 0.78, -0.62, o, -0.62);
    g.closePath();
    return fw;
  }

  drawBody(g, L, yaw, t) {
    const b = Math.sin(t * 1.6) * 0.006; // breathing
    const o = Math.sin(yaw) * 0.05;
    const sh = L.shirt;
    // Rounded shoulders lit from the upper left.
    const grad = g.createRadialGradient(-0.5, 0.75, 0.05, 0, 1.0, 1.5);
    grad.addColorStop(0, rgb(mix(sh, [255, 250, 240], 0.18)));
    grad.addColorStop(0.45, rgb(sh));
    grad.addColorStop(1, rgb(shade(sh, 0.6)));
    g.fillStyle = grad;
    g.beginPath();
    g.moveTo(-1.4, 1.7);
    g.bezierCurveTo(-1.36, 1.08 + b, -1.02 + o, 0.86 + b, -0.28 + o, 0.8 + b);
    g.lineTo(0.28 + o, 0.8 + b);
    g.bezierCurveTo(1.02 + o, 0.86 + b, 1.36, 1.08 + b, 1.4, 1.7);
    g.closePath();
    g.fill();
    g.save();
    g.clip();
    // Shadow the head casts on the chest, and the shoulder tops catching light.
    this.softSpot(g, o, 0.9 + b, 0.55, 0.2, shade(sh, 0.35), 0.45);
    this.softSpot(g, -0.85 + o, 0.95 + b, 0.3, 0.1, [255, 250, 240], 0.16, -0.3);
    this.softSpot(g, 0.85 + o, 0.95 + b, 0.3, 0.1, [255, 250, 240], 0.07, 0.3);
    g.restore();
    // Soft folds.
    g.strokeStyle = rgb(shade(sh, 0.82), 0.6);
    g.lineWidth = 0.012;
    g.lineCap = 'round';
    for (const s of [-1, 1]) {
      g.beginPath();
      g.moveTo(s * 0.62 + o, 0.98 + b);
      g.quadraticCurveTo(s * 0.7 + o, 1.15, s * 0.66, 1.4);
      g.stroke();
    }
    // Crew neckline around the neck.
    g.fillStyle = rgb(shade(L.skin, 0.86));
    g.beginPath();
    g.moveTo(-0.22 + o, 0.8 + b);
    g.quadraticCurveTo(o, 1.0 + b, 0.22 + o, 0.8 + b);
    g.closePath();
    g.fill();
    g.strokeStyle = rgb(shade(sh, 0.78));
    g.lineWidth = 0.045;
    g.beginPath();
    g.moveTo(-0.25 + o, 0.79 + b);
    g.quadraticCurveTo(o, 1.03 + b, 0.25 + o, 0.79 + b);
    g.stroke();
  }

  drawNeck(g, L) {
    const grad = g.createLinearGradient(0, 0.38, 0, 0.88);
    grad.addColorStop(0, rgb(shade(L.skin, 0.68)));
    grad.addColorStop(0.4, rgb(shade(L.skin, 0.86)));
    grad.addColorStop(1, rgb(shade(L.skin, 0.94)));
    g.fillStyle = grad;
    g.beginPath();
    const w = L.gender === 2 ? 0.15 : 0.2;
    g.moveTo(-w, 0.3);
    g.lineTo(-w - 0.015, 0.88);
    g.quadraticCurveTo(0, 0.96, w + 0.015, 0.88);
    g.lineTo(w, 0.3);
    g.closePath();
    g.fill();
    // The chin's cast shadow and the side of the neck away from the light.
    g.save();
    g.clip();
    const dark = shade(mix(L.skin, [120, 50, 50], 0.3), 0.5);
    this.softSpot(g, 0, 0.5, 0.28, 0.14, dark, 0.55);
    this.softSpot(g, w, 0.65, 0.09, 0.3, dark, 0.3);
    g.restore();
  }

  drawEars(g, L, f) {
    const fw = this.faceWidth(L);
    for (const s of [-1, 1]) {
      const hide = Math.max(0, s * f.yaw);
      const x = s * (fw - 0.015) + f.dx * 0.1 - s * hide * 0.06;
      const y = 0.02 + f.dy * 0.3;
      const eg = g.createRadialGradient(x - 0.02, y - 0.04, 0.005, x, y, 0.12);
      eg.addColorStop(0, rgb(mix(L.skin, [255, 240, 230], 0.15)));
      eg.addColorStop(1, rgb(shade(mix(L.skin, [200, 90, 80], 0.2), 0.75)));
      g.fillStyle = eg;
      g.beginPath();
      g.ellipse(x, y, 0.065 * (1 - hide * 0.5), 0.11, s * 0.12, 0, 7);
      g.fill();
      g.fillStyle = rgb(mix(shade(L.skin, 0.78), [200, 90, 90], 0.12), 0.7);
      g.beginPath();
      g.ellipse(x + s * 0.008, y + 0.005, 0.032 * (1 - hide * 0.5), 0.065, s * 0.12, 0, 7);
      g.fill();
    }
  }

  drawFace(g, L, f) {
    const skin = L.skin;
    const fw = this.facePath(g, L, f);
    // Key light from the upper left. The shadow edge turns warm and reddish, the way
    // light scattering under skin looks in a 3D film render.
    const grad = g.createRadialGradient(-0.16 + f.dx * 0.5, -0.24 + f.dy * 0.4, 0.02, f.dx * 0.3, 0.02, 0.86);
    grad.addColorStop(0, rgb(mix(skin, [255, 244, 232], 0.3)));
    grad.addColorStop(0.42, rgb(skin));
    grad.addColorStop(0.76, rgb(shade(mix(skin, [210, 92, 72], 0.2), 0.88)));
    grad.addColorStop(1, rgb(shade(mix(skin, [150, 66, 66], 0.25), 0.66)));
    g.fillStyle = grad;
    g.fill();
    g.save();
    g.clip();
    // Form shadows: the side turned from the light, under the jaw, the temples and eye sockets.
    const dark = shade(mix(skin, [120, 50, 50], 0.35), 0.55);
    this.softSpot(g, fw * 0.95 + f.dx * 0.3, 0.05, 0.3, 0.72, dark, 0.32);
    this.softSpot(g, f.dx * 0.5, 0.6, 0.5, 0.16, dark, 0.38);
    for (const s of [-1, 1]) {
      this.softSpot(g, s * 0.165 + f.dx * 0.85, -0.05 + f.dy * 0.85, 0.15, 0.085, dark, 0.16);
      this.softSpot(g, s * fw * 0.92 + f.dx * 0.2, -0.3, 0.12, 0.2, dark, 0.14);
    }
    // Highlights where the round forms face the light: forehead, cheekbones, chin.
    const hi = [255, 250, 244];
    this.softSpot(g, -0.08 + f.dx * 0.6, -0.36 + f.dy * 0.5, 0.2, 0.11, hi, 0.3);
    this.softSpot(g, -0.25 + f.dx * 0.9, 0.1 + f.dy * 0.6, 0.11, 0.075, hi, 0.24);
    this.softSpot(g, 0.25 + f.dx * 0.9, 0.1 + f.dy * 0.6, 0.08, 0.06, hi, 0.1);
    this.softSpot(g, f.dx * 1.0, 0.47 + f.dy * 0.7, 0.07, 0.035, hi, 0.18);
    // Warm bounce light from below along the jaw line.
    this.softSpot(g, f.dx * 0.4, 0.56, 0.3, 0.05, mix(skin, [255, 200, 170], 0.5), 0.18);
    // Rim light on the right edge.
    const rim = g.createLinearGradient(0.25, 0, 0.5, 0);
    rim.addColorStop(0, 'rgba(255,250,240,0)');
    rim.addColorStop(1, 'rgba(255,250,240,0.25)');
    g.fillStyle = rim;
    g.fillRect(0.2, -0.7, 0.4, 1.3);
    g.restore();
    // Blush: stronger with a smile or cheek raise.
    const v = this.v;
    const smile = (v[I.mouthSmileLeft] + v[I.mouthSmileRight]) / 2;
    const cheek = (v[I.cheekSquintLeft] + v[I.cheekSquintRight]) / 2;
    const base = L.gender === 2 ? 0.2 : 0.1;
    for (const s of [-1, 1]) {
      const x = s * 0.25 + f.dx * 0.9, y = 0.17 + f.dy * 0.6 - cheek * 0.02;
      const b = g.createRadialGradient(x, y, 0, x, y, 0.12);
      b.addColorStop(0, `rgba(230,112,105,${base + 0.2 * Math.max(smile, cheek)})`);
      b.addColorStop(1, 'rgba(230,112,105,0)');
      g.fillStyle = b;
      g.beginPath();
      g.arc(x, y, 0.12, 0, 7);
      g.fill();
    }
  }

  // Light beard: stubble shading on the jaw. Strong beard: a shaped beard and moustache.
  drawBeard(g, L, f) {
    const col = mix(shade(L.hair, 0.95), L.skin, 0.15);
    const full = L.beard >= 0.6;
    const a = full ? 0.85 : 0.18 + 0.35 * L.beard;
    const o = f.dx * 0.6, mx = f.dx * 1.0, my = 0.33 + f.dy * 0.8;
    const fw = this.faceWidth(L);
    g.save();
    this.facePath(g, L, f);
    g.clip();
    g.fillStyle = rgb(col, a);
    g.beginPath();
    g.moveTo(-fw * 1.05 + o, 0.02);
    g.bezierCurveTo(-fw * 0.9 + o, 0.3, -0.26 + o, 0.36, -0.15 + mx, my + 0.02);
    g.quadraticCurveTo(mx, my + 0.12, 0.15 + mx, my + 0.02);
    g.bezierCurveTo(0.26 + o, 0.36, fw * 0.9 + o, 0.3, fw * 1.05 + o, 0.02);
    g.lineTo(fw * 1.05, 0.7);
    g.lineTo(-fw * 1.05, 0.7);
    g.closePath();
    g.fill();
    g.restore();
    // Moustache.
    g.fillStyle = rgb(col, full ? 0.9 : a * 0.9);
    g.beginPath();
    g.moveTo(mx - 0.13, my + 0.005);
    g.bezierCurveTo(mx - 0.1, my - 0.075, mx - 0.02, my - 0.06, mx, my - 0.045);
    g.bezierCurveTo(mx + 0.02, my - 0.06, mx + 0.1, my - 0.075, mx + 0.13, my + 0.005);
    g.quadraticCurveTo(mx, my - 0.035, mx - 0.13, my + 0.005);
    g.fill();
  }

  drawEyes(g, L, f, v) {
    const fem = L.gender === 2;
    for (const side of [1, -1]) {
      // side +1: the subject's left eye, drawn on the right of the canvas (the stage is mirrored).
      const S = side === 1 ? 'Left' : 'Right';
      const blink = v[I['eyeBlink' + S]], wide = v[I['eyeWide' + S]], squint = v[I['eyeSquint' + S]];
      const open = clamp(1 - blink * 1.15 + wide * 0.3 - squint * 0.3, 0, 1.2);
      const lookX = side * (v[I['eyeLookOut' + S]] - v[I['eyeLookIn' + S]]);
      const lookY = v[I['eyeLookDown' + S]] - v[I['eyeLookUp' + S]];
      const far = Math.max(0, side * f.yaw); // the eye on the side turned away gets narrower
      const sx = 1 - far * 0.45 + Math.max(0, -side * f.yaw) * 0.06;
      const cx = side * 0.165 + f.dx * 0.85, cy = 0.03 + f.dy * 0.85;
      const w = 0.135 * sx, h = 0.115;
      const upY = cy + h * 0.95 - h * 2.25 * Math.min(open, 1.1);
      const loY = cy + h * 0.95;
      const corner = cy + 0.01;
      g.save();
      g.beginPath();
      g.moveTo(cx - w, corner);
      g.bezierCurveTo(cx - w * 0.6, upY, cx + w * 0.6, upY, cx + w, corner - side * 0.006);
      g.bezierCurveTo(cx + w * 0.6, loY, cx - w * 0.6, loY, cx - w, corner);
      g.closePath();
      if (open > 0.06) {
        // A round eyeball: bright in the middle, shaded towards the corners.
        const wg = g.createRadialGradient(cx - w * 0.15, cy - h * 0.2, w * 0.1, cx, cy, w * 1.1);
        wg.addColorStop(0, '#FFFFFF');
        wg.addColorStop(0.6, '#F1F0EC');
        wg.addColorStop(1, '#C9C4C0');
        g.fillStyle = wg;
        g.fill();
        g.clip();
        const ir = h * 0.82;
        const ix = cx + clamp(lookX, -1, 1) * w * 0.4, iy = cy + 0.012 + clamp(lookY, -1, 1) * h * 0.3;
        const eg = g.createRadialGradient(ix, iy + ir * 0.3, ir * 0.1, ix, iy, ir);
        eg.addColorStop(0, rgb(mix(L.eye, [255, 230, 160], 0.35)));
        eg.addColorStop(0.55, rgb(L.eye));
        eg.addColorStop(1, rgb(shade(L.eye, 0.4)));
        g.fillStyle = eg;
        g.beginPath();
        g.arc(ix, iy, ir, 0, 7);
        g.fill();
        // Fine fibres and a dark limbal ring give the iris depth.
        g.strokeStyle = rgb(shade(L.eye, 0.55), 0.35);
        g.lineWidth = 0.004;
        for (let a = 0; a < 6.28; a += 0.45) {
          g.beginPath();
          g.moveTo(ix + Math.cos(a) * ir * 0.5, iy + Math.sin(a) * ir * 0.5);
          g.lineTo(ix + Math.cos(a) * ir * 0.9, iy + Math.sin(a) * ir * 0.9);
          g.stroke();
        }
        g.strokeStyle = rgb(shade(L.eye, 0.3), 0.8);
        g.lineWidth = ir * 0.12;
        g.beginPath();
        g.arc(ix, iy, ir * 0.94, 0, 7);
        g.stroke();
        g.fillStyle = '#120C0A';
        g.beginPath();
        g.arc(ix, iy, ir * 0.45, 0, 7);
        g.fill();
        // Glossy cornea: a broad soft reflection, then the sharp key-light catchlight.
        this.softSpot(g, ix - ir * 0.2, iy - ir * 0.35, ir * 0.9, ir * 0.55, [255, 255, 255], 0.22);
        g.fillStyle = 'rgba(255,255,255,0.96)';
        g.beginPath();
        g.ellipse(ix - ir * 0.32, iy - ir * 0.36, ir * 0.26, ir * 0.22, -0.5, 0, 7);
        g.fill();
        g.beginPath();
        g.arc(ix + ir * 0.34, iy + ir * 0.3, ir * 0.1, 0, 7);
        g.fill();
        // Shadow from the upper lid.
        const sg = g.createLinearGradient(0, upY, 0, upY + h * 0.7);
        sg.addColorStop(0, 'rgba(60,35,25,0.38)');
        sg.addColorStop(1, 'rgba(60,35,25,0)');
        g.fillStyle = sg;
        g.fillRect(cx - w, upY - 0.02, 2 * w, h * 0.9);
      }
      g.restore();
      // Upper lid line, lashes for the feminine look.
      g.strokeStyle = '#2A1C17';
      g.lineCap = 'round';
      g.lineWidth = fem ? 0.02 : 0.014;
      g.beginPath();
      g.moveTo(cx - w * 1.02, corner);
      g.bezierCurveTo(cx - w * 0.6, upY, cx + w * 0.6, upY, cx + w * 1.04, corner - side * 0.006);
      g.stroke();
      if (fem && open > 0.2) {
        // Two soft lashes flicking out at the outer corner.
        g.lineWidth = 0.011;
        for (const [dx, len] of [[0, 0.03], [-0.02, 0.022]]) {
          const x0 = cx + side * (w + dx), y0 = corner - 0.012 + Math.abs(dx) * 0.9;
          g.beginPath();
          g.moveTo(x0, y0);
          g.quadraticCurveTo(x0 + side * len * 0.6, y0 - len * 0.2, x0 + side * len, y0 - len * 0.7);
          g.stroke();
        }
      }
      // Soft lid fold above (shading, not a line, so it doesn't read as glasses).
      this.softSpot(g, cx, cy - h * 0.95, w * 0.85, h * 0.28, shade(mix(L.skin, [120, 50, 50], 0.3), 0.6), 0.22);
    }
  }

  drawBrows(g, L, f, v) {
    const fem = L.gender === 2;
    const col = lum(L.hair) > 150 ? shade(L.hair, 0.6) : shade(L.hair, 0.85);
    g.fillStyle = rgb(col);
    for (const side of [1, -1]) {
      const S = side === 1 ? 'Left' : 'Right';
      const inner = v[I.browInnerUp] * 0.06, outer = v[I['browOuterUp' + S]] * 0.05, down = v[I['browDown' + S]] * 0.04;
      const far = Math.max(0, side * f.yaw);
      const cx = side * 0.165 + f.dx * 0.85, y = -0.135 + f.dy * 0.85;
      const k = 1 - far * 0.45;
      const xi = cx - side * 0.085 * k, xo = cx + side * 0.12 * k;
      const yi = y - inner + down + 0.015, yo = y - outer + down * 0.5 + 0.012;
      const arch = (fem ? 0.055 : 0.035) + inner * 0.4 + outer * 0.5;
      const th = fem ? 0.022 : 0.038;
      // A tapered brow: thick at the inner end, thin at the outer.
      g.beginPath();
      g.moveTo(xi, yi + th * 0.5);
      g.quadraticCurveTo(cx, y - arch + down + th * 0.6, xo, yo);
      g.quadraticCurveTo(cx, y - arch + down - th * 0.5, xi, yi - th * 0.5);
      g.closePath();
      g.fill();
    }
  }

  drawNose(g, L, f) {
    const x = f.dx * 1.1, y = 0.19 + f.dy * 0.95;
    const dark = shade(mix(L.skin, [120, 50, 50], 0.3), 0.55);
    // Bridge: lit on the left, a soft shadow on the right side of the nose.
    this.softSpot(g, x - 0.025, y - 0.1, 0.022, 0.09, [255, 250, 244], 0.22);
    this.softSpot(g, x + 0.04, y - 0.06, 0.03, 0.1, dark, 0.2);
    // The nose casts a soft shadow onto the upper lip.
    this.softSpot(g, x + 0.012, y + 0.05, 0.08, 0.035, dark, 0.38);
    const nw = L.gender === 2 ? 0.045 : 0.058;
    const ng = g.createRadialGradient(x - nw * 0.4, y - 0.015, 0.003, x, y, nw * 1.2);
    ng.addColorStop(0, rgb(mix(L.skin, [255, 236, 226], 0.3)));
    ng.addColorStop(0.6, rgb(mix(L.skin, [230, 140, 120], 0.14)));
    ng.addColorStop(1, rgb(shade(mix(L.skin, [210, 110, 100], 0.2), 0.82)));
    g.fillStyle = ng;
    g.beginPath();
    g.ellipse(x, y, nw, 0.04, 0, 0, 7);
    g.fill();
    g.strokeStyle = rgb(shade(L.skin, 0.62), 0.6);
    g.lineWidth = 0.009;
    g.lineCap = 'round';
    for (const s of [-1, 1]) {
      g.beginPath();
      g.arc(x + s * 0.028, y + 0.012, 0.016, s > 0 ? -0.3 : Math.PI - 0.9, s > 0 ? 0.9 : Math.PI + 0.3);
      g.stroke();
    }
    g.fillStyle = 'rgba(255,255,255,0.4)';
    g.beginPath();
    g.ellipse(x - 0.012, y - 0.012, 0.014, 0.009, -0.4, 0, 7);
    g.fill();
  }

  drawMouth(g, L, f, v) {
    const smile = (v[I.mouthSmileLeft] + v[I.mouthSmileRight]) / 2;
    const frown = (v[I.mouthFrownLeft] + v[I.mouthFrownRight]) / 2;
    const stretch = (v[I.mouthStretchLeft] + v[I.mouthStretchRight]) / 2;
    const pucker = v[I.mouthPucker], funnel = v[I.mouthFunnel];
    const open = clamp(v[I.jawOpen] * 1.3 + (v[I.mouthLowerDownLeft] + v[I.mouthLowerDownRight]) * 0.25 - v[I.mouthClose] * 0.5, 0, 1);
    const mx = f.dx * 1.0, my = 0.33 + f.dy * 0.8;
    const mw = 0.12 * (1 + 0.45 * smile + 0.2 * stretch - 0.38 * pucker - 0.28 * funnel) * (1 - Math.abs(f.yaw) * 0.25);
    const cy = my - 0.035 * smile + 0.03 * frown;
    const oh = open * 0.11 + funnel * 0.03;
    const lip = L.gender === 2 ? mix(L.skin, [200, 86, 92], 0.55) : mix(L.skin, [176, 92, 86], 0.35);
    const upCtl = my - 0.004 - oh * 0.25;
    const loCtl = my + 0.012 + oh * 1.7 + smile * 0.03;
    if (oh > 0.012 || smile > 0.35) {
      // Inside of the mouth, upper teeth and tongue.
      const o2 = Math.max(oh, (smile - 0.35) * 0.06);
      const lo2 = Math.max(loCtl, my + 0.012 + o2 * 1.7 + smile * 0.03);
      g.save();
      g.beginPath();
      g.moveTo(mx - mw, cy);
      g.quadraticCurveTo(mx, upCtl, mx + mw, cy);
      g.quadraticCurveTo(mx, lo2, mx - mw, cy);
      g.closePath();
      g.fillStyle = '#4A1C20';
      g.fill();
      g.clip();
      g.fillStyle = '#FBF8F2';
      g.beginPath();
      g.moveTo(mx - mw, cy - 0.02);
      g.lineTo(mx + mw, cy - 0.02);
      g.lineTo(mx + mw, cy + 0.01 + o2 * 0.08);
      g.quadraticCurveTo(mx, cy + 0.03 + o2 * 0.1, mx - mw, cy + 0.01 + o2 * 0.08);
      g.fill();
      g.fillStyle = '#C9575E';
      g.beginPath();
      g.ellipse(mx, lo2 - 0.004, mw * 0.6, 0.028 + o2 * 0.15, 0, 0, 7);
      g.fill();
      g.restore();
    }
    // Upper lip with a cupid's bow, fuller lower lip.
    const lo = Math.max(loCtl, my + 0.01);
    g.fillStyle = rgb(lip);
    g.beginPath();
    g.moveTo(mx - mw, cy);
    g.quadraticCurveTo(mx - mw * 0.5, my - 0.035 - oh * 0.2, mx - mw * 0.14, my - 0.03 - oh * 0.2);
    g.quadraticCurveTo(mx, my - 0.018 - oh * 0.2, mx + mw * 0.14, my - 0.03 - oh * 0.2);
    g.quadraticCurveTo(mx + mw * 0.5, my - 0.035 - oh * 0.2, mx + mw, cy);
    g.quadraticCurveTo(mx, upCtl, mx - mw, cy);
    g.fill();
    const lg = g.createLinearGradient(0, cy, 0, lo + 0.05);
    lg.addColorStop(0, rgb(shade(lip, 0.9)));
    lg.addColorStop(0.45, rgb(shade(lip, 1.08)));
    lg.addColorStop(1, rgb(shade(lip, 0.82)));
    g.fillStyle = lg;
    g.beginPath();
    g.moveTo(mx - mw * 0.9, cy + 0.003);
    g.quadraticCurveTo(mx, lo, mx + mw * 0.9, cy + 0.003);
    g.quadraticCurveTo(mx, lo + (L.gender === 2 ? 0.06 : 0.045), mx - mw * 0.9, cy + 0.003);
    g.fill();
    g.strokeStyle = rgb(shade(lip, 0.5), 0.9);
    g.lineWidth = 0.009;
    g.lineCap = 'round';
    g.beginPath();
    g.moveTo(mx - mw, cy);
    g.quadraticCurveTo(mx, oh > 0.012 ? upCtl : my + 0.008, mx + mw, cy);
    g.stroke();
    if (smile > 0.2) {
      g.strokeStyle = rgb(shade(L.skin, 0.7), 0.4 * smile);
      for (const s of [-1, 1]) {
        g.beginPath();
        g.arc(mx + s * (mw + 0.012), cy - 0.005, 0.02, s > 0 ? -1.2 : Math.PI - 0.6, s > 0 ? 0.6 : Math.PI + 1.2);
        g.stroke();
      }
    }
    // Glossy highlight on the lower lip and a soft shadow under it.
    this.softSpot(g, mx - mw * 0.15, (lo + cy) / 2 + 0.025, mw * 0.38, 0.013, [255, 255, 255], 0.4);
    const dark = shade(mix(L.skin, [120, 50, 50], 0.3), 0.55);
    this.softSpot(g, mx, lo + (L.gender === 2 ? 0.075 : 0.065), mw * 0.7, 0.025, dark, 0.28);
  }

  hairFill(g, L, y0, y1) {
    const h = L.hair;
    const grad = g.createLinearGradient(-0.3, y0, 0.3, y1);
    grad.addColorStop(0, rgb(mix(h, [255, 240, 220], lum(h) < 60 ? 0.18 : 0.12)));
    grad.addColorStop(0.45, rgb(h));
    grad.addColorStop(1, rgb(shade(h, 0.62)));
    return grad;
  }

  strands(g, L, lines, light = 1.5) {
    g.lineWidth = 0.008;
    g.lineCap = 'round';
    lines.forEach(([x0, y0, x1, y1, x2, y2], i) => {
      g.strokeStyle = i % 2 ? rgb(mix(L.hair, [255, 245, 230], 0.25 * light), 0.45) : rgb(shade(L.hair, 0.55), 0.45);
      g.beginPath();
      g.moveTo(x0, y0);
      g.quadraticCurveTo(x1, y1, x2, y2);
      g.stroke();
    });
  }

  drawBackHair(g, L, f) {
    const long = L.hairLen >= 2;
    const o = f.dx * 0.2;
    const bottom = long ? 1.1 : 0.32;
    const wide = long ? 0.6 : 0.55;
    g.save();
    g.fillStyle = this.hairFill(g, L, -0.8, bottom);
    g.beginPath();
    g.moveTo(-0.5 + o, -0.4);
    g.bezierCurveTo(-0.44 + o, -0.98, 0.44 + o, -0.98, 0.5 + o, -0.4);
    g.bezierCurveTo(wide + 0.04 + o, -0.05, wide + o, bottom - 0.35, wide + 0.06, bottom);
    g.quadraticCurveTo(wide - 0.12, bottom + 0.07, 0.28, bottom - 0.05);
    g.lineTo(-0.28, bottom - 0.05);
    g.quadraticCurveTo(-wide + 0.12, bottom + 0.07, -wide - 0.06, bottom);
    g.bezierCurveTo(-wide + o, bottom - 0.35, -wide - 0.04 + o, -0.05, -0.5 + o, -0.4);
    g.closePath();
    g.fill();
    g.clip();
    const lines = [];
    for (let k = -6; k <= 6; k++) lines.push([k * 0.08 + o, -0.75, k * 0.12, 0.1, k * 0.1 + Math.sign(k) * 0.08, bottom]);
    this.strands(g, L, lines, 1);
    g.restore();
  }

  drawFrontHair(g, L, f) {
    const o = f.dx * 0.3;
    const male = L.gender !== 2;
    g.save();
    // The hair sits on the head, so it casts a soft shadow onto the forehead.
    g.shadowColor = 'rgba(60,25,15,0.45)';
    g.shadowBlur = 0.05 / this.px;
    g.shadowOffsetX = 0.012 / this.px;
    g.shadowOffsetY = 0.028 / this.px;
    g.fillStyle = this.hairFill(g, L, -0.95, 0.0);
    g.beginPath();
    if (L.hairLen === 0) {
      // Short: a rounded cap with a swept quiff and small tufts.
      g.moveTo(-0.44 + o, -0.04);
      g.bezierCurveTo(-0.52 + o, -0.62, -0.3 + o, -0.92, 0.02 + o, -0.93);
      g.bezierCurveTo(0.24 + o, -0.98, 0.5 + o, -0.84, 0.46 + o, -0.6);
      g.bezierCurveTo(0.52 + o, -0.4, 0.46 + o, -0.2, 0.44 + o, -0.04);
      g.quadraticCurveTo(0.4 + o, -0.28, 0.33 + o, -0.36);
      g.bezierCurveTo(0.24 + o, -0.32, 0.12 + o, -0.38, 0.04 + o, -0.46);
      g.bezierCurveTo(-0.04 + o, -0.38, -0.16 + o, -0.36, -0.26 + o, -0.4);
      g.bezierCurveTo(-0.32 + o, -0.32, -0.38 + o, -0.28, -0.44 + o, -0.04);
    } else if (male) {
      // Medium, tousled: a fuller fringe falling in pointed locks over the forehead.
      g.moveTo(-0.47 + o, 0.02);
      g.bezierCurveTo(-0.58 + o, -0.62, -0.3 + o, -0.96, 0.04 + o, -0.96);
      g.bezierCurveTo(0.4 + o, -0.96, 0.6 + o, -0.66, 0.48 + o, 0.02);
      g.quadraticCurveTo(0.44 + o, -0.2, 0.38 + o, -0.3);
      // Rounded, swept locks (not spikes), like soft sculpted hair.
      g.quadraticCurveTo(0.34 + o, -0.22, 0.27 + o, -0.25);
      g.quadraticCurveTo(0.22 + o, -0.38, 0.12 + o, -0.3);
      g.quadraticCurveTo(0.06 + o, -0.42, -0.06 + o, -0.32);
      g.quadraticCurveTo(-0.14 + o, -0.42, -0.24 + o, -0.33);
      g.quadraticCurveTo(-0.32 + o, -0.4, -0.37 + o, -0.3);
      g.quadraticCurveTo(-0.44 + o, -0.18, -0.47 + o, 0.02);
    } else {
      // Medium or long: a side part with swept bangs and locks framing the face.
      g.moveTo(-0.48 + o, 0.16);
      g.bezierCurveTo(-0.57 + o, -0.6, -0.27 + o, -0.88, 0.06 + o, -0.88);
      g.bezierCurveTo(0.4 + o, -0.88, 0.58 + o, -0.6, 0.49 + o, 0.2);
      g.quadraticCurveTo(0.45 + o, -0.14, 0.36 + o, -0.32);
      g.bezierCurveTo(0.26 + o, -0.44, 0.18 + o, -0.5, 0.13 + o, -0.58);
      g.bezierCurveTo(0.02 + o, -0.4, -0.18 + o, -0.3, -0.37 + o, -0.26);
      g.quadraticCurveTo(-0.44 + o, -0.08, -0.48 + o, 0.16);
    }
    g.closePath();
    g.fill();
    g.restore();
    // Strands following the hair flow, clipped to the hair, and a glossy highlight band.
    g.save();
    g.clip();
    // Chunky locks, each shaded like a rounded ribbon: lit on top, darker in the gaps.
    const part0 = male ? -0.1 : 0.13;
    const tipY = L.hairLen === 0 ? -0.4 : male ? -0.28 : -0.3;
    for (let k = -4; k <= 4; k++) {
      const x0 = part0 + o + k * 0.1, y0 = -0.93 + Math.abs(k) * 0.03;
      const dir = k === 0 ? 0.3 : Math.sign(k);
      const x1 = x0 + dir * 0.1 + k * 0.02, y1 = tipY + Math.abs(k) * 0.03;
      const lw = 0.075;
      const lgr = g.createLinearGradient(x0, y0, x1, y1);
      lgr.addColorStop(0, rgb(mix(L.hair, [255, 240, 220], 0.14), 0.4));
      lgr.addColorStop(1, rgb(shade(L.hair, 0.6), k % 2 ? 0.45 : 0.25));
      g.fillStyle = lgr;
      g.beginPath();
      g.moveTo(x0 - lw, y0);
      g.quadraticCurveTo((x0 + x1) / 2 - lw * 0.6 + dir * 0.03, (y0 + y1) / 2, x1, y1);
      g.quadraticCurveTo((x0 + x1) / 2 + lw * 0.6 + dir * 0.03, (y0 + y1) / 2, x0 + lw, y0);
      g.closePath();
      g.fill();
    }
    // The ring-shaped shine that rounded 3D hair shows around the crown.
    g.lineCap = 'round';
    for (const [lw, a] of [[0.09, 0.1], [0.04, 0.16]]) {
      g.strokeStyle = `rgba(255,248,235,${lum(L.hair) < 60 ? a * 0.8 : a * 1.3})`;
      g.lineWidth = lw;
      g.beginPath();
      g.ellipse(o - 0.02, -0.5, 0.36, 0.28, 0, Math.PI * 1.12, Math.PI * 1.72);
      g.stroke();
    }
    // A soft sheen across the crown.
    const sheen = g.createRadialGradient(o - 0.08, -0.74, 0.02, o - 0.08, -0.74, 0.34);
    sheen.addColorStop(0, `rgba(255,250,240,${lum(L.hair) < 60 ? 0.2 : 0.28})`);
    sheen.addColorStop(1, 'rgba(255,250,240,0)');
    g.fillStyle = sheen;
    g.fillRect(-0.7, -1.1, 1.4, 0.8);
    g.restore();
  }
}
