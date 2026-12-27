// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Receiver-side 3D cartoon avatar (privacy mode), in the style of animated-film characters:
// a sculpted head with real lighting and soft shadows, glossy eyes with eyelids, clay-like hair
// locks, and a face that moves: jaw, lips, smile, cheeks, eyelids, brows, gaze and head pose.
//
// It is personalised by the 14-byte "look" measured once from the sender's first picture
// (skin, hair, eyes, top, hair length, beard, face shape, male/female look; see
// capture/faceLook.js) and animated by the same 57 expression values as the photo-real head.
// Nothing of the real picture is used: the receiver only ever has those 14 bytes.

import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { CHANNELS, POSE_OFFSET } from '../codec/schema.js';

const I = Object.fromEntries(CHANNELS.map((n, i) => [n, i]));
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const smooth = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const col = (c) => new THREE.Color().setRGB(c[0] / 255, c[1] / 255, c[2] / 255, THREE.SRGBColorSpace);
const mixc = (c, d, t) => c.map((v, i) => v + (d[i] - v) * t);
const shade = (c, k) => c.map((v) => clamp(v * k, 0, 255));
const css = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;

export const DEFAULT_LOOK = {
  skin: [236, 196, 164], hair: [70, 48, 34], eye: [98, 62, 38], shirt: [86, 124, 160],
  hairLen: 0, gender: 1, beard: 0, faceRatio: 0.8,
};

// Expressions read better on a cartoon when they are a little stronger than on a real face.
const GAIN = 1.35;

const MOUTH_Y = -0.6;
const EYE_Y = -0.06;
const EYE_X = 0.38;
const EYE_R = 0.235;

export class ClayAvatar {
  constructor(canvas) {
    this.canvas = canvas;
    this.v = new Float32Array(CHANNELS.length);
    this.look = null;
    this.root = null;
    this.baseTz = null;
    this.renderer = null;
  }

  init() {
    if (this.renderer) return;
    const r = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true });
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    r.toneMapping = THREE.ACESFilmicToneMapping;
    r.toneMappingExposure = 1.05;
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer = r;
    this.scene = new THREE.Scene();
    this.scene.background = this.backdrop();
    const pmrem = new THREE.PMREMGenerator(r);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.55;
    this.camera = new THREE.PerspectiveCamera(28, 1, 0.1, 50);
    this.camera.position.set(0, -0.45, 8.2);
    this.camera.lookAt(0, -0.55, 0);
    // Studio lighting: warm key light from the upper left (casts soft shadows), a cool rim
    // light from behind, a soft fill, and sky/ground bounce.
    this.scene.add(new THREE.HemisphereLight(0xfff4e6, 0x8c7466, 0.85));
    const key = new THREE.DirectionalLight(0xfff0dc, 2.4);
    key.position.set(-3, 4, 6);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    Object.assign(key.shadow.camera, { left: -3, right: 3, top: 3, bottom: -4, near: 1, far: 20 });
    key.shadow.bias = -0.0004;
    key.shadow.normalBias = 0.02;
    key.shadow.radius = 5;
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0xe8f4ff, 1.6);
    rim.position.set(3.5, 2.5, -4);
    this.scene.add(rim);
    const fill = new THREE.DirectionalLight(0xffe2d2, 0.45);
    fill.position.set(4, -1, 4);
    this.scene.add(fill);
    this.unit = new THREE.SphereGeometry(1, 24, 16);
    this.drop = teardrop();
  }

  // Soft studio backdrop with out-of-focus lights, in the app's palette.
  backdrop() {
    const c = document.createElement('canvas');
    c.width = 512;
    c.height = 512;
    const g = c.getContext('2d');
    const grad = g.createLinearGradient(0, 0, 0, 512);
    grad.addColorStop(0, '#ECE7DA');
    grad.addColorStop(1, '#C4D6CC');
    g.fillStyle = grad;
    g.fillRect(0, 0, 512, 512);
    g.filter = 'blur(14px)';
    for (const [x, y, r, cc] of [[0.12, 0.2, 0.09, '#F8E8C6'], [0.88, 0.16, 0.12, '#FFFDF5'], [0.84, 0.6, 0.08, '#E2EEF9'], [0.08, 0.66, 0.1, '#FDEBDD']]) {
      g.globalAlpha = 0.8;
      g.fillStyle = cc;
      g.beginPath();
      g.arc(x * 512, y * 512, r * 512, 0, 7);
      g.fill();
    }
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    return t;
  }

  setLook(look) {
    this.init();
    this.look = { ...DEFAULT_LOOK, ...look };
    this.build();
    this.baseTz = null;
  }

  clear() {
    this.look = null;
    this.dispose();
    if (this.renderer) {
      this.renderer.setClearColor(0x000000, 0);
      this.renderer.clear();
    }
  }

  dispose() {
    if (!this.root) return;
    this.scene.remove(this.root);
    this.root.traverse((o) => {
      if (o.isMesh) {
        if (o.geometry !== this.unit && o.geometry !== this.drop) o.geometry.dispose();
        for (const m of [].concat(o.material)) {
          if (m.map && m.map !== this.blushTex) m.map.dispose();
          m.dispose();
        }
      }
    });
    this.root = null;
  }

  resize() {
    if (!this.renderer) return;
    const w = this.canvas.clientWidth || 480, h = this.canvas.clientHeight || 360;
    const s = this.renderer.getSize(new THREE.Vector2());
    if (s.x !== w || s.y !== h) {
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }
  }

  apply(values) {
    for (let i = 0; i < this.v.length; i++) this.v[i] = values[i] || 0;
  }

  // ---- Shape ---------------------------------------------------------------------------

  // A unit sphere bent into an animated-film head: a big rounded cranium, full cheeks and a
  // small chin (narrower for the feminine look; wider for a wide measured face).
  shapeFn() {
    const L = this.look;
    const W = 0.9 + (L.faceRatio - 0.8) * 0.6;
    const chin = L.gender === 2 ? 0.5 : 0.38;
    return (x, y, z, out) => {
      let X = x * W, Y = y * 1.1, Z = z * 0.96;
      if (y < 0) {
        const t = -y;
        X *= 1 - chin * t * t;
        Z *= 1 - 0.12 * t * t * t;
      } else X *= 1 + 0.05 * y;
      const ch = Math.exp(-((y + 0.3) ** 2) / 0.04) * Math.max(0, z) * Math.abs(x);
      X += Math.sign(x) * ch * 0.07;
      Z += ch * 0.05;
      return out.set(X, Y, Z);
    };
  }

  // A point on the head surface by direction: az = 0 is straight ahead, positive to the
  // viewer's right; el = elevation; k scales outwards (k > 1 lies above the skin).
  P(az, el, k = 1) {
    const u = [Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az)];
    return this.shape(u[0], u[1], u[2], new THREE.Vector3()).multiplyScalar(k);
  }

  // Height of the face surface (z) at (x, y), from a grid filled with the head's vertices.
  buildHeightmap(pos) {
    const N = 80, x0 = -1.2, y0 = -1.4, sx = 2.4 / N, sy = 2.4 / N;
    const hm = new Float32Array(N * N).fill(NaN);
    for (let i = 0; i < pos.length; i += 3) {
      const z = pos[i + 2];
      if (z <= 0) continue;
      const gx = Math.round((pos[i] - x0) / sx), gy = Math.round((pos[i + 1] - y0) / sy);
      if (gx < 0 || gy < 0 || gx >= N || gy >= N) continue;
      const k = gy * N + gx;
      if (!(hm[k] >= z)) hm[k] = z;
    }
    for (let pass = 0; pass < 8; pass++) {
      const next = hm.slice();
      for (let gy = 1; gy < N - 1; gy++) for (let gx = 1; gx < N - 1; gx++) {
        const k = gy * N + gx;
        if (!Number.isNaN(hm[k])) continue;
        let s = 0, n = 0;
        for (const d of [-1, 1, -N, N]) if (!Number.isNaN(hm[k + d])) { s += hm[k + d]; n++; }
        if (n >= 2) next[k] = s / n;
      }
      hm.set(next);
    }
    this.hm = { hm, N, x0, y0, sx, sy };
  }

  surf(x, y) {
    const { hm, N, x0, y0, sx, sy } = this.hm;
    const fx = clamp((x - x0) / sx, 0, N - 1.001), fy = clamp((y - y0) / sy, 0, N - 1.001);
    const ix = fx | 0, iy = fy | 0, tx = fx - ix, ty = fy - iy;
    const at = (a, b) => {
      const v = hm[b * N + a];
      return Number.isNaN(v) ? 0 : v;
    };
    return (at(ix, iy) * (1 - tx) + at(ix + 1, iy) * tx) * (1 - ty) + (at(ix, iy + 1) * (1 - tx) + at(ix + 1, iy + 1) * tx) * ty;
  }

  // ---- Build -----------------------------------------------------------------------------

  build() {
    this.dispose();
    const L = this.look;
    const fem = L.gender === 2;
    this.shape = this.shapeFn();
    const root = new THREE.Group();
    this.root = root;
    this.scene.add(root);

    const skinM = new THREE.MeshPhysicalMaterial({
      color: col(L.skin), roughness: 0.52,
      sheen: 0.5, sheenColor: col(mixc(L.skin, [255, 120, 96], 0.55)), sheenRoughness: 0.45,
      clearcoat: 0.06, clearcoatRoughness: 0.5,
      // A faint warm glow stands in for light scattering under the skin.
      emissive: col(shade(mixc(L.skin, [255, 90, 70], 0.45), 0.09)),
    });
    this.skinM = skinM;
    const hairM = new THREE.MeshPhysicalMaterial({
      color: col(L.hair), roughness: 0.42,
      sheen: 1, sheenColor: col(mixc(L.hair, [255, 238, 214], 0.55)), sheenRoughness: 0.3,
      clearcoat: 0.35, clearcoatRoughness: 0.35,
    });
    const browM = new THREE.MeshStandardMaterial({ color: col(shade(L.hair, 0.8)), roughness: 0.85 });
    const shirtM = new THREE.MeshPhysicalMaterial({ color: col(L.shirt), roughness: 0.9, sheen: 0.6, sheenColor: col(mixc(L.shirt, [255, 255, 255], 0.4)), sheenRoughness: 0.8 });
    const lipC = fem ? mixc(L.skin, [196, 82, 90], 0.5) : mixc(L.skin, [176, 84, 80], 0.5);
    this.mats = {
      lip: new THREE.MeshPhysicalMaterial({ color: col(lipC), roughness: 0.35, clearcoat: 0.7, clearcoatRoughness: 0.2, polygonOffset: true, polygonOffsetFactor: -4 }),
      cavity: new THREE.MeshStandardMaterial({ color: 0x3a1418, roughness: 1, polygonOffset: true, polygonOffsetFactor: -2 }),
      teeth: new THREE.MeshStandardMaterial({ color: 0xfbf7ef, roughness: 0.3, polygonOffset: true, polygonOffsetFactor: -3 }),
      tongue: new THREE.MeshStandardMaterial({ color: 0xc4555c, roughness: 0.5, polygonOffset: true, polygonOffsetFactor: -3 }),
    };

    // Body: neck, rounded shoulders and a collar.
    const body = new THREE.Group();
    root.add(body);
    this.body = body;
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(fem ? 0.3 : 0.36, fem ? 0.34 : 0.4, 1.1, 32), skinM);
    neck.position.set(0, -1.4, -0.12);
    body.add(neck);
    const prof = [[0.0, -1.78], [0.55, -1.76], [1.15, -1.9], [1.58, -2.15], [1.78, -2.6], [1.86, -3.8], [0, -3.8]].map(([x, y]) => new THREE.Vector2(x, y));
    const torso = new THREE.Mesh(new THREE.LatheGeometry(prof, 48), shirtM);
    torso.scale.set(fem ? 0.92 : 1, 1, 0.55);
    torso.position.z = -0.25;
    body.add(torso);
    const collar = new THREE.Mesh(new THREE.TorusGeometry(fem ? 0.42 : 0.5, 0.09, 12, 40), new THREE.MeshPhysicalMaterial({ color: col(shade(L.shirt, 0.82)), roughness: 0.9 }));
    collar.rotation.x = Math.PI / 2;
    collar.scale.set(1, 0.75, 1);
    collar.position.set(0, -1.86, -0.12);
    body.add(collar);

    // The head turns about the top of the neck.
    const pivot = new THREE.Group();
    pivot.position.set(0, -0.95, 0);
    root.add(pivot);
    this.pivot = pivot;
    const head = new THREE.Group();
    head.position.set(0, 0.95, 0);
    pivot.add(head);
    this.head = head;

    const hg = new THREE.SphereGeometry(1, 96, 72);
    const pos = hg.attributes.position.array;
    const tmp = new THREE.Vector3();
    for (let i = 0; i < pos.length; i += 3) {
      this.shape(pos[i], pos[i + 1], pos[i + 2], tmp);
      pos[i] = tmp.x;
      pos[i + 1] = tmp.y;
      pos[i + 2] = tmp.z;
    }
    hg.computeVertexNormals();
    this.buildHeightmap(pos);
    const headMesh = new THREE.Mesh(hg, skinM);
    head.add(headMesh);
    this.movers = [{ geo: hg, base: Float32Array.from(pos), k: 1 }];

    // Ears.
    const W = 0.9 + (L.faceRatio - 0.8) * 0.6;
    for (const s of [-1, 1]) {
      const ear = new THREE.Mesh(this.unit, skinM);
      ear.scale.set(0.1, 0.21, 0.16);
      ear.position.set(s * W * 0.93, -0.16, -0.05);
      ear.rotation.y = s * 0.35;
      head.add(ear);
    }

    // Button nose sitting on the face, with a soft rounded tip.
    const nose = new THREE.Mesh(this.unit, skinM);
    const nk = fem ? 0.85 : 1;
    nose.scale.set(0.15 * nk, 0.13 * nk, 0.13 * nk);
    nose.position.set(0, -0.33, this.surf(0, -0.33) - 0.02);
    head.add(nose);

    this.buildEyes(head, L, skinM);
    this.buildHair(head, L, hairM);
    if (L.beard > 0.12) this.buildBeard(head, L);

    // Blush on the cheeks, stronger with a smile.
    this.blushTex ||= radialTexture();
    this.blush = [-1, 1].map((s) => {
      const m = new THREE.Mesh(new THREE.CircleGeometry(0.2, 24), new THREE.MeshBasicMaterial({
        map: this.blushTex, color: 0xe8707a, transparent: true, opacity: 0, depthWrite: false,
        polygonOffset: true, polygonOffsetFactor: -2,
      }));
      m.rotation.y = s * 0.55;
      head.add(m);
      return { m, s };
    });

    // Brows and mouth are rebuilt every frame from the expression values.
    this.brows = [-1, 1].map((s) => {
      const m = new THREE.Mesh(new THREE.BufferGeometry(), browM);
      head.add(m);
      return { m, s };
    });
    this.mouth = {};
    for (const k of ['cavity', 'teeth', 'tongue', 'upper', 'lower']) {
      const m = new THREE.Mesh(new THREE.BufferGeometry(), k === 'upper' || k === 'lower' ? this.mats.lip : this.mats[k]);
      head.add(m);
      this.mouth[k] = m;
    }

    root.traverse((o) => {
      if (o.isMesh && !o.material.transparent && !Object.values(this.mouth).includes(o)) {
        o.castShadow = true;
        o.receiveShadow = true;
      }
    });
  }

  buildEyes(head, L, skinM) {
    const fem = L.gender === 2;
    const irisTex = irisTexture(L.eye);
    const eyeM = new THREE.MeshPhysicalMaterial({ map: irisTex, roughness: 0.15, clearcoat: 1, clearcoatRoughness: 0.03 });
    const lashM = new THREE.MeshStandardMaterial({ color: 0x24160f, roughness: 0.7 });
    const TU = 0.98, TL = 0.62; // rest angles of the upper and lower lid edges
    const lidM = skinM.clone();
    lidM.side = THREE.DoubleSide;
    this.eyes = [1, -1].map((s) => {
      // s = +1: the subject's left eye, on the viewer's right (the stage is mirrored).
      const g = new THREE.Group();
      const ex = s * EYE_X;
      g.position.set(ex, EYE_Y, this.surf(ex, EYE_Y) - EYE_R * 0.42);
      g.rotation.y = s * 0.12;
      head.add(g);
      const ball = new THREE.Mesh(new THREE.SphereGeometry(EYE_R, 40, 28), eyeM);
      g.add(ball);
      const upper = new THREE.Group();
      g.add(upper);
      // Lids are slices of a sphere around the eye, bounded by a plane through its
      // horizontal axis; turning a lid about that axis opens and closes the eye.
      upper.add(new THREE.Mesh(lidGeometry(EYE_R * 1.07, -1.9, TU), lidM));
      const edge = (psi, r) => new THREE.CatmullRomCurve3(Array.from({ length: 13 }, (_, k) => {
        const chi = -1.45 + (2.9 * k) / 12;
        return new THREE.Vector3(r * Math.sin(chi), r * Math.cos(chi) * Math.cos(psi), r * Math.cos(chi) * Math.sin(psi));
      }));
      upper.add(new THREE.Mesh(new THREE.TubeGeometry(edge(TU, EYE_R * 1.085), 24, fem ? 0.02 : 0.013, 8, false), lashM));
      if (fem) {
        // Two lashes flicking out at the outer corner.
        for (const [chi, len] of [[1.3, 0.09], [1.05, 0.07]]) {
          const r = EYE_R * 1.09;
          const l = new THREE.Mesh(this.drop, lashM);
          l.scale.set(0.012, len, 0.008);
          l.position.set(s * (r * Math.sin(chi) + len * 0.45), r * Math.cos(chi) * Math.cos(TU) + len * 0.35, r * Math.cos(chi) * Math.sin(TU));
          l.rotation.z = -s * 1.0;
          upper.add(l);
        }
      }
      const lower = new THREE.Group();
      g.add(lower);
      lower.add(new THREE.Mesh(lidGeometry(EYE_R * 1.06, Math.PI - TL, Math.PI + 1.2), lidM));
      return { s, g, ball, upper, lower, closeAngle: Math.PI - TL + 0.05 - TU };
    });
  }

  buildHair(head, L, hairM) {
    const fem = L.gender === 2;
    const len = L.hairLen;
    // A cap of hair over the cranium. Its front edge follows the hairline.
    const hairline = (x) => (fem ? 0.5 - 0.12 * x : len === 0 ? 0.42 - 0.22 * x * x : 0.48 - 0.2 * x * x);
    const cg = new THREE.SphereGeometry(1, 72, 44, 0, Math.PI * 2, 0, 1.95);
    const p = cg.attributes.position.array;
    const tmp = new THREE.Vector3();
    for (let i = 0; i < p.length; i += 3) {
      let x = p[i], y = p[i + 1], z = p[i + 2];
      if (z > 0.15) {
        const hl = hairline(x) / 1.1;
        if (y < hl) {
          // Pull the vertex up to the hairline, keeping its direction around the head.
          const az = Math.atan2(x, z);
          const el = Math.asin(clamp(hl, -1, 1));
          x = Math.cos(el) * Math.sin(az);
          y = hl;
          z = Math.cos(el) * Math.cos(az);
        }
      }
      this.shape(x, y, z, tmp).multiplyScalar(1.045);
      p[i] = tmp.x;
      p[i + 1] = tmp.y;
      p[i + 2] = tmp.z;
    }
    cg.computeVertexNormals();
    head.add(new THREE.Mesh(cg, hairM));

    const lock = (a, b, w, d) => this.lock(head, hairM, a, b, w, d);
    const P = (az, el, k) => this.P(az, el, k);
    if (!fem && len === 0) {
      // Short: a swept-up quiff of rounded locks.
      for (let i = -3; i <= 3; i++) lock(P(i * 0.2, 0.42, 1.03), P(i * 0.2 + 0.28, 0.78, 1.2 - Math.abs(i) * 0.02), 0.2, 0.11);
      for (let i = -2; i <= 2; i++) lock(P(i * 0.35, 0.78, 1.04), P(i * 0.42 + 0.2, 1.25, 1.1), 0.26, 0.12);
    } else if (!fem) {
      // Medium, masculine: a full fringe falling in soft locks over the forehead.
      for (let i = -3; i <= 3; i++) lock(P(i * 0.26, 1.0, 1.04), P(i * 0.3 + 0.1, 0.4 + Math.abs(i) * 0.05, 1.08), 0.32, 0.09);
      for (const s of [-1, 1]) lock(P(s * 1.05, 0.7, 1.05), P(s * 1.25, 0.05, 1.06), 0.24, 0.12);
    } else {
      // Feminine: a side part with bangs sweeping across, and locks framing the face.
      const part = 0.3;
      for (const [b, e, w] of [[[part, 1.05], [-0.4, 0.45], 0.26], [[part - 0.1, 1.0], [-0.75, 0.3], 0.24], [[part - 0.25, 1.15], [-1.0, 0.25], 0.24], [[part + 0.05, 1.0], [0.75, 0.45], 0.22], [[part + 0.2, 1.1], [1.0, 0.3], 0.22], [[-0.5, 0.95], [-1.0, 0.3], 0.26]]) {
        lock(P(b[0], b[1], 1.04), P(e[0], e[1], 1.1), w, 0.12);
      }
    }
    if (fem || len >= 1) {
      // Back hair and locks beside the face: to the jaw (medium) or the shoulders (long).
      const long = len >= 2;
      const back = new THREE.Mesh(this.unit, hairM);
      back.scale.set(1.12, long ? 1.45 : 1.15, long ? 0.6 : 0.72);
      back.position.set(0, long ? -0.5 : -0.3, long ? -0.72 : -0.45);
      head.add(back);
      if (fem || long) {
        for (const s of [-1, 1]) {
          const top = P(s * 1.15, 0.35, 1.06);
          const end = long ? new THREE.Vector3(s * 1.0, -1.85, 0.05) : new THREE.Vector3(s * 0.92, -0.95, 0.12);
          lock(top, end, 0.3, 0.17);
          lock(P(s * 1.45, 0.3, 1.05), end.clone().add(new THREE.Vector3(s * 0.15, 0.1, -0.25)), 0.32, 0.18);
        }
      }
    }
  }

  // One rounded lock of hair from a to b (thick at a, tapering to a soft tip at b).
  lock(parent, mat, a, b, w, d) {
    const dir = b.clone().sub(a);
    const len = dir.length();
    dir.normalize();
    const mid = a.clone().add(b).multiplyScalar(0.5);
    const out = mid.clone().normalize();
    const x = new THREE.Vector3().crossVectors(dir, out).normalize();
    const z = new THREE.Vector3().crossVectors(x, dir).normalize();
    const m = new THREE.Mesh(this.drop, mat);
    m.matrixAutoUpdate = false;
    m.matrix.makeBasis(x.multiplyScalar(w), dir.multiplyScalar(len / 2), z.multiplyScalar(d)).setPosition(mid);
    parent.add(m);
    return m;
  }

  buildBeard(head, L) {
    const full = L.beard >= 0.6;
    const c = mixc(shade(L.hair, 0.95), L.skin, full ? 0.05 : 0.3);
    const mat = new THREE.MeshPhysicalMaterial({
      color: col(c), roughness: 0.8, sheen: 0.6, sheenColor: col(mixc(c, [255, 240, 220], 0.4)),
      transparent: !full, opacity: full ? 1 : 0.22 + 0.45 * L.beard, depthWrite: full,
    });
    const g = new THREE.SphereGeometry(1, 72, 30, -0.15, Math.PI + 0.3, 2.0, Math.PI - 2.0);
    const p = g.attributes.position.array;
    const tmp = new THREE.Vector3();
    for (let i = 0; i < p.length; i += 3) {
      this.shape(p[i], p[i + 1], p[i + 2], tmp).multiplyScalar(full ? 1.035 : 1.008);
      // Leave the mouth clear: the beard frames it instead of covering it.
      const mxr = (tmp.x / 0.36) ** 2 + ((tmp.y - MOUTH_Y + 0.03) / 0.17) ** 2;
      if (tmp.z > 0 && mxr < 1) tmp.multiplyScalar(1 - (full ? 0.06 : 0.02) * (1 - mxr) ** 0.3);
      p[i] = tmp.x;
      p[i + 1] = tmp.y;
      p[i + 2] = tmp.z;
    }
    g.computeVertexNormals();
    head.add(new THREE.Mesh(g, mat));
    this.movers.push({ geo: g, base: Float32Array.from(p), k: 1 });
    this.mouthLift = 0.03;
    if (full) {
      for (const s of [-1, 1]) {
        const a = new THREE.Vector3(s * 0.03, -0.44, 0), b = new THREE.Vector3(s * 0.33, -0.5, 0);
        a.z = this.surf(a.x, a.y) + 0.035;
        b.z = this.surf(b.x, b.y) + 0.03;
        this.lock(head, mat, a, b, 0.055, 0.03);
      }
    }
  }

  // ---- Animate ---------------------------------------------------------------------------

  // Bend the head (and beard) for the jaw and the smile: the chin drops as the mouth opens,
  // and the cheeks rise and round out in a smile.
  deform(jaw, smileL, smileR) {
    for (const { geo, base } of this.movers) {
      const p = geo.attributes.position.array;
      for (let i = 0; i < p.length; i += 3) {
        const x = base[i], y = base[i + 1], z = base[i + 2];
        let Y = y, Z = z;
        if (z > -0.3 && y < MOUTH_Y + 0.05) {
          const w = smooth(MOUTH_Y + 0.05, MOUTH_Y - 0.3, y) * smooth(-0.3, 0.2, z);
          Y -= jaw * 0.22 * w;
          Z -= jaw * 0.04 * w;
        }
        if (z > 0) {
          const sm = x > 0 ? smileL : smileR;
          const g = Math.exp(-((Math.abs(x) - 0.45) ** 2 + (y + 0.36) ** 2) / 0.035);
          Y += sm * 0.07 * g;
          Z += sm * 0.06 * g;
        }
        p[i + 1] = Y;
        p[i + 2] = Z;
      }
      geo.attributes.position.needsUpdate = true;
      geo.computeVertexNormals();
    }
  }

  // Lay a flat 2D shape onto the face surface, `lift` above the skin.
  onFace(shape, lift) {
    const g = new THREE.ShapeGeometry(shape, 14);
    const p = g.attributes.position.array;
    for (let i = 0; i < p.length; i += 3) p[i + 2] = this.surf(p[i], p[i + 1]) + lift;
    g.computeVertexNormals();
    return g;
  }

  setGeo(mesh, geo) {
    mesh.geometry.dispose();
    mesh.geometry = geo;
  }

  updateMouth(v, jaw) {
    const L = this.look, fem = L.gender === 2;
    const smL = clamp(v[I.mouthSmileLeft] * GAIN, 0, 1), smR = clamp(v[I.mouthSmileRight] * GAIN, 0, 1);
    const smile = (smL + smR) / 2;
    const frown = clamp((v[I.mouthFrownLeft] + v[I.mouthFrownRight]) / 2 * GAIN, 0, 1);
    const stretch = (v[I.mouthStretchLeft] + v[I.mouthStretchRight]) / 2;
    const pucker = v[I.mouthPucker], funnel = v[I.mouthFunnel];
    const lift = this.mouthLift || 0.022;
    const mx = clamp((v[I.mouthLeft] - v[I.mouthRight]) * 0.12, -0.08, 0.08);
    const my = MOUTH_Y - jaw * 0.03;
    const mw = 0.3 * (1 + 0.35 * smile + 0.25 * stretch - 0.4 * pucker - 0.3 * funnel);
    const oh = jaw * 0.3 + funnel * 0.06;
    // Corners: the viewer's right is the subject's left (mirrored stage).
    const yR = my + 0.11 * smL - 0.07 * frown, yL = my + 0.11 * smR - 0.07 * frown;
    const xl = mx - mw, xr = mx + mw;
    const seam = my - 0.1 * smile + 0.04 * frown;
    const topC = seam + 0.012 + oh * 0.22;
    const botC = seam - 0.012 - oh * 1.0 - Math.max(0, smile - 0.2) * 0.14;
    const gap = (topC - botC) / 2;

    const cav = new THREE.Shape();
    cav.moveTo(xl, yL);
    cav.quadraticCurveTo(mx, topC, xr, yR);
    cav.quadraticCurveTo(mx, botC, xl, yL);
    this.setGeo(this.mouth.cavity, this.onFace(cav, lift));

    const showTeeth = gap > 0.025;
    this.mouth.teeth.visible = showTeeth;
    if (showTeeth) {
      const th = Math.min(gap * 0.8, 0.07);
      const t = new THREE.Shape();
      t.moveTo(xl, yL);
      t.quadraticCurveTo(mx, topC, xr, yR);
      t.quadraticCurveTo(mx, topC - th * 2, xl, yL);
      this.setGeo(this.mouth.teeth, this.onFace(t, lift + 0.006));
    }
    this.mouth.tongue.visible = gap > 0.07;
    if (gap > 0.07) {
      const t = new THREE.Shape();
      const by = (yL + yR) / 4 + botC / 2;
      t.absellipse(mx, by + 0.05, mw * 0.45, Math.min(0.06, gap * 0.4), 0, Math.PI * 2);
      this.setGeo(this.mouth.tongue, this.onFace(t, lift + 0.004));
    }
    // Upper lip with a cupid's bow; a fuller lower lip.
    const up = 0.07 + (fem ? 0.01 : 0) + oh * 0.12;
    const u = new THREE.Shape();
    u.moveTo(xl, yL);
    u.quadraticCurveTo(mx - mw * 0.5, my + up, mx - mw * 0.16, my + up - 0.004);
    u.quadraticCurveTo(mx, my + up - 0.028, mx + mw * 0.16, my + up - 0.004);
    u.quadraticCurveTo(mx + mw * 0.5, my + up, xr, yR);
    u.quadraticCurveTo(mx, topC, xl, yL);
    this.setGeo(this.mouth.upper, this.onFace(u, lift + 0.012));
    const lt = fem ? 0.085 : 0.065;
    const lo = new THREE.Shape();
    lo.moveTo(xl + mw * 0.06, yL - 0.004);
    lo.quadraticCurveTo(mx, botC, xr - mw * 0.06, yR - 0.004);
    lo.quadraticCurveTo(mx, botC - lt * 2, xl + mw * 0.06, yL - 0.004);
    this.setGeo(this.mouth.lower, this.onFace(lo, lift + 0.012));
    return smile;
  }

  updateBrows(v) {
    const fem = this.look.gender === 2;
    for (const { m, s } of this.brows) {
      const S = s === 1 ? 'Left' : 'Right';
      const inner = v[I.browInnerUp] * GAIN, outer = v[I['browOuterUp' + S]] * GAIN, down = v[I['browDown' + S]] * GAIN;
      const pts = [
        [s * 0.17, 0.2 + inner * 0.13 - down * 0.08],
        [s * 0.36, 0.27 + (fem ? 0.03 : 0.015) + inner * 0.06 + outer * 0.06 - down * 0.06],
        [s * 0.56, 0.19 + outer * 0.11 - down * 0.03],
      ].map(([x, y]) => new THREE.Vector3(x, y, this.surf(x, y) + 0.01));
      const curve = new THREE.CatmullRomCurve3(pts);
      const g = new THREE.TubeGeometry(curve, 16, fem ? 0.024 : 0.036, 8, false);
      // Taper towards the outer end.
      const p = g.attributes.position.array;
      for (let i = 0; i < p.length; i += 3) {
        const t = clamp((Math.abs(p[i]) - 0.17) / 0.39, 0, 1);
        const c = curve.getPoint(t);
        const k = 1 - 0.55 * t;
        p[i] = c.x + (p[i] - c.x) * k;
        p[i + 1] = c.y + (p[i + 1] - c.y) * k;
        p[i + 2] = c.z + (p[i + 2] - c.z) * k * 0.6;
      }
      g.computeVertexNormals();
      this.setGeo(m, g);
    }
  }

  updateEyes(v, smile) {
    for (const e of this.eyes) {
      const S = e.s === 1 ? 'Left' : 'Right';
      const blink = v[I['eyeBlink' + S]], wide = v[I['eyeWide' + S]] * GAIN, squint = v[I['eyeSquint' + S]];
      const cheek = v[I['cheekSquint' + S]];
      const open = clamp(1 - blink * 1.15 + wide * 0.4 - squint * 0.3, 0, 1.35);
      e.upper.rotation.x = (1 - open) * e.closeAngle;
      // Smiling eyes: the lower lid rises with a smile, cheek raise or squint.
      e.lower.rotation.x = -clamp(smile * 0.6 + cheek * 0.9 + squint * 0.5, 0, 1) * 0.42;
      const lookX = e.s * (v[I['eyeLookOut' + S]] - v[I['eyeLookIn' + S]]);
      const lookY = v[I['eyeLookDown' + S]] - v[I['eyeLookUp' + S]];
      e.ball.rotation.set(clamp(lookY, -1, 1) * 0.4, clamp(lookX, -1, 1) * 0.5, 0);
    }
  }

  render() {
    if (!this.renderer) return;
    if (!this.look || !this.root) {
      this.renderer.setClearColor(0x000000, 0);
      this.renderer.clear();
      return;
    }
    const v = this.v;
    const t = performance.now() / 1000;
    // Speech moves the real jaw only a little (jawOpen rarely passes 0.2), so the cartoon
    // scales it by this speaker's recent peak: normal talking then clearly opens the mouth.
    const rawJaw = Math.max(0, v[I.jawOpen] + (v[I.mouthLowerDownLeft] + v[I.mouthLowerDownRight]) * 0.2 - v[I.mouthClose] * 0.5);
    this.jawPeak = Math.max(rawJaw, (this.jawPeak || 0.15) * 0.997, 0.12);
    const jaw = clamp((rawJaw / this.jawPeak) * 0.8, 0, 1);
    const smL = clamp(v[I.mouthSmileLeft] * GAIN, 0, 1), smR = clamp(v[I.mouthSmileRight] * GAIN, 0, 1);
    this.deform(jaw, Math.max(smL, v[I.cheekSquintLeft]), Math.max(smR, v[I.cheekSquintRight]));
    const smile = this.updateMouth(v, jaw);
    this.updateBrows(v);
    this.updateEyes(v, smile);
    const base = this.look.gender === 2 ? 0.45 : 0.25;
    for (const { m, s } of this.blush) {
      const x = s * 0.5, y = -0.34 + smile * 0.05;
      m.position.set(x, y, this.surf(x, y) + 0.015);
      m.material.opacity = base + 0.35 * smile;
    }
    // Head pose, as in the photo-real head; a slow breath moves the shoulders.
    const pitch = clamp(v[POSE_OFFSET], -0.6, 0.6), yaw = clamp(v[POSE_OFFSET + 1], -0.7, 0.7), roll = clamp(v[POSE_OFFSET + 2], -0.5, 0.5);
    this.pivot.rotation.set(pitch, yaw, roll, 'YXZ');
    const tz = v[POSE_OFFSET + 5];
    if (this.baseTz === null && tz < -5) this.baseTz = tz;
    const zoom = this.baseTz && tz < -5 ? clamp(this.baseTz / tz, 0.88, 1.15) : 1;
    this.root.scale.setScalar(zoom);
    this.root.position.set(clamp(v[POSE_OFFSET + 3] * 0.02, -0.5, 0.5), clamp(v[POSE_OFFSET + 4] * 0.02, -0.4, 0.4), 0);
    this.body.position.y = 0.24 + Math.sin(t * 1.6) * 0.012;
    this.renderer.render(this.scene, this.camera);
  }
}

// A slice of a sphere between angles psiA and psiB, measured about the x axis from +y
// towards +z (0 = top, pi/2 = straight ahead): an eyelid.
function lidGeometry(r, psiA, psiB) {
  const nu = 24, nv = 28, pos = [], idx = [];
  for (let i = 0; i <= nu; i++) {
    const psi = psiA + ((psiB - psiA) * i) / nu;
    for (let j = 0; j <= nv; j++) {
      const chi = -Math.PI / 2 + 0.06 + ((Math.PI - 0.12) * j) / nv;
      pos.push(r * Math.sin(chi), r * Math.cos(chi) * Math.cos(psi), r * Math.cos(chi) * Math.sin(psi));
    }
  }
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) {
    const a = i * (nv + 1) + j, b = a + nv + 1;
    idx.push(a, a + 1, b, b, a + 1, b + 1);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

// A sphere that tapers to a soft point along +y: the basic hair lock.
function teardrop() {
  const g = new THREE.SphereGeometry(1, 24, 18);
  const p = g.attributes.position.array;
  for (let i = 0; i < p.length; i += 3) {
    const k = 1 - 0.75 * Math.max(0, p[i + 1]) ** 1.3;
    p[i] *= k;
    p[i + 2] *= k;
  }
  g.computeVertexNormals();
  return g;
}

// The eyeball texture: white with the iris and pupil centred on the front of the sphere.
function irisTexture(eye) {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 256;
  const g = c.getContext('2d');
  g.fillStyle = '#F8F6F2';
  g.fillRect(0, 0, 512, 256);
  const x = 128, y = 128, r = 44;
  const grad = g.createRadialGradient(x, y + 10, 4, x, y, r);
  grad.addColorStop(0, css(mixc(eye, [255, 226, 150], 0.4)));
  grad.addColorStop(0.5, css(eye));
  grad.addColorStop(1, css(shade(eye, 0.45)));
  g.fillStyle = grad;
  g.beginPath();
  g.arc(x, y, r, 0, 7);
  g.fill();
  g.strokeStyle = css(shade(eye, 0.55), 0.4);
  g.lineWidth = 1.5;
  for (let a = 0; a < 6.28; a += 0.2) {
    g.beginPath();
    g.moveTo(x + Math.cos(a) * r * 0.45, y + Math.sin(a) * r * 0.45);
    g.lineTo(x + Math.cos(a) * r * 0.92, y + Math.sin(a) * r * 0.92);
    g.stroke();
  }
  g.strokeStyle = css(shade(eye, 0.25), 0.85);
  g.lineWidth = 5;
  g.beginPath();
  g.arc(x, y, r - 2.5, 0, 7);
  g.stroke();
  g.fillStyle = '#0E0907';
  g.beginPath();
  g.arc(x, y, r * 0.42, 0, 7);
  g.fill();
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

function radialTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, 'rgba(255,255,255,1)');
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}
