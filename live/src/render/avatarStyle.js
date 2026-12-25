// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Hair, eyebrows and skin for the 3D avatar, built procedurally and fitted to the head by
// ray casting, so no extra model files are needed. Two looks: 'masculine' (short hair, straighter
// thicker brows) and 'feminine' (long hair to the shoulders, thinner arched brows).

import * as THREE from 'three';
import { CHANNELS } from '../codec/schema.js';

const ch = (n) => CHANNELS.indexOf(n);
const BROW = {
  inner: ch('browInnerUp'), outL: ch('browOuterUpLeft'), outR: ch('browOuterUpRight'),
  downL: ch('browDownLeft'), downR: ch('browDownRight'),
};

function strandTexture(base, light) {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const g = c.getContext('2d');
  g.fillStyle = base;
  g.fillRect(0, 0, 256, 256);
  for (let i = 0; i < 900; i++) {
    const x = Math.random() * 256;
    g.strokeStyle = Math.random() < 0.5 ? light : 'rgba(0,0,0,0.35)';
    g.globalAlpha = 0.25 + Math.random() * 0.35;
    g.lineWidth = 0.6 + Math.random();
    g.beginPath();
    g.moveTo(x, 0);
    g.bezierCurveTo(x + 6, 80, x - 6, 170, x + 3, 256);
    g.stroke();
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  return t;
}

export class AvatarStyle {
  constructor(avatar) {
    this.avatar = avatar;
    this.group = null;
    this.style = null;
    this.head = null;
    avatar.pivot.traverse((o) => {
      if (o.isMesh && (!this.head || o.geometry.attributes.position.count > this.head.geometry.attributes.position.count)) this.head = o;
    });
    this.centre = new THREE.Vector3(0, 0.15, -0.1);
    this.ray = new THREE.Raycaster();
  }

  // Distance from the head centre to the skin along a direction (pivot space), from a
  // spherical depth map of the head's own vertices (built once; a lookup is instant).
  buildMap() {
    const p = this.avatar.pivot;
    p.updateMatrixWorld(true);
    const toPivot = p.matrixWorld.clone().invert().multiply(this.head.matrixWorld);
    const pos = this.head.geometry.attributes.position;
    const NU = 72, NV = 36;
    const map = new Float32Array(NU * NV);
    const v = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i).applyMatrix4(toPivot).sub(this.centre);
      const r = v.length();
      const u = Math.floor(((Math.atan2(v.x, v.z) / Math.PI + 1) / 2) * NU) % NU;
      const w = Math.min(NV - 1, Math.floor((Math.acos(Math.max(-1, Math.min(1, v.y / r))) / Math.PI) * NV));
      map[w * NU + u] = Math.max(map[w * NU + u], r);
    }
    // Fill holes from neighbours (a few passes).
    for (let pass = 0; pass < 6; pass++) {
      for (let w = 0; w < NV; w++) {
        for (let u = 0; u < NU; u++) {
          if (map[w * NU + u]) continue;
          let s2 = 0, n = 0;
          for (const [du, dw] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
            const ww = w + dw;
            if (ww < 0 || ww >= NV) continue;
            const val = map[ww * NU + ((u + du + NU) % NU)];
            if (val) { s2 += val; n++; }
          }
          if (n) map[w * NU + u] = s2 / n;
        }
      }
    }
    this.map = map;
    this.NU = NU;
    this.NV = NV;
  }

  surface(dir) {
    if (!this.map) this.buildMap();
    const d = dir.clone().normalize();
    const fu = ((Math.atan2(d.x, d.z) / Math.PI + 1) / 2) * this.NU - 0.5;
    const fv = (Math.acos(Math.max(-1, Math.min(1, d.y))) / Math.PI) * this.NV - 0.5;
    const u0 = Math.floor(fu), v0 = Math.max(0, Math.min(this.NV - 2, Math.floor(fv)));
    const a = fu - u0, b = Math.max(0, Math.min(1, fv - v0));
    const at = (u, w) => this.map[w * this.NU + ((u % this.NU) + this.NU) % this.NU];
    const r = (1 - a) * (1 - b) * at(u0, v0) + a * (1 - b) * at(u0 + 1, v0) + (1 - a) * b * at(u0, v0 + 1) + a * b * at(u0 + 1, v0 + 1);
    return r || null;
  }

  set(style) {
    if (style === this.style || !this.head) return;
    const t0 = performance.now();
    this.style = style;
    const pivot = this.avatar.pivot;
    if (this.group) {
      pivot.remove(this.group);
      this.group.traverse((o) => o.geometry && o.geometry.dispose());
    }
    // Measure with the head at rest, facing the camera.
    const saved = { r: pivot.rotation.clone(), p: pivot.position.clone() };
    pivot.rotation.set(0, 0, 0);
    pivot.position.set(0, 0, 0);
    this.group = new THREE.Group();
    const fem = style === 'feminine';
    this.head.material = this.head.material.clone();
    this.head.material.color.set(fem ? '#f2c9ae' : '#dcae8c');
    const hairCol = fem ? '#3a2418' : '#1f1712';
    const hairMat = new THREE.MeshStandardMaterial({ map: strandTexture(hairCol, fem ? '#6b4632' : '#3d2c22'), roughness: 0.75, metalness: 0.0, side: THREE.DoubleSide });
    this.group.add(this.cap(hairMat, fem));
    if (fem) this.group.add(this.curtain(hairMat));
    this.brows = this.makeBrows(fem);
    this.group.add(this.brows.L.mesh, this.brows.R.mesh);
    this.makeBody(fem);
    pivot.add(this.group);
    this.buildMs = performance.now() - t0;
    pivot.rotation.copy(saved.r);
    pivot.position.copy(saved.p);
  }

  // Hair cap: a fine sphere around the skull pushed onto the skin (+thickness), keeping only
  // the part above a hairline that runs high at the forehead and low at the nape.
  cap(mat, fem) {
    const geo = new THREE.SphereGeometry(1, 96, 64);
    const pos = geo.attributes.position;
    const keep = new Uint8Array(pos.count);
    const d = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      d.fromBufferAttribute(pos, i).normalize();
      const front = Math.max(0, d.z), back = Math.max(0, -d.z);
      const side = 1 - Math.abs(d.z);
      // Hairline height (as the y of the direction): forehead, temples above the ears, nape.
      const line = (fem ? 0.6 : 0.68) * front ** 1.3 + (fem ? -0.15 : 0.12) * side - (fem ? 0.75 : 0.45) * back ** 1.2
        + 0.03 * Math.sin(d.x * 40); // slightly uneven, like a real hairline
      const r = this.surface(d);
      if (r === null) continue;
      const bulk = (fem ? 0.1 : 0.05) + (fem ? 0.06 : 0.09) * Math.max(0, d.y) ** 2 + (fem ? 0.04 : 0) * back + 0.012 * Math.sin(d.x * 23 + d.z * 17);
      pos.setXYZ(i, this.centre.x + d.x * (r + bulk), this.centre.y + d.y * (r + bulk), this.centre.z + d.z * (r + bulk));
      keep[i] = d.y > line ? 1 : 0;
    }
    const idx = geo.index.array, kept = [];
    for (let i = 0; i < idx.length; i += 3) {
      if (keep[idx[i]] && keep[idx[i + 1]] && keep[idx[i + 2]]) kept.push(idx[i], idx[i + 1], idx[i + 2]);
    }
    geo.setIndex(kept);
    geo.computeVertexNormals();
    return new THREE.Mesh(geo, mat);
  }

  // Long hair falling behind and beside the head to the shoulders.
  curtain(mat) {
    const rows = 16, cols = 36;
    const geo = new THREE.BufferGeometry();
    const p = [], uv = [], idx = [];
    const top = 0.35, bottom = -2.1;
    // One ray per column: from in front of one ear, round the back, to in front of the other.
    const radius = [];
    for (let c = 0; c <= cols; c++) {
      const a = THREE.MathUtils.degToRad(70 + (220 * c) / cols);
      radius.push((this.surface(new THREE.Vector3(Math.sin(a), 0.15, Math.cos(a)).normalize()) || 1) + 0.1);
    }
    for (let r = 0; r <= rows; r++) {
      const v = r / rows;
      const y = top + (bottom - top) * v;
      for (let c = 0; c <= cols; c++) {
        const a = THREE.MathUtils.degToRad(70 + (220 * c) / cols);
        const d = new THREE.Vector3(Math.sin(a), 0, Math.cos(a));
        const r0 = radius[c];
        const flare = 1 + 0.25 * v * v;
        p.push(this.centre.x + d.x * r0 * flare, y, this.centre.z + d.z * r0 * flare * 0.95);
        uv.push(c / cols * 4, v * 3);
      }
    }
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const a = r * (cols + 1) + c, b = a + cols + 1;
        idx.push(a, b, a + 1, a + 1, b, b + 1);
      }
    }
    geo.setAttribute('position', new THREE.Float32BufferAttribute(p, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    return new THREE.Mesh(geo, mat);
  }

  makeBrows(fem) {
    const mat = new THREE.MeshStandardMaterial({ color: fem ? '#3b2619' : '#1e1510', roughness: 0.9 });
    const make = (eye, sign) => {
      const pts = [];
      for (let k = 0; k <= 8; k++) {
        const s = k / 8; // 0 = inner end, 1 = outer end
        const x = eye.x + sign * (-0.13 + 0.36 * s);
        const arch = (fem ? 0.07 : 0.035) * Math.sin(Math.PI * Math.min(1, s * 1.25));
        const y = eye.y + 0.22 + arch - (fem ? 0.03 : 0.0) * s;
        const dir = new THREE.Vector3(x - this.centre.x, y - this.centre.y, 1.2).normalize();
        const r = this.surface(dir) || 1.2;
        pts.push(this.centre.clone().add(dir.multiplyScalar(r + 0.012)));
      }
      const geo = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 24, fem ? 0.016 : 0.028, 6, false);
      const mesh = new THREE.Mesh(geo, mat);
      return { mesh };
    };
    const p = this.avatar.pivot;
    p.updateMatrixWorld(true);
    const inv = p.matrixWorld.clone().invert();
    const eyeL = this.avatar.eyeL.getWorldPosition(new THREE.Vector3()).applyMatrix4(inv);
    const eyeR = this.avatar.eyeR.getWorldPosition(new THREE.Vector3()).applyMatrix4(inv);
    // eyeL is on the model's right side of the screen (x < 0 here): outer end points to -x.
    return { L: make(eyeL, -1), R: make(eyeR, 1) };
  }

  // Neck, shoulders and upper body (turned profiles), in the scene rather than on the head, so
  // the head turns on the body as a real head does; the body follows a fraction of the motion.
  makeBody(fem) {
    const scene = this.avatar.scene;
    if (this.body) {
      scene.remove(this.body);
      this.body.traverse((o) => o.geometry && o.geometry.dispose());
    }
    this.body = new THREE.Group();
    const lathe = (pts, mat, depth) => {
      const g = new THREE.LatheGeometry(pts.map(([r, y]) => new THREE.Vector2(r, y)), 64);
      const m = new THREE.Mesh(g, mat);
      m.scale.z = depth;
      return m;
    };
    const skin = new THREE.MeshStandardMaterial({ color: this.head.material.color.clone().multiplyScalar(0.92), roughness: 0.7 });
    const cloth = new THREE.MeshStandardMaterial({ color: fem ? '#8c2f4a' : '#2f5d62', roughness: 0.85 });
    const neck = lathe([[0.001, -0.55], [0.36, -0.55], [0.37, -1.0], [0.4, -1.45], [0.001, -1.45]], skin, 0.85);
    neck.position.z = -0.15;
    // Shoulder line: collar, sloping shoulders, arms' tops, chest down out of frame.
    const torso = lathe([[0.001, -1.3], [0.46, -1.3], [0.5, -1.42], [0.9, -1.62], [1.45, -1.82],
      [fem ? 1.62 : 1.8, -2.1], [fem ? 1.7 : 1.9, -2.6], [fem ? 1.68 : 1.88, -4.0], [0.001, -4.0]], cloth, 0.55);
    torso.position.z = -0.2;
    // Shirt collar: a soft ring round the base of the neck, a shade darker than the shirt.
    const collar = new THREE.Mesh(new THREE.TorusGeometry(0.47, 0.07, 12, 48),
      new THREE.MeshStandardMaterial({ color: cloth.color.clone().multiplyScalar(0.75), roughness: 0.9 }));
    collar.rotation.x = Math.PI / 2 - 0.25;
    collar.scale.set(1, 0.85, 1);
    collar.position.set(0, -1.34, -0.12);
    this.body.add(neck, torso, collar);
    scene.add(this.body);
    // Frame head and shoulders, like a call.
    const cam = this.avatar.camera;
    cam.position.set(0, -0.5, 8.4);
    cam.lookAt(0, -0.75, 0);
  }

  // Eyebrows follow the brow expression channels.
  apply(v) {
    if (this.body) {
      const p = this.avatar.pivot;
      this.body.position.set(p.position.x * 0.9, p.position.y * 0.9, p.position.z * 0.9);
      this.body.rotation.set(0, p.rotation.y * 0.25, p.rotation.z * 0.15);
    }
    if (!this.brows) return;
    const up = 0.09 * v[BROW.inner];
    this.brows.L.mesh.position.y = up + 0.07 * v[BROW.outL] - 0.06 * v[BROW.downL];
    this.brows.R.mesh.position.y = up + 0.07 * v[BROW.outR] - 0.06 * v[BROW.downR];
  }
}
