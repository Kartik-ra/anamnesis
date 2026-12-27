// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Receiver renderer for the "photo" profile: a face *sampler*.
//
// It holds real pictures of the caller (sample 0 = the whole first frame; later samples =
// face patches for new expressions). Every frame it picks the sample nearest to the received
// expression and bends it with a triangle mesh (image morphing) to the exact received shape.
// Because each sample is bent from its own true shape, a received expression that matches a
// sample shows the caller's real pixels. Switching samples is a short crossfade.

import * as THREE from 'three';
import { nearestSample } from '../codec/samples.js';
import { C as FACE_C, cropTransform } from '../net/faceVideo.js';

const FADE_MS = 160;
const SWITCH_RATIO = 0.82; // hysteresis: only switch to a clearly better sample

function mouthTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 32;
  const g = c.getContext('2d');
  const grad = g.createLinearGradient(0, 0, 0, 32);
  grad.addColorStop(0, '#1b0b0b');
  grad.addColorStop(1, '#2c1212');
  g.fillStyle = grad;
  g.fillRect(0, 0, 32, 32);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export class PhotoRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#05070c');
    this.camera = new THREE.OrthographicCamera(0, 1, 0, 1, -10, 10);
    this.model = null;
    this.samples = [];
    this.cur = -1;
    this.prev = -1;
    this.fadeStart = 0;
    this.mouthTex = mouthTexture();
  }

  // A full-frame picture layer.
  quad(image, order) {
    const W = this.model.width, H = this.model.height;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0, 0, W, 0, 0, W, H, 0, 0, H, 0]), 3));
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]), 2));
    g.setIndex([0, 1, 2, 0, 2, 3]);
    const tex = new THREE.CanvasTexture(image);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.minFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide }));
    m.renderOrder = order;
    m.frustumCulled = false;
    this.scene.add(m);
    return m;
  }

  // Paint a newly seen piece of the room (a full-frame canvas, transparent elsewhere) into the background.
  paintBackground(piece) {
    if (!this.bgMesh) return;
    const tex = this.bgMesh.material.map;
    tex.image.getContext('2d').drawImage(piece, 0, 0, tex.image.width, tex.image.height);
    tex.needsUpdate = true;
  }

  clear() {
    for (const q of [this.bgMesh, this.bodyMesh]) {
      if (!q) continue;
      this.scene.remove(q);
      q.geometry.dispose();
      q.material.map.dispose();
      q.material.dispose();
    }
    this.bgMesh = this.bodyMesh = null;
    for (const s of this.samples) {
      this.scene.remove(s.mesh, s.hole);
      s.mesh.geometry.dispose();
      s.hole.geometry.dispose();
      s.mesh.material.map.dispose();
      s.mesh.material.dispose();
      s.hole.material.dispose();
    }
    if (this.mouth) this.scene.remove(this.mouth);
    this.samples = [];
    this.cur = this.prev = -1;
  }

  // model: PhotoModel of the first frame. The first sample must be added with addSample().
  // background, body: canvases from compose.js (clean background; shoulders with head faded).
  setModel(model, background, body) {
    this.clear();
    this.model = model;
    this.buf = new Float32Array(model.nV * 2);
    // Head meshes use only face and hair/neck vertices, never the frame border.
    const t = model.triangles, keep = [];
    for (let i = 0; i < t.length; i += 3) {
      if (model.kind[t[i]] === 3 || model.kind[t[i + 1]] === 3 || model.kind[t[i + 2]] === 3) continue;
      keep.push(t[i], t[i + 1], t[i + 2]);
    }
    this.headIndex = new THREE.BufferAttribute(Uint32Array.from(keep), 1);
    this.holeIndex = new THREE.BufferAttribute(model.holeTriangles, 1);
    // Soft edge: face fully opaque, fading to nothing at the outer hair/neck ring.
    const col = new Float32Array(model.nV * 4).fill(1);
    for (let j = 0; j < model.nV; j++) col[j * 4 + 3] = [1, 0.9, 0, 0][model.kind[j]];
    this.vertexAlpha = new THREE.BufferAttribute(col, 4);
    this.bgMesh = this.quad(background, 0);
    this.bodyMesh = this.quad(body, 1);
    // Fallback mouth interior (dark), used only if no sample has the mouth that open.
    const ring = model.mouthRing;
    const mg = new THREE.BufferGeometry();
    this.mouthPos = new THREE.BufferAttribute(new Float32Array((ring.length + 1) * 3), 3);
    this.mouthPos.setUsage(THREE.DynamicDrawUsage);
    const uv = new Float32Array((ring.length + 1) * 2).fill(0.5);
    const idx = [];
    for (let k = 0; k < ring.length; k++) idx.push(ring.length, k, (k + 1) % ring.length);
    mg.setAttribute('position', this.mouthPos);
    mg.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    mg.setIndex(idx);
    // transparent: otherwise three.js draws it before the background, which then covers it.
    this.mouth = new THREE.Mesh(mg, new THREE.MeshBasicMaterial({ map: this.mouthTex, transparent: true, side: THREE.DoubleSide, depthTest: false, depthWrite: false }));
    this.mouth.renderOrder = 2;
    this.mouth.frustumCulled = false;
    this.scene.add(this.mouth);
    this.resize();
  }

  // sample: { values, field, src (vertex positions in its picture, px), image (canvas or bitmap) }
  addSample(sample) {
    const m = this.model;
    const geo = new THREE.BufferGeometry();
    const pos = new THREE.BufferAttribute(new Float32Array(m.nV * 3), 3);
    pos.setUsage(THREE.DynamicDrawUsage);
    const uv = new Float32Array(m.nV * 2);
    for (let j = 0; j < m.nV; j++) {
      uv[j * 2] = sample.src[j * 2] / m.width;
      uv[j * 2 + 1] = 1 - sample.src[j * 2 + 1] / m.height;
    }
    const uvAttr = new THREE.BufferAttribute(uv, 2);
    geo.setAttribute('position', pos);
    geo.setAttribute('uv', uvAttr);
    geo.setAttribute('color', this.vertexAlpha);
    geo.setIndex(this.headIndex);
    const hgeo = new THREE.BufferGeometry();
    hgeo.setAttribute('position', pos);
    hgeo.setAttribute('uv', uvAttr);
    hgeo.setAttribute('color', this.vertexAlpha);
    hgeo.setIndex(this.holeIndex);
    const tex = new THREE.CanvasTexture(sample.image);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.minFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    const mat = () => new THREE.MeshBasicMaterial({ map: tex, vertexColors: true, side: THREE.DoubleSide, transparent: true, depthTest: false, depthWrite: false });
    const s = {
      ...sample,
      pos,
      open: m.mouthOpen(sample.values),
      mesh: new THREE.Mesh(geo, mat()),
      hole: new THREE.Mesh(hgeo, mat()),
    };
    s.mesh.frustumCulled = s.hole.frustumCulled = false;
    s.mesh.visible = s.hole.visible = false;
    this.scene.add(s.mesh, s.hole);
    this.samples.push(s);
    if (this.cur < 0) this.cur = 0;
    return this.samples.length - 1;
  }

  resize() {
    const w = this.canvas.clientWidth || 320;
    const h = this.canvas.clientHeight || 240;
    // Only when it changed: a new drawing surface makes the page wait for the graphics chip.
    if (w !== this.w || h !== this.h) this.renderer.setSize((this.w = w), (this.h = h), false);
    if (!this.model) return;
    // "Cover" framing of the camera picture, like the original video.
    const W = this.model.width, H = this.model.height;
    const aspect = w / h;
    let vw = W, vh = W / aspect;
    if (this.whole && H > W && aspect > W / H) { vh = H; vw = H * aspect; } // an upright picture is shown whole
    else if (vh > H) { vh = H; vw = H * aspect; }
    const cx = W / 2, cy = H / 2;
    Object.assign(this.camera, { left: cx - vw / 2, right: cx + vw / 2, top: cy - vh / 2, bottom: cy + vh / 2 });
    this.camera.updateProjectionMatrix();
  }

  place(s, values) {
    const m = this.model;
    const p2 = m.pose(values, this.buf, s.field ? s : null);
    const a = s.pos.array;
    for (let j = 0; j < m.nV; j++) {
      a[j * 3] = p2[j * 2];
      a[j * 3 + 1] = p2[j * 2 + 1];
    }
    s.pos.needsUpdate = true;
    return p2;
  }

  apply(values, now = performance.now()) {
    if (!this.model || !values || this.cur < 0) return;
    // Pick the nearest real sample (with hysteresis), crossfading on a change.
    const { index, dist } = nearestSample(this.samples, values);
    if (index !== this.cur && index >= 0) {
      const curDist = nearestSample([this.samples[this.cur]], values).dist;
      if (dist < SWITCH_RATIO * curDist) {
        this.prev = this.cur;
        this.cur = index;
        this.fadeStart = now;
      }
    }
    const fade = Math.min(1, (now - this.fadeStart) / FADE_MS);
    if (fade >= 1) this.prev = -1;
    for (const s of this.samples) s.mesh.visible = s.hole.visible = false;

    const openT = this.model.mouthOpen(values);
    const holeAlpha = (s) => (openT < 0.03 ? 1 : Math.max(0, Math.min(1, (s.open - 0.02) / (0.8 * openT))));
    // Shoulders follow the head gently.
    if (this.bodyMesh) this.bodyMesh.position.set(0.6 * values[0] * this.model.iod, 0.6 * values[1] * this.model.iod, 0);
    let order = 3;
    for (const k of [this.prev, this.cur]) {
      if (k < 0) continue;
      const s = this.samples[k];
      const p2 = this.place(s, values);
      const alpha = k === this.cur && this.prev >= 0 ? fade : 1;
      s.mesh.material.opacity = alpha;
      s.hole.material.opacity = alpha * holeAlpha(s);
      s.mesh.visible = s.hole.visible = true;
      s.mesh.renderOrder = order++;
      s.hole.renderOrder = order++;
      if (k === this.cur) this.updateMouth(p2);
    }
  }

  updateMouth(p2) {
    const ring = this.model.mouthRing;
    const mp = this.mouthPos.array;
    let cx = 0, cy = 0;
    ring.forEach((j, k) => {
      mp[k * 3] = p2[j * 2];
      mp[k * 3 + 1] = p2[j * 2 + 1];
      cx += p2[j * 2] / ring.length;
      cy += p2[j * 2 + 1] / ring.length;
    });
    mp[ring.length * 3] = cx;
    mp[ring.length * 3 + 1] = cy;
    this.mouthPos.needsUpdate = true;
  }

  // Enhancement layer: the real face video, drawn on the same moving face mesh as the
  // stand-in. Each decoded picture is pinned to the mesh in the shape it was taken with; the
  // mesh then follows the motion stream, so between pictures the real face keeps moving
  // (mouth, eyes, head), as in keyframe animation. A new picture replaces it seamlessly.
  setFaceVideo(canvas) {
    this.faceTex = new THREE.CanvasTexture(canvas);
    this.faceTex.colorSpace = THREE.SRGBColorSpace;
    this.faceTex.minFilter = THREE.LinearFilter;
    this.faceTex.generateMipmaps = false;
    const m = document.createElement('canvas');
    m.width = m.height = 128;
    const mg = m.getContext('2d');
    mg.fillStyle = '#000';
    mg.fillRect(0, 0, 128, 128);
    mg.translate(64, 60);
    mg.scale(1, 1.22);
    const grad = mg.createRadialGradient(0, 0, 33, 0, 0, 47); // narrow, soft edge
    grad.addColorStop(0, '#fff');
    grad.addColorStop(1, '#000');
    mg.fillStyle = grad;
    mg.beginPath();
    mg.arc(0, 0, 60, 0, 7);
    mg.fill();
    this.faceAlpha = new THREE.CanvasTexture(m);
    this.faceAlpha.wrapS = this.faceAlpha.wrapT = THREE.ClampToEdgeWrapping;
  }

  buildFaceMesh() {
    if (this.faceMesh) {
      this.scene.remove(this.faceMesh);
      this.faceMesh.geometry.dispose();
    }
    const m = this.model;
    const g = new THREE.BufferGeometry();
    this.facePos = new THREE.BufferAttribute(new Float32Array(m.nV * 3), 3);
    this.facePos.setUsage(THREE.DynamicDrawUsage);
    this.faceUv = new THREE.BufferAttribute(new Float32Array(m.nV * 2).fill(-1), 2);
    this.faceUv.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('position', this.facePos);
    g.setAttribute('uv', this.faceUv);
    g.setAttribute('color', this.vertexAlpha);
    // Whole face including the mouth opening: the video has the real teeth and tongue.
    g.setIndex([...this.headIndex.array, ...this.holeIndex.array]);
    this.faceMesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({
      map: this.faceTex, alphaMap: this.faceAlpha, vertexColors: true, transparent: true,
      depthTest: false, depthWrite: false, side: THREE.DoubleSide,
    }));
    this.faceMesh.renderOrder = 50;
    this.faceMesh.frustumCulled = false;
    this.faceMesh.visible = false;
    this.scene.add(this.faceMesh);
    this.faceModel = m;
    this.faceBufA = new Float32Array(m.nV * 2);
    this.faceBufB = new Float32Array(m.nV * 2);
    this.faceReady = false;
  }

  // shown: the motion stream's current values. frame: { q (window bytes it was cut with),
  // values (face shape when it was taken, or null) } when a new picture arrived.
  updateFaceVideo(shown, staleMs, frame) {
    if (!this.faceTex || !this.model || !shown) return;
    if (this.faceModel !== this.model) this.buildFaceMesh();
    const m = this.model;
    if (frame) {
      // Pin the picture to the mesh: where each vertex was in the frame, mapped into the window.
      const src = m.pose(frame.values || shown, this.faceBufA, null);
      const t = cropTransform(m, frame.q);
      const det = t.a * t.d - t.b * t.c;
      const uv = this.faceUv.array;
      for (let j = 0; j < m.nV; j++) {
        const x = src[j * 2] - t.e, y = src[j * 2 + 1] - t.f;
        const u = (t.d * x - t.c * y) / det, v = (-t.b * x + t.a * y) / det;
        uv[j * 2] = u / FACE_C;
        uv[j * 2 + 1] = 1 - v / FACE_C;
      }
      this.faceUv.needsUpdate = true;
      this.faceTex.needsUpdate = true;
      this.faceReady = true;
      this.faceCap = Float32Array.from(frame.values || shown);
    }
    if (!this.faceReady) return;
    // Head pose follows fully; the face's own shape may only bend the picture a little
    // (a quarter eye-distance per point), so a bad track (a hand over the face) never smears it.
    const v = this.faceMix || (this.faceMix = new Float32Array(shown.length));
    for (let i = 0; i < shown.length; i++) {
      v[i] = i < 6 ? shown[i] : this.faceCap[i] + Math.max(-0.25, Math.min(0.25, shown[i] - this.faceCap[i]));
    }
    const cur = m.pose(v, this.faceBufB, null);
    const a = this.facePos.array;
    for (let j = 0; j < m.nV; j++) {
      a[j * 3] = cur[j * 2];
      a[j * 3 + 1] = cur[j * 2 + 1];
    }
    this.facePos.needsUpdate = true;
    // Only a real stall (heavy loss) hands over to the stand-in layer underneath.
    const alpha = staleMs < 1500 ? 1 : Math.max(0, 1 - (staleMs - 1500) / 600);
    this.faceMesh.material.opacity = alpha;
    this.faceMesh.visible = alpha > 0;
  }

  render() {
    this.renderer.render(this.scene, this.camera);
  }
}
