// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// The realistic live face: small networks trained by us (kaggle/realtime).
//   motion_fast   sender: a camera picture -> 69 motion numbers. The receiver runs it once, on the key photo.
//   detail_photo  receiver, once per key photo: what the face looks like
//   detail_draw   receiver, every picture: the photo's face with the new motion and the detail code
//   detail_write  sender, five times a second: two bytes about teeth, creases and light
// The detail networks are an experiment, on with call.html?detail: closer to the camera on studio video, but softer than
// face_photo and face_draw on our own webcam clip (results/training/live_face_webcam.json). So those two are the normal choice.
// Without the network files or the key that opens them (locked.js), or without WebGPU, the call uses the bent photo (photoRenderer.js) instead.

import { asset } from '../base.js';
import { ort, inTurn, fileExists } from './ort.js';
import { siteKey, unlock } from './locked.js';
import { facePoints, packDetail, unpackDetail } from '../codec/faceProfile.js';

const FIRST = { reader: 'motion_fast', encoder: 'face_photo', drawer: 'face_draw', stitch: 'stitching' };
const BEST = { ...FIRST, encoder: 'detail_photo', drawer: 'detail_draw', writer: 'detail_write' };
const LOCKED = '.locked'; // published encrypted: locked.js
const S = 512, R = 256, EDGE = 40; // drawn square, square that is read, soft border in pixels
export const TOO_SLOW_MS = 250;

const canvas = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });

async function openLocked(name, key) {
  const r = await fetch(asset(`models/${name}.onnx${LOCKED}`));
  if (!r.ok) throw new Error('network file missing');
  return unlock(new Uint8Array(await r.arrayBuffer()), name, key);
}

// 'open': the networks can be used here. 'locked': only encrypted, and this copy cannot open them. 'none': not there.
export async function faceNetState() {
  if (await fileExists(asset('models/stitching.onnx'))) return 'open';
  if (!(await fileExists(asset('models/stitching.onnx' + LOCKED)))) return 'none';
  const key = await siteKey();
  return key && (await openLocked('stitching', key).then(() => true, () => false)) ? 'open' : 'locked';
}

export class FaceNet {
  // wantDetail: use the experimental networks with the detail code.
  constructor({ wantDetail = false } = {}) { this.wantDetail = wantDetail; }

  // canRead: this device can send the 69 numbers. ready: it can also draw the face fast enough.
  // Resolves to ready.
  load() {
    this.loading ||= this.open().catch((e) => { console.warn('realistic face not available', e); return false; });
    return this.loading;
  }

  async open() {
    if (!navigator.gpu) return false;
    const url = (n) => asset(`models/${n}.onnx`);
    const there = async (set, end = '') => (await Promise.all(Object.values(set).map((n) => fileExists(url(n) + end)))).every(Boolean);
    let FILES = this.wantDetail && (await there(BEST)) ? BEST : (await there(FIRST)) ? FIRST : null;
    const key = FILES ? null : await siteKey();
    if (!FILES && !(key && (await there(FIRST, LOCKED)))) return false;
    FILES ||= FIRST;
    this.detailed = FILES === BEST;
    const gpu = { executionProviders: ['webgpu'] };
    const file = async (n) => (key ? openLocked(n, key) : url(n));
    const make = async (n, o) => { const f = await file(n); return inTurn(() => ort.InferenceSession.create(f, o)); };
    this.reader = await make(FILES.reader, gpu);
    const blank = canvas(S, S), all = { x: 0, y: 0, side: S };
    this.small = canvas(R, R).getContext('2d', { willReadFrequently: true });
    await this.read(blank, all);
    this.canRead = true;
    this.encoder = await make(FILES.encoder, { ...gpu, preferredOutputLocation: 'gpu-buffer' });
    this.drawer = await make(FILES.drawer, gpu);
    this.stitch = await make(FILES.stitch, { executionProviders: ['wasm'] });
    if (this.detailed) {
      this.writer = await make(FILES.writer, gpu);
      this.view = canvas(S, S).getContext('2d', { willReadFrequently: true });
      this.canDetail = !!this.own;
    }
    this.big = canvas(S, S).getContext('2d', { willReadFrequently: true });
    this.out = canvas(S, S).getContext('2d');
    this.image = this.out.createImageData(S, S);
    // The square melts into the photo around it.
    this.alpha = new Uint8ClampedArray(S * S);
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const d = Math.min(x, y, S - 1 - x, S - 1 - y) / EDGE;
      this.alpha[y * S + x] = 255 * (d >= 1 ? 1 : d * d * (3 - 2 * d));
    }
    // The graphics chip starts slowly and needs up to 20 pictures to reach its speed (770 ms, then 110 ms, measured).
    await this.setPhoto(blank, all);
    // A start that was too slow, because the device was busy, gets a second try a little later.
    let good = 0;
    for (let round = 0; round < 2 && good < 3; round++) {
      if (round) await new Promise((r) => setTimeout(r, 6000));
      for (let i = 0; i < 30 && good < 3; i++) { await this.draw(this.v0); good += this.drawMs < TOO_SLOW_MS; }
    }
    this.free();
    this.ready = good >= 3;
    return this.ready;
  }

  // A second drawer with a photo of its own, on the same loaded networks. It draws one picture now and then,
  // so it also works on a device that is too slow to draw a whole call.
  twin() {
    const t = Object.create(this);
    Object.assign(t, { photo: null, buf: null, busy: false });
    t.load = async () => {
      await this.load();
      if (!this.alpha) return false; // the networks are not there
      t.out = canvas(S, S).getContext('2d');
      t.image = t.out.createImageData(S, S);
      return (t.ready = true);
    };
    return t;
  }

  pixels(ctx, source, box, n) {
    ctx.drawImage(source, box.x, box.y, box.side, box.side, 0, 0, n, n);
    const px = ctx.getImageData(0, 0, n, n).data, k = n * n, x = new Float32Array(3 * k);
    for (let i = 0; i < k; i++) {
      x[i] = px[i * 4] / 255;
      x[k + i] = px[i * 4 + 1] / 255;
      x[2 * k + i] = px[i * 4 + 2] / 255;
    }
    return new ort.Tensor('float32', x, [1, 3, n, n]);
  }

  // The picture is copied before anything waits, so the caller may reuse the source at once.
  async read(source, box) {
    const img = this.pixels(this.small, source, box, R);
    const r = await inTurn(() => this.reader.run({ img }));
    return { v: r.motion.data, kp: r.kp.data };
  }

  // This device's own key photo, as the other side has it: the detail code is written relative to it.
  async setOwn(source, box) {
    this.canDetail = false;
    const { v, kp } = await this.read(source, box);
    this.own = { photo: this.pixels(canvas(S, S).getContext('2d'), source, box, S), kp, ks: facePoints(v, kp) };
    this.canDetail = !!this.writer;
  }

  // A copy of the camera's face, taken at once: the camera moves on while the networks work.
  look(source, box) { return this.pixels(this.view, source, box, S); }

  // The two bytes for this camera picture and its motion numbers.
  async detail(camera, v) {
    const { photo, kp, ks } = this.own, t0 = performance.now();
    const code = await inTurn(async () => {
      const t = (x) => new ort.Tensor('float32', x, [1, 21, 3]);
      return (await this.writer.run({ camera, photo, ks: t(ks), kd: t(await this.keepAttached(ks, facePoints(v, kp))) })).code.data;
    });
    this.writeMs = performance.now() - t0;
    return packDetail(code);
  }

  // LivePortrait's own small network: keeps neck and shoulders attached. Changes kd.
  async keepAttached(ks, kd) {
    const both = new Float32Array(126);
    both.set(ks);
    both.set(kd, 63);
    const d = (await this.stitch.run({ [this.stitch.inputNames[0]]: new ort.Tensor('float32', both, [1, 126]) }))[this.stitch.outputNames[0]].data;
    for (let i = 0; i < 63; i++) kd[i] += d[i] + (i % 3 < 2 ? d[63 + (i % 3)] : 0);
    return kd;
  }

  async setPhoto(source, box) {
    const { v, kp } = await this.read(source, box);
    const cpu = this.pixels(this.big, source, box, S);
    await inTurn(async () => {
      const dev = await ort.env.webgpu.device;
      this.free();
      // Everything about the photo stays on the graphics chip; only 126 numbers go there per picture.
      this.buf = dev.createBuffer({ size: cpu.data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      dev.queue.writeBuffer(this.buf, 0, cpu.data);
      const photo = ort.Tensor.fromGpuBuffer(this.buf, { dataType: 'float32', dims: [1, 3, S, S] });
      const { f1, f2, f3 } = await this.encoder.run({ photo });
      this.photo = { photo, f1, f2, f3 };
    });
    this.v0 = v;
    this.kp = kp;
    this.ks = facePoints(v, kp);
  }

  // Draws the photo's face with this motion into this.out. Resolves to false if a picture is still being drawn.
  // detail: the two bytes that came with it, or null.
  async draw(v, detail = null) {
    if (this.busy || !this.photo) return false;
    this.busy = true;
    const t0 = performance.now();
    try {
      const more = this.detailed && {
        code: new ort.Tensor('float32', detail ? unpackDetail(detail) : new Float32Array(15), [1, 15]),
        have: new ort.Tensor('float32', new Float32Array([detail ? 1 : 0, 0, 0]), [1, 3]),
      };
      const frame = await inTurn(async () => {
        const kd = await this.keepAttached(this.ks, facePoints(v, this.kp));
        const t = (x) => new ort.Tensor('float32', x, [1, 21, 3]);
        return this.photo && (await this.drawer.run({ ...this.photo, ks: t(this.ks), kd: t(kd), ...more })).frame.data;
      });
      if (!frame) return false;
      const px = this.image.data, k = S * S;
      for (let i = 0; i < k; i++) {
        px[i * 4] = frame[i] * 255;
        px[i * 4 + 1] = frame[k + i] * 255;
        px[i * 4 + 2] = frame[2 * k + i] * 255;
        px[i * 4 + 3] = this.alpha[i];
      }
      this.out.putImageData(this.image, 0, 0);
      this.drawMs = performance.now() - t0;
      return true;
    } finally {
      this.busy = false;
    }
  }

  free() {
    if (this.photo) for (const k of ['f1', 'f2', 'f3']) this.photo[k].dispose();
    this.buf?.destroy();
    this.photo = this.buf = null;
  }
}
