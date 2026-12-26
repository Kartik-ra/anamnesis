// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// The realistic live face: three small networks that we train to copy LivePortrait (kaggle/realtime).
//   motion_fast   sender: a camera picture -> 69 motion numbers. The receiver runs it once, on the key photo.
//   face_photo    receiver, once per key photo: what the face looks like
//   face_draw     receiver, every picture: the photo's face with the new motion
// Without the network files, or without WebGPU, the call uses the bent photo (photoRenderer.js) instead.

import { asset } from '../base.js';
import { ort, inTurn, fileExists } from './ort.js';
import { facePoints } from '../codec/faceProfile.js';

const FILES = { reader: 'motion_fast', encoder: 'face_photo', drawer: 'face_draw', stitch: 'stitching' };
const S = 512, R = 256, EDGE = 40; // drawn square, square that is read, soft border in pixels
export const TOO_SLOW_MS = 250;

const canvas = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });

export class FaceNet {
  // canRead: this device can send the 69 numbers. ready: it can also draw the face fast enough.
  // Resolves to ready.
  load() {
    this.loading ||= this.open().catch((e) => { console.warn('realistic face not available', e); return false; });
    return this.loading;
  }

  async open() {
    if (!navigator.gpu) return false;
    const url = (n) => asset(`models/${n}.onnx`);
    for (const n of Object.values(FILES)) if (!(await fileExists(url(n)))) return false;
    const gpu = { executionProviders: ['webgpu'] };
    const make = (n, o) => inTurn(() => ort.InferenceSession.create(url(n), o));
    this.reader = await make(FILES.reader, gpu);
    const blank = canvas(S, S), all = { x: 0, y: 0, side: S };
    this.small = canvas(R, R).getContext('2d', { willReadFrequently: true });
    await this.read(blank, all);
    this.canRead = true;
    this.encoder = await make(FILES.encoder, { ...gpu, preferredOutputLocation: 'gpu-buffer' });
    this.drawer = await make(FILES.drawer, gpu);
    this.stitch = await make(FILES.stitch, { executionProviders: ['wasm'] });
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
    let good = 0;
    for (let i = 0; i < 30 && good < 3; i++) { await this.draw(this.v0); good += this.drawMs < TOO_SLOW_MS; }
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
  async draw(v) {
    if (this.busy || !this.photo) return false;
    this.busy = true;
    const t0 = performance.now();
    try {
      const kd = facePoints(v, this.kp), both = new Float32Array(126);
      both.set(this.ks);
      both.set(kd, 63);
      const frame = await inTurn(async () => {
        // LivePortrait's own small network: keeps neck and shoulders attached.
        const d = (await this.stitch.run({ [this.stitch.inputNames[0]]: new ort.Tensor('float32', both, [1, 126]) }))[this.stitch.outputNames[0]].data;
        for (let i = 0; i < 63; i++) kd[i] += d[i] + (i % 3 < 2 ? d[63 + (i % 3)] : 0);
        const t = (x) => new ort.Tensor('float32', x, [1, 21, 3]);
        return this.photo && (await this.drawer.run({ ...this.photo, ks: t(this.ks), kd: t(kd) })).frame.data;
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
