// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// The page's side of the realistic face. The networks (faceEngine.js) run in a thread of their own: loading them takes
// seconds, and on the page's thread a phone did not answer to touch for that long (measured: 6.8 s).
import { asset } from '../base.js';
import { fileExists, openLocked, LOCKED } from './faceFiles.js';
import { siteKey } from './locked.js';

const S = 512, R = 256; // drawn square, square that is read
export const TOO_SLOW_MS = 250;

const canvas = (n) => Object.assign(document.createElement('canvas'), { width: n, height: n }).getContext('2d');

// 'open': the networks can be used here. 'locked': only encrypted, and this copy cannot open them. 'none': not there.
export async function faceNetState() {
  if (await fileExists(asset('models/stitching.onnx'))) return 'open';
  if (!(await fileExists(asset('models/stitching.onnx' + LOCKED)))) return 'none';
  const key = await siteKey();
  return key && (await openLocked('stitching', key).then(() => true, () => false)) ? 'open' : 'locked';
}

class Thread {
  constructor() {
    this.waiting = new Map();
    this.n = 0;
    this.worker = new Worker(new URL('./faceNetWorker.js', import.meta.url), { type: 'module' });
    this.worker.onmessage = ({ data: m }) => {
      if (m.canRead) return this.onRead?.();
      const w = this.waiting.get(m.id);
      this.waiting.delete(m.id);
      if (m.error) w?.reject(new Error(m.error)); else w?.resolve(m.out);
    };
    this.worker.onerror = (e) => {
      this.dead = new Error('face networks: ' + (e.message || 'thread stopped'));
      for (const w of this.waiting.values()) w.reject(this.dead);
      this.waiting.clear();
    };
  }
  ask(m, move = []) {
    if (this.dead) return Promise.reject(this.dead);
    return new Promise((resolve, reject) => { this.waiting.set(++this.n, { resolve, reject }); this.worker.postMessage({ ...m, id: this.n }, move); });
  }
}

let twins = 0;
export class FaceNet {
  // wantDetail: use the experimental networks with the detail code.
  constructor({ wantDetail = false } = {}) { Object.assign(this, { wantDetail, who: 0, grab: canvas(R), out: canvas(S) }); }

  // canRead: this device can send the 69 numbers. ready: it can also draw the face fast enough. failed: neither will come.
  // Resolves to ready.
  load() {
    this.loading ||= this.open().catch((e) => { console.warn('realistic face not available', e); return false; }).then((ok) => { this.failed = !this.canRead; return (this.ready = ok); });
    return this.loading;
  }
  async open() {
    this.thread = new Thread();
    this.thread.onRead = () => { this.canRead = true; };
    const { ready, detailed } = await this.thread.ask({ op: 'load', wantDetail: this.wantDetail });
    this.detailed = detailed;
    this.canDetail = detailed && !!this.hasOwn;
    return ready;
  }

  // A second drawer with a photo of its own, on the same loaded networks. It draws one picture now and then,
  // so it also works on a device that is too slow to draw a whole call.
  twin() {
    const t = Object.create(this);
    Object.assign(t, { who: ++twins, busy: false, ready: false, out: canvas(S) });
    t.load = async () => {
      await this.load();
      return (t.ready = !!this.thread && !this.thread.dead && (await this.thread.ask({ op: 'twin', who: t.who }).catch(() => false)));
    };
    return t;
  }

  // A copy of that square, taken at once: the caller may reuse the source.
  cut(source, box, n) {
    const g = n === R ? this.grab : (this.wide ||= canvas(S));
    const W = source.width, H = source.height, k = n / box.side;
    // A square that reaches over the edge is filled up with the stretched picture, not with what was there before.
    if (box.x < 0 || box.y < 0 || box.x + box.side > W || box.y + box.side > H) g.drawImage(source, 0, 0, n, n);
    g.drawImage(source, -box.x * k, -box.y * k, W * k, H * k);
    return createImageBitmap(g.canvas);
  }

  async read(source, box) {
    const small = await this.cut(source, box, R);
    return this.thread.ask({ op: 'read', small }, [small]);
  }
  async both(source, box) { const p = await Promise.all([this.cut(source, box, R), this.cut(source, box, S)]); return { small: p[0], big: p[1] }; }
  async setPhoto(source, box) {
    const p = await this.both(source, box);
    await this.thread.ask({ op: 'photo', who: this.who, ...p }, [p.small, p.big]);
  }

  // This device's own key photo, as the other side has it: the detail code is written relative to it.
  async setOwn(source, box) {
    if (!this.detailed) return;
    this.canDetail = false;
    const p = await this.both(source, box);
    await this.thread.ask({ op: 'own', ...p }, [p.small, p.big]);
    this.canDetail = this.hasOwn = true;
  }
  look(source, box) { return this.cut(source, box, S); }
  async detail(picture, v) {
    const big = await picture;
    return this.thread.ask({ op: 'detail', big, v }, [big]);
  }

  // Draws the photo's face with this motion into this.out. Resolves to false if a picture is still being drawn.
  // detail: the two bytes that came with it, or null.
  async draw(v, detail = null) {
    if (this.busy || !this.thread) return false;
    this.busy = true;
    const t0 = performance.now();
    try {
      const image = await this.thread.ask({ op: 'draw', who: this.who, v, detail });
      if (!image) return false;
      this.out.clearRect(0, 0, S, S);
      this.out.drawImage(image, 0, 0);
      image.close();
      this.drawMs = performance.now() - t0;
      return true;
    } finally {
      this.busy = false;
    }
  }

  // Lets go of the photo.
  free() { this.thread?.ask({ op: 'free', who: this.who }).catch(() => {}); }
}
