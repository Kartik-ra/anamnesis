// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Slides in a call. A slide stands still, so it is sent once, and again only when it has changed.
// A small version goes first, so there is something to look at early; the sharp one replaces it.
// Slides wait behind motion and key photos: the face never stops for them.

import { Outbox, jpegSize } from './wire.js';

export const M_SLIDE = 4;
const HEAD = 7, MAX_SIDE = 1600, MAX_BYTES = 900_000;
const SMALL = { side: 480, q: 0.55 }, SHARP = { side: 1280, q: 0.85 };

// Width and height from a WebP file's own header, or null.
export function webpSize(b) {
  const tag = (o) => String.fromCharCode(...b.subarray(o, o + 4));
  if (b.length < 30 || tag(0) !== 'RIFF' || tag(8) !== 'WEBP') return null;
  if (tag(12) === 'VP8 ' && b[23] === 0x9d && b[24] === 1 && b[25] === 0x2a) return { w: (b[26] | (b[27] << 8)) & 0x3fff, h: (b[28] | (b[29] << 8)) & 0x3fff };
  if (tag(12) === 'VP8L' && b[20] === 0x2f) return { w: 1 + (b[21] | ((b[22] & 0x3f) << 8)), h: 1 + ((b[22] >> 6) | (b[23] << 2) | ((b[24] & 0x0f) << 10)) };
  if (tag(12) === 'VP8X') return { w: 1 + (b[24] | (b[25] << 8) | (b[26] << 16)), h: 1 + (b[27] | (b[28] << 8) | (b[29] << 16)) }; // with a colour profile
  return null;
}

// Slide message: kind, slide number, 0 = small or 1 = sharp, length of the picture, the picture.
export function packSlide({ id, sharp, image }) {
  const b = new Uint8Array(HEAD + image.length);
  b.set([M_SLIDE, id, sharp ? 1 : 0]);
  new DataView(b.buffer).setUint32(3, image.length, true);
  b.set(image, HEAD);
  return b;
}

export function unpackSlide(b) {
  if (b.length <= HEAD || b[0] !== M_SLIDE || b[2] > 1) return null;
  if (new DataView(b.buffer, b.byteOffset).getUint32(3, true) !== b.length - HEAD) return null;
  const image = b.slice(HEAD), webp = webpSize(image), size = webp || jpegSize(image);
  if (!size?.w || !size.h || size.w > MAX_SIDE || size.h > MAX_SIDE) return null;
  return { id: b[1], sharp: !!b[2], image, type: webp ? 'image/webp' : 'image/jpeg', ...size };
}

// How much of a slide is here already, from 0 to 1, or null when none is on its way.
export function arrived(inbox) {
  const first = inbox.parts[0];
  if (!first || first.length < HEAD || first[0] !== M_SLIDE) return null;
  return Math.min(1, inbox.size / (HEAD + new DataView(first.buffer, first.byteOffset).getUint32(3, true)));
}

// Decides when a shared window shows a new slide. It is given small grey pictures (W x H bytes).
// A change counts once the window is still again, so an animation is not sent halfway; a window that never
// stands still is sent every few seconds.
export class SlideWatch {
  static W = 160;
  static H = 90;
  constructor() { this.sent = this.last = null; this.moving = 0; }
  static differs(a, b) {
    if (!a || !b) return true;
    let n = 0;
    for (let i = 0; i < a.length; i++) if (Math.abs(a[i] - b[i]) > 24) n++;
    return n > a.length * 0.0015; // a mouse pointer is smaller than this
  }
  // True if this picture should be sent now.
  add(grey, now) {
    const still = !!this.last && !SlideWatch.differs(grey, this.last), changed = SlideWatch.differs(grey, this.sent);
    this.last = grey;
    if (!changed) { if (still) this.moving = 0; return false; }
    this.moving ||= now;
    if (!still && now - this.moving < 5000) return false;
    this.sent = grey;
    this.moving = 0;
    return true;
  }
}

const canvas = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });
async function shrunk(source, W, H, { side, q }) {
  const k = Math.min(1, side / Math.max(W, H)), c = canvas(Math.max(2, Math.round(W * k)), Math.max(2, Math.round(H * k))), g = c.getContext('2d', { alpha: false });
  g.imageSmoothingQuality = 'high';
  g.fillStyle = '#fff';
  g.fillRect(0, 0, c.width, c.height);
  g.drawImage(source, 0, 0, c.width, c.height);
  let blob = await new Promise((r) => c.toBlob(r, 'image/webp', q));
  if (blob?.type !== 'image/webp') blob = await new Promise((r) => c.toBlob(r, 'image/jpeg', q));
  return new Uint8Array(await blob.arrayBuffer());
}

// This device's side: a shared window, or pictures opened from a file.
export class SlideShare {
  // state({ on, page, pages, bytes }): after every change.
  constructor({ link, state }) {
    Object.assign(this, { link, state, outbox: new Outbox(link, 'slide'), id: 0, on: false, bytes: 0 });
  }

  async window() {
    const stream = await navigator.mediaDevices.getDisplayMedia({ video: { displaySurface: 'window', frameRate: 5 }, audio: false, selfBrowserSurface: 'exclude' });
    this.stop();
    const track = stream.getVideoTracks()[0];
    track.onended = () => this.stop();
    Object.assign(this, { on: true, track, watch: new SlideWatch(), view: canvas(2, 2), pages: null });
    this.small = canvas(SlideWatch.W, SlideWatch.H).getContext('2d', { willReadFrequently: true });
    const keep = (frame, w, h) => {
      if (this.view.width !== w || this.view.height !== h) Object.assign(this.view, { width: w, height: h });
      this.view.getContext('2d').drawImage(frame, 0, 0, w, h);
      this.fresh = true;
    };
    if (typeof MediaStreamTrackProcessor !== 'undefined') { // also works while this page is behind the slides
      const reader = new MediaStreamTrackProcessor({ track, maxBufferSize: 1 }).readable.getReader();
      (async () => {
        for (;;) {
          const { value, done } = await reader.read();
          if (done) return;
          if (this.track === track) keep(value, value.displayWidth, value.displayHeight);
          value.close();
        }
      })().catch(() => {});
    } else {
      this.video = Object.assign(document.createElement('video'), { srcObject: stream, muted: true });
      await this.video.play();
      this.grab = () => keep(this.video, this.video.videoWidth, this.video.videoHeight);
    }
    this.tellState();
  }

  async open(files) {
    const pages = [];
    for (const f of files) pages.push(await createImageBitmap(f).catch(() => { throw new Error(`${f.name} could not be opened as a picture.`); }));
    if (!pages.length) return;
    this.stop();
    Object.assign(this, { on: true, pages, page: 0 });
    await this.put(pages[0], pages[0].width, pages[0].height);
  }

  async turn(step) {
    const p = Math.max(0, Math.min(this.pages.length - 1, this.page + step));
    if (p === this.page) return;
    this.page = p;
    await this.put(this.pages[p], this.pages[p].width, this.pages[p].height);
  }

  // A new slide throws away what is left of the one before.
  async put(source, W, H) {
    const run = (this.run = (this.run || 0) + 1), id = (this.id = (this.id % 255) + 1);
    const small = await shrunk(source, W, H, SMALL);
    let sharp = await shrunk(source, W, H, SHARP);
    if (sharp.length > MAX_BYTES) sharp = await shrunk(source, W, H, { side: 1280, q: 0.5 });
    if (run !== this.run || !this.on) return;
    this.outbox.abort();
    if (small.length < sharp.length * 0.6) this.outbox.push(packSlide({ id, sharp: false, image: small }));
    this.outbox.push(packSlide({ id, sharp: true, image: sharp }));
    this.bytes = this.outbox.left;
    this.tellState();
  }

  // The connection was replaced: what is shown now has to be sent once more.
  again() {
    if (!this.on) return;
    this.outbox.abort();
    if (this.pages) { const p = this.pages[this.page]; this.put(p, p.width, p.height).catch((e) => console.warn('slide', e)); } else this.watch.sent = null;
  }

  // Called often. free: nothing more urgent is waiting for the link.
  tick(now, free) {
    if (this.track && now - (this.lookedAt || 0) > 400) {
      this.lookedAt = now;
      this.grab?.();
      if (this.fresh) {
        const { W, H } = SlideWatch;
        this.small.drawImage(this.view, 0, 0, W, H);
        const px = this.small.getImageData(0, 0, W, H).data, grey = new Uint8Array(W * H);
        for (let i = 0; i < grey.length; i++) grey[i] = (px[i * 4] * 77 + px[i * 4 + 1] * 150 + px[i * 4 + 2] * 29) >> 8;
        if (this.watch.add(grey, now)) this.put(this.view, this.view.width, this.view.height).catch((e) => console.warn('slide', e));
      }
    }
    if (free || this.outbox.forget) this.outbox.pump(now);
  }

  tellState() { this.state({ on: this.on, page: this.pages && this.page + 1, pages: this.pages?.length, bytes: this.bytes }); }

  stop() {
    if (!this.on) return;
    this.track?.stop();
    if (this.video) this.video.srcObject = null;
    for (const p of this.pages || []) p.close();
    Object.assign(this, { on: false, track: null, video: null, grab: null, pages: null, fresh: false, run: (this.run || 0) + 1 });
    this.outbox.abort();
    this.tellState();
  }
}
