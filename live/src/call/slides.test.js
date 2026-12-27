// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
import test from 'node:test';
import assert from 'node:assert/strict';
import { SlideWatch, packSlide, unpackSlide, webpSize, arrived } from './slides.js';
import { Outbox, Inbox } from './wire.js';
import { SimulatedLink } from '../net/channel.js';

const N = SlideWatch.W * SlideWatch.H;
const page = (v, dots = 0) => { const p = new Uint8Array(N).fill(v); for (let i = 0; i < dots; i++) p[i * 37] = 255 - v; return p; };
// A WebP header (lossy) that says w x h, with n bytes behind it.
const webp = (w, h, n = 400) => {
  const b = new Uint8Array(30 + n);
  b.set(new TextEncoder().encode('RIFF'));
  b.set(new TextEncoder().encode('WEBPVP8 '), 8);
  b.set([0x9d, 1, 0x2a, w & 255, w >> 8, h & 255, h >> 8], 23);
  for (let i = 30; i < b.length; i++) b[i] = i * 7;
  return b;
};

test('a slide is sent once, and again only after a real change', () => {
  const w = new SlideWatch();
  assert.equal(w.add(page(200), 0), false, 'not before it stands still');
  assert.equal(w.add(page(200), 400), true);
  for (let t = 800; t < 60_000; t += 400) assert.equal(w.add(page(200, t % 800 ? 3 : 0), t), false, 'a mouse pointer is no new slide');
  assert.equal(w.add(page(200, 200), 60_400), false);
  assert.equal(w.add(page(200, 200), 60_800), true, 'a new line of text is');
});

test('a window that never stands still is sent every 5 seconds', () => {
  const w = new SlideWatch();
  let n = 0;
  for (let t = 0; t <= 20_000; t += 400) n += w.add(page((t / 400) % 2 ? 40 : 220), t);
  assert.ok(n >= 3 && n <= 4, `${n} times`);
});

test('a slide survives the way over a very weak link, and says how much has arrived', () => {
  const link = new SimulatedLink({ seed: 3 }), box = new Outbox(link, 'slide'), inbox = new Inbox(), seen = [];
  Object.assign(link, { capacityBps: 8000, lossRate: 0.2, bursty: true, latencyMs: 0, jitterMs: 0, maxQueueMs: 300, header: 'payload' });
  const image = webp(1280, 720, 6000);
  let got = null;
  link.onDeliver = (p) => { assert.ok(p.slide); const m = inbox.add(p.slide); seen.push(arrived(inbox)); if (m) got = unpackSlide(m); };
  box.push(packSlide({ id: 9, sharp: true, image }));
  let t = 0;
  for (; !got && t < 60_000; t += 16) { box.pump(t); link.pump(t); }
  assert.deepEqual([got.id, got.sharp, got.w, got.h, got.type], [9, true, 1280, 720, 'image/webp']);
  assert.deepEqual(got.image, image);
  const part = seen.filter((x) => x !== null);
  assert.ok(part.length > 20 && part.every((x, i) => !i || x >= part[i - 1]));
});

test('100,000 hostile slides: only complete pictures of a sane size are accepted', () => {
  let seed = 5, used = 0;
  const rnd = (n) => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return Math.floor((seed / 2 ** 32) * n); };
  const real = packSlide({ id: 1, sharp: true, image: webp(1280, 720, 60) });
  for (let k = 0; k < 100_000; k++) {
    const b = k % 2 ? real.slice(0, rnd(8) ? real.length : rnd(real.length)) : Uint8Array.from({ length: rnd(80) }, () => rnd(256));
    for (let i = rnd(3); i > 0 && b.length; i--) b[rnd(b.length)] = rnd(256);
    const s = unpackSlide(b);
    if (!s) continue;
    used++;
    assert.ok(s.w > 0 && s.h > 0 && s.w <= 1600 && s.h <= 1600);
  }
  assert.ok(used > 1000);
  assert.equal(unpackSlide(packSlide({ id: 1, sharp: true, image: webp(9000, 9000) })), null);
  assert.equal(webpSize(new Uint8Array(30)), null);
});

test('the size of a picture with a colour profile is read as well', () => {
  const b = new Uint8Array(60), text = (o, t) => [...t].forEach((ch, i) => { b[o + i] = ch.charCodeAt(0); });
  text(0, 'RIFF');
  text(8, 'WEBPVP8X');
  b[20] = 0x20;
  b.set([0xff, 4, 0, 0xcf, 2, 0], 24);
  assert.deepEqual(webpSize(b), { w: 1280, h: 720 });
});
