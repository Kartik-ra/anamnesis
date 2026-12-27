// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// The other side of a call may be hostile. Everything it can send is attacked here: with random bytes, with real
// messages that have been changed or cut, and with crafted ones. The rule: refuse it, never crash, never grow.
import test from 'node:test';
import assert from 'node:assert/strict';
import { packPhoto, packSample, packLook, unpack, roundPoints, motionOk, splitMotion, readControl, videoOk, Inbox } from './wire.js';
import { packInvite, unpackInvite } from './invite.js';
import { Meeting, newSecret } from './meeting.js';
import { Frames } from './board.js';
import { DelayMeter } from './delay.js';
import { PHOTO } from '../codec/photoProfile.js';
import { FACE, unpackDetail } from '../codec/faceProfile.js';
import { AVATAR } from '../codec/schema.js';
import { SemanticEncoder } from '../codec/encoder.js';
import { SemanticDecoder } from '../codec/decoder.js';

// The same "random" attacks on every run, so a failure can be repeated.
let seed = 7;
const rnd = (n) => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return Math.floor((seed / 2 ** 32) * n); };
const bytes = (n) => Uint8Array.from({ length: n }, () => rnd(256));
const change = (b) => { const c = b.slice(0, rnd(4) ? b.length : rnd(b.length + 1)); for (let k = rnd(4); k >= 0 && c.length; k--) c[rnd(c.length)] = rnd(256); return c; };

test('300,000 hostile motion packets: the face stays a face', () => {
  let used = 0;
  for (const profile of [PHOTO, FACE, AVATAR]) {
    const enc = new SemanticEncoder({ profile }), dec = new SemanticDecoder(), real = [];
    for (let k = 0; k < 200; k++) { const p = enc.step(Float32Array.from(profile.REST, (v, i) => v + 0.2 * Math.sin(k * 0.3 + i)), k * 80); if (p) real.push(p); }
    dec.onPacket(real[0], 0);
    for (let k = 0; k < 100_000; k++) {
      const p = k % 2 ? change(real[rnd(real.length)]) : bytes(rnd(90));
      if (!motionOk(p) || ((p[0] >> 4) & 7) !== profile.id) continue;
      used++;
      dec.onPacket(p, k);
      if (k % 20) continue;
      const v = dec.frame(k, 0.016), room = 0.6;
      for (let i = 0; i < profile.N; i++) {
        const span = profile.MAX[i] - profile.MIN[i];
        assert.ok(v[i] >= profile.MIN[i] - room * span && v[i] <= profile.MAX[i] + room * span, `channel ${i} is ${v[i]}`);
      }
    }
  }
  assert.ok(used > 1000); // well-formed lies are played, but only ever as a face
});

test('100,000 hostile messages with detail: whatever is accepted is a real packet and an allowed code', () => {
  const enc = new SemanticEncoder({ profile: FACE }), real = [];
  for (let k = 0; k < 200; k++) { const p = enc.step(Float32Array.from(FACE.REST, (v, i) => v + 0.2 * Math.sin(k * 0.3 + i)), k * 80); if (p) real.push(Uint8Array.from([5, ...p, rnd(256), rnd(256)])); }
  let used = 0;
  for (let k = 0; k < 100_000; k++) {
    const m = splitMotion(k % 2 ? change(real[rnd(real.length)]) : bytes(rnd(92)));
    if (!m) continue;
    assert.ok(motionOk(m.packet));
    if (!m.detail) continue;
    used++;
    assert.equal(m.detail.length, 2);
    unpackDetail(m.detail).forEach((v, i) => assert.ok(v >= 0 && v <= (i < 4 ? 7 : i === 4 ? 15 : 0)));
  }
  assert.ok(used > 1000);
});

const jpeg = Uint8Array.from({ length: 3000 }, (_, i) => [0xff, 0xd8, 0xff, 0xc0, 0, 17, 8, 480 >> 8, 480 & 255, 640 >> 8, 640 & 255][i] ?? (i * 7) & 255);
const L3 = roundPoints(Float32Array.from({ length: 478 * 3 }, (_, i) => (i % 3 === 2 ? 0 : 240 + 90 * Math.sin(i))));
const photo = packPhoto({ epoch: 1, W: 640, H: 480, L3, jpeg });
const sample = packSample({ epoch: 1, x: 1, y: 1, values: PHOTO.REST, xy: new Float32Array(956), jpeg });

test('60,000 hostile pictures: only sensible sizes get through', () => {
  assert.ok(unpack(photo) && unpack(sample));
  for (let k = 0; k < 60_000; k++) {
    const m = unpack(k % 3 ? change([photo, sample, packLook(bytes(14))][k % 7 % 3]) : bytes(rnd(200)));
    if (m?.W) assert.ok(m.W <= 2000 && m.H <= 2000);
    if (m?.w) assert.ok(m.w <= 2000 && m.h <= 2000);
  }
  assert.equal(unpack(new Uint8Array()), null);
  assert.equal(unpack(packPhoto({ epoch: 1, W: 640, H: 480, L3: new Float32Array(478 * 3), jpeg })), null, 'a face with no size');
  assert.equal(unpack(packPhoto({ epoch: 1, W: 640, H: 480, L3: L3.map((v) => v + 1500), jpeg })), null, 'a face outside its picture');
});

test('picture pieces in any order never fill the memory', () => {
  const inbox = new Inbox();
  for (let k = 0; k < 20_000; k++) { inbox.add(bytes(rnd(300))); assert.ok(inbox.size <= 1_000_000 && inbox.parts.length <= 20_000); }
  const big = new Uint8Array(200_000);
  for (let k = 0; k < 200; k++) { inbox.add(big); assert.ok(inbox.size <= 1_000_000); }
  inbox.add(new Uint8Array());
});

test('control messages: only what is known, in the shape it should have', () => {
  const evil = ['__proto__', 'length', 'constructor', -1, 256, 1e9, 1.5, null, {}, [], 'x', true];
  assert.deepEqual(readControl(JSON.stringify({ lost: [...evil, 5] })), { lost: [5] });
  for (const key of ['have', 'face', 'refused', 'limit', 'ask', 'asked']) for (const v of evil) {
    const m = readControl(JSON.stringify({ [key]: v }));
    if (m && key in m) assert.ok(typeof m[key] === 'number');
  }
  for (const t of ['', '{', 'null', '7', '"x"', '[]', '{"__proto__":{"bye":1}}', 'x'.repeat(5000), '['.repeat(4000)]) assert.deepEqual(readControl(t) ?? {}, {}, t.slice(0, 30));
  assert.deepEqual(readControl('{"bye":1,"evil":"<img src=x onerror=alert(1)>"}'), { bye: true });
  // What gets through does not break the sender.
  const enc = new SemanticEncoder({ profile: PHOTO });
  enc.step(PHOTO.REST, 0);
  enc.lost(evil);
  enc.setProfile(FACE);
  assert.ok(enc.step(FACE.REST, 80).length);
  const d = new DelayMeter();
  for (const v of [NaN, Infinity, -1e308, 1e308, undefined]) d.pong(1, v, 2);
  d.packet(5); d.shown(10, 0);
  assert.ok(d.median() === null || Number.isFinite(d.median()));
});

test('comparison video: a small file that claims a giant picture is refused', () => {
  const key = (w, h) => new Uint8Array([0x10, 0, 0, 0x9d, 1, 0x2a, w & 255, w >> 8, h & 255, h >> 8, 0, 0]);
  assert.ok(videoOk(true, key(640, 480)));
  assert.ok(!videoOk(true, key(16383, 16383)));
  assert.ok(!videoOk(true, key(0, 480)));
  assert.ok(!videoOk(true, bytes(3)));
  assert.ok(!videoOk(false, key(640, 480)), 'a whole picture that says it is not one');
});

test('invite codes: random, changed, and one that unpacks to 13 MB', async () => {
  const good = await packInvite({ type: 'offer', sdp: 'v=0\r\n' + 'a=x\r\n'.repeat(50) });
  for (let k = 0; k < 400; k++) {
    const t = k % 2 ? Buffer.from(bytes(rnd(300))).toString('base64url') : good.slice(0, rnd(good.length));
    await assert.rejects(unpackInvite(t, 'offer'));
  }
  const bomb = await packInvite({ type: 'offer', sdp: 'v=0' + 'a'.repeat(13_000_000) });
  await assert.rejects(unpackInvite(bomb, 'offer'), /not complete/);
});

test('a sealed meeting message with any one byte changed is ignored', async () => {
  const secret = newSecret(), make = (role) => { const m = new Meeting({ secret, role, on: { state() {} }, board: { Socket: class { close() {} } } }); return m.open().then(() => m); };
  const [host, guest] = await Promise.all([make('host'), make('guest')]);
  let sealed;
  guest.board.pin = (_, x) => { sealed = x; };
  await guest.send('hello', 'text');
  assert.equal((await host.unseal(sealed)).kind, 'hello');
  assert.equal(await guest.unseal(sealed), null, 'sent back to the one who wrote it');
  const [iv, c] = sealed.split('.').map((s) => Buffer.from(s, 'base64url'));
  for (const part of [iv, c]) for (let i = 0; i < part.length; i++) {
    part[i] ^= 1;
    assert.equal(await host.unseal(iv.toString('base64url') + '.' + c.toString('base64url')), null);
    part[i] ^= 1;
  }
  host.close(); guest.close();
});

test('a hostile notice board cannot fill the memory', () => {
  for (let k = 0; k < 3000; k++) {
    const f = new Frames();
    try { for (let j = 0; j < 20; j++) for (const [, body] of f.add(bytes(rnd(60)))) assert.ok(body.length <= 40_000); } catch (e) { assert.equal(e.message, 'bad frame'); }
    assert.ok(f.rest.length <= 41_000);
  }
});
