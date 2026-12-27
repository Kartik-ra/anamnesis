// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
import test from 'node:test';
import assert from 'node:assert/strict';
import { jpegSize, packPhoto, packSample, packLook, unpack, roundPoints, motionOk, Outbox, Inbox, M_PHOTO, M_SAMPLE, M_LOOK } from './wire.js';
import { packInvite, unpackInvite, safetyCode } from './invite.js';
import { PHOTO } from '../codec/photoProfile.js';
import { AVATAR } from '../codec/schema.js';
import { SemanticEncoder } from '../codec/encoder.js';
import { SemanticDecoder } from '../codec/decoder.js';
import { quantizeValues } from '../codec/samples.js';
import { SimulatedLink } from '../net/channel.js';

// A JPEG header (start, one other block, then the picture size) followed by any bytes.
const jpegOf = (w, h) => Uint8Array.from({ length: 5000 }, (_, i) => [0xff, 0xd8, 0xff, 0xe0, 0, 4, 1, 1, 0xff, 0xc0, 0, 17, 8, h >> 8, h & 255, w >> 8, w & 255][i] ?? (i * 7) & 255);
const jpeg = jpegOf(640, 480);
const L3 = roundPoints(Float32Array.from({ length: 478 * 3 }, (_, i) => Math.sin(i) * 300 + 310));

test('a key photo arrives with exactly the points the sender uses', () => {
  const m = unpack(packPhoto({ epoch: 9, W: 640, H: 480, L3, jpeg }));
  assert.equal(m.type, M_PHOTO);
  assert.deepEqual([m.epoch, m.W, m.H], [9, 640, 480]);
  assert.deepEqual(m.L3, L3);
  assert.deepEqual(m.jpeg, jpeg);
});

test('a face sample and a look arrive unchanged', () => {
  const values = quantizeValues(Float32Array.from(PHOTO.REST, (v, i) => v + 0.05 * Math.sin(i)));
  const xy = Float32Array.from({ length: 956 }, (_, i) => i / 4);
  const m = unpack(packSample({ epoch: 3, x: 12, y: 34, values, xy, jpeg }));
  assert.equal(m.type, M_SAMPLE);
  assert.deepEqual([m.epoch, m.x, m.y], [3, 12, 34]);
  assert.deepEqual(m.values, values);
  assert.deepEqual(m.xy, xy);
  assert.deepEqual(m.jpeg, jpeg);
  const look = Uint8Array.from({ length: 14 }, (_, i) => i);
  assert.deepEqual(unpack(packLook(look)), { type: M_LOOK, look });
});

test('broken messages and motion packets are refused', () => {
  assert.equal(unpack(new Uint8Array([M_PHOTO, 1, 2])), null);
  assert.equal(unpack(packPhoto({ epoch: 1, W: 9999, H: 480, L3, jpeg })), null);
  assert.equal(unpack(new Uint8Array([77, 1, 2, 3])), null);
  for (const profile of [PHOTO, AVATAR]) {
    const enc = new SemanticEncoder({ profile });
    let n = 0;
    for (let k = 0; k < 60; k++) {
      const pkt = enc.step(Float32Array.from(profile.REST, (v, i) => v + 0.2 * Math.sin(k * 0.3 + i)), k * 66);
      if (!pkt) continue;
      n++;
      assert.ok(motionOk(pkt));
      assert.ok(!motionOk(pkt.subarray(0, pkt.length - 1)), 'cut short');
    }
    assert.ok(n > 5);
  }
  assert.ok(!motionOk(new Uint8Array([1 | (PHOTO.id << 4), 0, 0, 0, 1, PHOTO.N, 5])), 'channel that does not exist');
});

test('pictures survive a slow link that loses a third of the packets', () => {
  const link = new SimulatedLink({ seed: 3 });
  Object.assign(link, { capacityBps: 20000, lossRate: 0.35, header: 'payload', latencyMs: 0, jitterMs: 0 });
  const out = new Outbox(link), inbox = new Inbox(), got = [];
  link.onDeliver = (p) => { const m = inbox.add(p.picture); if (m) got.push(m); };
  const a = packPhoto({ epoch: 1, W: 640, H: 480, L3, jpeg }), b = packLook(new Uint8Array(14));
  out.push(a);
  out.push(b);
  for (let now = 0; now < 20000; now += 8) { out.pump(now); link.pump(now); }
  assert.deepEqual(got, [a, b]);
  assert.ok(link.stats.lostRandom > 0);
});

test('cancelling pictures never cuts one in half', () => {
  const link = { capacityBps: 1e6, busy: 0, queueDelay() { return this.busy; }, sent: [], send(p) { this.sent.push(p.picture); this.busy = 99; return true; } };
  const out = new Outbox(link), inbox = new Inbox();
  out.push(new Uint8Array(3000).fill(1));
  out.push(new Uint8Array(500).fill(2));
  out.pump(0);
  out.cancelWaiting();
  out.push(new Uint8Array(700).fill(3));
  while (out.pending) { link.busy = 0; out.pump(0); }
  const got = link.sent.map((c) => inbox.add(c)).filter(Boolean);
  assert.deepEqual(got.map((m) => [m.length, m[0]]), [[3000, 1], [700, 3]]);
});

test('switching to a drawn character stops a half-sent photo', () => {
  const link = { capacityBps: 1e6, busy: 0, queueDelay() { return this.busy; }, sent: [], send(p) { this.sent.push(p.picture); this.busy = 99; return true; } };
  const out = new Outbox(link), inbox = new Inbox();
  out.push(new Uint8Array(3000).fill(1));
  out.pump(0);
  out.abort();
  out.push(new Uint8Array(15).fill(3));
  link.busy = 0;
  out.pump(0);
  while (out.pending) { link.busy = 0; out.pump(0); }
  const got = link.sent.map((c) => inbox.add(c)).filter(Boolean);
  assert.deepEqual(got.map((m) => [m.length, m[0]]), [[15, 3]]);
});

test('invite codes: round trip, whole links, wrong kind, damaged', async () => {
  const sdp = 'v=0\r\n' + 'a=candidate:1 1 udp 2113937151 192.168.1.5 50000 typ host\r\n'.repeat(12);
  const code = await packInvite({ type: 'offer', sdp });
  assert.ok(code.length < sdp.length);
  assert.deepEqual(await unpackInvite(`Join me: https://x.test/call.html#i=${code}\n`, 'offer'), { type: 'offer', sdp });
  await assert.rejects(unpackInvite(code, 'answer'), /reply code/);
  await assert.rejects(unpackInvite(code.slice(0, 40), 'offer'), /not complete/);
  await assert.rejects(unpackInvite('hello', 'offer'));
});

test('a picture whose file claims another size is refused before it is opened', () => {
  assert.deepEqual(jpegSize(jpegOf(300, 200)), { w: 300, h: 200 });
  assert.equal(jpegSize(new Uint8Array(50)), null);
  assert.equal(unpack(packPhoto({ epoch: 1, W: 640, H: 480, L3, jpeg: jpegOf(16000, 16000) })), null);
  const values = quantizeValues(PHOTO.REST), xy = new Float32Array(956);
  assert.equal(unpack(packSample({ epoch: 1, x: 0, y: 0, values, xy, jpeg: jpegOf(16000, 16000) })), null);
});

test('endless tiny chunks do not fill the memory', () => {
  const inbox = new Inbox();
  for (let k = 0; k < 60000; k++) { inbox.add(new Uint8Array([0, 1])); assert.ok(inbox.parts.length <= 20000); }
});

test('a small message overtakes a picture without damaging it', () => {
  const link = { capacityBps: 1e6, busy: 0, queueDelay() { return this.busy; }, sent: [], send(p) { this.sent.push(p.picture); this.busy = 99; return true; } };
  const out = new Outbox(link), inbox = new Inbox();
  out.push(new Uint8Array(3000).fill(1));
  out.pump(0);
  out.quick = new Uint8Array(15).fill(3);
  while (out.pending) { link.busy = 0; out.pump(0); }
  assert.deepEqual(link.sent.map((c) => inbox.add(c)).filter(Boolean).map((m) => [m.length, m[0]]), [[15, 3], [3000, 1]]);
});

test('a reported loss is repaired with the value of now, and only once', () => {
  const enc = new SemanticEncoder({ profile: PHOTO }), dec = new SemanticDecoder(), lost = [];
  dec.onLost = (s) => lost.push(...s);
  const v = Float32Array.from(PHOTO.REST);
  dec.onPacket(enc.step(v, 0), 0);
  v[7] += 0.3;
  enc.step(v, 80); // this packet never arrives
  v[9] += 0.3;
  dec.onPacket(enc.step(v, 160), 160);
  assert.deepEqual(lost, [1]);
  enc.lost(lost);
  const fix = enc.step(v, 240);
  dec.onPacket(fix, 240);
  assert.ok(Math.abs(dec.predictor.value[7] - v[7]) <= PHOTO.JND[7]);
  enc.lost(lost);
  assert.equal(enc.owed.size, 0);
  enc.lost([999, -1, 'x', null]); // nonsense from the other side does no harm
});

test('a packet that was overtaken never puts old values back', () => {
  const enc = new SemanticEncoder({ profile: PHOTO }), dec = new SemanticDecoder();
  const v = Float32Array.from(PHOTO.REST);
  dec.onPacket(enc.step(v, 0), 0);
  v[7] += 0.3;
  const slow = enc.step(v, 80);
  v[7] += 0.3;
  dec.onPacket(enc.step(v, 160), 160);
  const now = dec.predictor.value[7];
  dec.onPacket(slow, 170);
  assert.equal(dec.predictor.value[7], now);
});

test('the safety code matches on both sides and changes with either key', async () => {
  const sdp = (k) => `v=0\r\na=fingerprint:sha-256 ${k}:22:33\r\n`;
  const code = await safetyCode(sdp('AA'), sdp('BB'));
  assert.match(code, /^(\d{5} ){5}\d{5}$/);
  assert.equal(await safetyCode(sdp('BB'), sdp('AA')), code);
  assert.notEqual(await safetyCode(sdp('AA'), sdp('CC')), code);
});
