// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
import test from 'node:test';
import assert from 'node:assert/strict';
import { Relay } from './relay.js';
import { newSecret } from './meeting.js';
import { BROKERS, Frames, frame, publish, published } from './board.js';

// A broker that loses, on request, some of the messages. It writes down all it sees.
function broker({ dead = [], lose = () => false } = {}) {
  const here = new Set(), seen = [];
  class Socket {
    constructor(url) {
      Object.assign(this, { url, readyState: 0, frames: new Frames() });
      setTimeout(() => { if (dead.includes(url)) return this.close(); this.readyState = 1; this.onopen(); });
    }
    tell(b) { this.onmessage?.({ data: b.slice().buffer }); }
    send(b) {
      for (const [type, body] of this.frames.add(b)) {
        if (type === 0x10) setTimeout(() => this.tell(frame(0x20, [0, 0])));
        if (type === 0x82) { this.name = new TextDecoder().decode(body.subarray(4, -1)); here.add(this); setTimeout(() => this.tell(frame(0x90, [0, 1, 0]))); }
        if (type === 0x30) {
          const m = published(body);
          seen.push({ topic: m.topic, data: m.data.slice(), url: this.url });
          if (!lose(m, seen.length)) setTimeout(() => { for (const x of here) if (x.url === this.url && x.name === m.topic) x.tell(publish(m.topic, m.data)); });
        }
      }
    }
    close() { if (this.readyState === 3) return; this.readyState = 3; here.delete(this); setTimeout(() => this.onclose?.()); }
  }
  return { Socket, retryMs: 5, seen, here };
}
const until = async (f) => { for (let i = 0; i < 600 && !f(); i++) await new Promise((r) => setTimeout(r, 5)); assert.ok(f(), String(f)); };
function side(P, secret, role, more = {}) {
  const got = [], states = [];
  const r = new Relay({ secret, role, board: { Socket: P.Socket, retryMs: P.retryMs }, helloMs: 10, againMs: 30, on: { state: (s) => states.push(s), message: (c, d) => got.push([c, typeof d === 'string' ? d : [...d].join()]) }, ...more });
  r.open();
  return Object.assign(r, { got, states });
}
const opened = (...x) => until(() => x.every((r) => r.states[0] === 'open'));

test('a call goes through the relay; the relay learns nothing and both see the same digits', async () => {
  const P = broker(), s = newSecret(), a = side(P, s, 'host'), b = side(P, s, 'guest');
  await opened(a, b);
  a.send('control', '{"secret words":1}');
  a.send('motion', Uint8Array.of(1, 2, 3));
  b.send('picture', Uint8Array.of(9, 8));
  await until(() => b.got.length === 2 && a.got.length === 1);
  assert.deepEqual(b.got, [['control', '{"secret words":1}'], ['motion', '1,2,3']]);
  assert.deepEqual(a.got, [['picture', '9,8']]);
  assert.equal(await a.safety(), await b.safety());
  assert.match(await a.safety(), /^(\d{5} ){5}\d{5}$/);
  assert.ok(!P.seen.some((m) => Buffer.from(m.data).includes('secret words') || m.topic.includes(s)));
  const t = await a.traffic();
  assert.ok(t.sent > 0 && t.received > 0 && t.route === 'relay');
  a.close(); b.close();
});

test('half of the messages lost: pictures and control still arrive, once and in order', async () => {
  let k = 1;
  const P = broker({ lose: () => (k = (k * 48271) % 2147483647) % 2 === 0 }), s = newSecret(), a = side(P, s, 'host'), b = side(P, s, 'guest');
  await opened(a, b);
  for (let i = 0; i < 60; i++) a.send(i % 3 ? 'picture' : 'control', i % 3 ? Uint8Array.of(i) : `${i}`);
  await until(() => b.got.length >= 60 && !a.waiting.size);
  assert.deepEqual(b.got.map((m) => +m[1]), Array.from({ length: 60 }, (_, i) => i));
  a.close(); b.close();
});

test('many small messages share a few big ones, and the goodbye still leaves', async () => {
  const P = broker(), s = newSecret(), a = side(P, s, 'host'), b = side(P, s, 'guest');
  await opened(a, b);
  const before = P.seen.length;
  for (let i = 0; i < 100; i++) a.send('motion', Uint8Array.of(i));
  a.send('control', 'bye');
  a.close();
  await until(() => b.got.length === 101);
  assert.equal(b.got.at(-1)[1], 'bye');
  assert.ok(P.seen.length - before < 12, `${P.seen.length - before} messages`);
  b.close();
});

test('recorded, changed and foreign messages do nothing', async () => {
  const P = broker(), s = newSecret(), a = side(P, s, 'host'), b = side(P, s, 'guest');
  await opened(a, b);
  a.send('motion', Uint8Array.of(5));
  a.send('control', 'x');
  await until(() => b.got.length === 2);
  const old = P.seen.slice(), at = [...P.here].find((x) => x.name === b.topic('guest')), say = (d) => at.tell(publish(at.name, d));
  for (const m of old) { say(m.data); const c = m.data.slice(); c[c.length - 1] ^= 1; say(c); }
  for (const d of [[], [0], [1], [1, 0, 0, 0, 9], new Uint8Array(35_000), new Uint8Array(60).fill(1)]) say(Uint8Array.from(d));
  const stranger = side(P, newSecret(), 'host');
  await new Promise((r) => setTimeout(r, 60));
  assert.equal(b.got.length, 2);
  assert.deepEqual(b.states, ['open']);
  // A recorded call cannot be opened again with a new visitor either.
  b.close();
  const c = side(P, s, 'guest'), line = () => [...P.here].find((x) => x.name === c.topic?.('guest'));
  a.close();
  await until(line);
  for (const m of old) if (m.topic === c.topic('guest')) line()?.tell(publish(m.topic, m.data));
  await new Promise((r) => setTimeout(r, 60));
  assert.deepEqual([c.got, c.states], [[], []]);
  c.close(); stranger.close();
});

test('one service down, or lost during the call: it goes on. Nobody there: it ends', async () => {
  const s = newSecret(), P = broker(), a = side(P, s, 'host'), b = side(P, s, 'guest');
  await opened(a, b);
  for (const x of [...P.here]) if (x.url === BROKERS[0]) x.close();
  a.send('control', 'still here');
  await until(() => b.got.length === 1);
  a.close();
  b.silentMs = 40;
  await until(() => b.states.at(-1) === 'failed');
  const Q = broker({ dead: [BROKERS[0]] }), c = side(Q, s, 'host'), d = side(Q, s, 'guest');
  await opened(c, d);
  c.close(); d.close();
  const alone = side(broker(), s, 'host', { giveUpMs: 40 });
  await until(() => alone.states[0] === 'failed');
});
