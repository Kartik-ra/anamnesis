// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
import test from 'node:test';
import assert from 'node:assert/strict';
import { Meeting, newSecret, secretOf } from './meeting.js';
import { BROKERS, Frames, frame, publish, published } from './board.js';

// A broker like the real ones, speaking real MQTT bytes. It writes down all it sees.
function broker({ dead = [] } = {}) {
  const here = new Set(), seen = [];
  class Socket {
    constructor(url) {
      this.url = url;
      this.readyState = 0;
      this.frames = new Frames();
      setTimeout(() => { if (dead.includes(url)) return this.close(); this.readyState = 1; this.onopen(); });
    }
    tell(b) { this.onmessage?.({ data: b.slice().buffer }); }
    send(b) {
      for (const [type, body] of this.frames.add(b)) {
        if (type === 0x10) setTimeout(() => this.tell(frame(0x20, [0, 0])));
        if (type === 0x82) { this.name = new TextDecoder().decode(body.subarray(4, -1)); here.add(this); setTimeout(() => this.tell(frame(0x90, [0, 1, 0]))); }
        if (type === 0x30) { const m = published(body); seen.push(m); setTimeout(() => { for (const x of here) if (x.url === this.url && x.name === m.topic) x.tell(publish(m.topic, m.text)); }); }
      }
    }
    close() { if (this.readyState === 3) return; this.readyState = 3; here.delete(this); setTimeout(() => this.onclose?.()); }
  }
  return { board: { Socket, retryMs: 5 }, seen, here };
}
const until = async (f) => { for (let i = 0; i < 400 && !f(); i++) await new Promise((r) => setTimeout(r, 5)); assert.ok(f(), String(f)); };
const start = (P, secret, role, log) => {
  let n = 0;
  const m = new Meeting({ secret, role, board: P.board, on: {
    state: (s) => log.push(`${role} ${s}`), error: (e) => log.push(`${role} error ${e.message}`),
    guest: async () => `INVITE-${++n}-192.168.1.5`, invite: async (c) => { log.push('got ' + c); return 'REPLY to ' + c; }, reply: async (c) => { log.push('got ' + c); },
  } });
  m.open();
  return m;
};

test('two people with the same link find each other; the meeting point learns nothing', async () => {
  const P = broker(), log = [], s = newSecret();
  const a = start(P, s, 'host', log), b = start(P, s, 'guest', log);
  await until(() => log.includes('got REPLY to INVITE-1-192.168.1.5'));
  const all = JSON.stringify(P.seen);
  assert.ok(!all.includes(s) && !all.includes('192.168') && !all.includes('INVITE') && !all.includes('hello'));
  a.close(); b.close();
});

test('a guest who reloads the page gets a fresh invite', async () => {
  const P = broker(), log = [], s = newSecret();
  const a = start(P, s, 'host', log), b = start(P, s, 'guest', log);
  await until(() => log.includes('got REPLY to INVITE-1-192.168.1.5'));
  b.close();
  const d = start(P, s, 'guest', log);
  await until(() => log.includes('got REPLY to INVITE-2-192.168.1.5'));
  a.close(); d.close();
});

test('one service down: the call still starts. Both down: the person is told', async () => {
  const P = broker({ dead: [BROKERS[0]] }), log = [], s = newSecret();
  const a = start(P, s, 'host', log), b = start(P, s, 'guest', log);
  await until(() => log.includes('got REPLY to INVITE-1-192.168.1.5'));
  a.close(); b.close();
  const c = start(broker({ dead: BROKERS }), s, 'host', log);
  await until(() => log.some((x) => /cannot be reached/.test(x)));
  c.close();
});

test('messages from somebody without the link, replayed or damaged ones do nothing', async () => {
  const P = broker(), log = [], s = newSecret();
  const a = start(P, s, 'host', log), b = start(P, s, 'guest', log);
  await until(() => log.includes('got REPLY to INVITE-1-192.168.1.5'));
  await new Promise((r) => setTimeout(r, 40));
  const before = log.length, host = [...P.here].find((x) => x.name.endsWith('host')), say = (t) => host.tell(publish(host.name, t));
  const stranger = new Meeting({ secret: newSecret(), role: 'guest', on: { state() {} }, board: P.board });
  await stranger.open();
  await until(() => P.seen.some((m) => m.topic === stranger.topic('host')));
  say(P.seen.find((m) => m.topic === stranger.topic('host')).text); // right place, wrong key
  for (const m of [...P.seen]) say(m.text); // everything recorded, played again, the host's own messages too
  for (const bad of ['', '.', '!!.??', 'a.b', 'x'.repeat(35_000)]) say(bad);
  await new Promise((r) => setTimeout(r, 60));
  assert.equal(log.length, before);
  // Bytes that are not MQTT close that line and nothing else.
  host.tell(new Uint8Array([0x30, 255, 255, 255, 255, 1]));
  assert.equal(host.readyState, 3);
  assert.ok(!log.some((x) => x.includes('error')));
  for (const m of [a, b, stranger]) m.close();
});

test('frames survive being cut anywhere, and long ones keep their length', () => {
  const all = [publish('t', 'x'.repeat(200)), publish('name', 'yes'), frame(0xd0, [])], stream = Uint8Array.from(all.flatMap((b) => [...b]));
  for (const cut of [1, 2, 3, 100, 205]) {
    const f = new Frames(), got = [];
    for (let o = 0; o < stream.length; o += cut) got.push(...f.add(stream.subarray(o, o + cut)));
    assert.deepEqual(got.map(([t, b]) => [t, b.length]), [[0x30, 203], [0x30, 9], [0xd0, 0]]);
  }
});

test('meeting links', () => {
  const s = newSecret();
  assert.equal(s.length, 22);
  assert.equal(secretOf(`https://x.test/live/call.html#m=${s}`), s);
  assert.equal(secretOf(` ${s} `), s);
  assert.equal(secretOf('https://x.test/call.html#i=abc'), null);
  assert.equal(secretOf(''), null);
});
