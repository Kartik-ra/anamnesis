// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// The way round for networks that block a direct connection between two devices. The drawn face needs so
// little data that the whole call fits through the notice boards (board.js) that introduced the two people.
// It has the same methods as Peer, so the rest of the call does not notice.
//
// Every message is encrypted with a key made from the secret in the meeting link and from a fresh random
// number of each side, so a board can neither read nor change the call, nor play an old one again.
//
//   0  HELLO   IV, then sealed: my number (16 B), yours as I know it (16 B), 1 if I am ready
//   1  DATA    message number (4 B), then sealed: one or more of length (2 B), kind (1 B) and content
//
// The boards limit the number of messages, not their size, so what is due at about the same time travels together.
//
// Control, pictures and slides must all arrive, in order: they carry a second number and are sent again
// until the other side confirms them. Motion and voice are never sent again; a late one is useless.

import { Board } from './board.js';
import { digits } from './invite.js';
import { VoiceOut, VoiceIn } from './relayVoice.js';

const KINDS = ['motion', 'picture', 'control', 'slide', 'voice', 'ack', 'ping', 'pong'];
const SURE = new Set(['picture', 'control', 'slide']);
const FRAME = 180; // bytes around each message: internet, TLS, WebSocket and the board's own header, about
const WINDOW = 2000, MAX_WAITING = 1500, MAX_BYTES = 30_000;
const enc = new TextEncoder(), dec = new TextDecoder();
const unb64 = (s) => Uint8Array.from(atob(s.replaceAll('-', '+').replaceAll('_', '/')), (c) => c.charCodeAt(0));
const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
const join = (...parts) => { const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0)); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; } return out; };
const u32 = (n) => Uint8Array.of(n >>> 24, n >>> 16, n >>> 8, n);
const get32 = (b, o) => new DataView(b.buffer, b.byteOffset).getUint32(o);
const nonce = (n) => join(new Uint8Array(8), u32(n));

export class Relay {
  // on: { state('open' | 'failed'), message(channel, data), audio(stream) }
  constructor({ secret, role, on, board = {}, helloMs = 1000, giveUpMs = 25_000, silentMs = 15_000, againMs = 2500 }) {
    Object.assign(this, { secret, role, other: role === 'host' ? 'guest' : 'host', on, options: board, helloMs, giveUpMs, silentMs, againMs });
    this.me = crypto.getRandomValues(new Uint8Array(16));
    this.peer = new Uint8Array(16);
    this.n = 0; // messages sent
    this.high = 0;
    this.seen = new Set();
    this.sure = 0; // of the messages that must arrive: sent, and next one expected
    this.next = 0;
    this.waiting = new Map(); // sent, not confirmed
    this.early = new Map(); // arrived before their turn
    this.bytes = { sent: 0, received: 0 };
    this.rttMs = null;
    this.pack = []; // waiting to travel together
    this.packed = this.flushed = 0;
    this.outWork = this.inWork = Promise.resolve();
  }

  async open() {
    this.base = await crypto.subtle.importKey('raw', unb64(this.secret), 'HKDF', false, ['deriveBits', 'deriveKey']);
    const name = await this.bits('name', new Uint8Array());
    this.name = [...name].map((b) => b.toString(16).padStart(2, '0')).join('');
    this.helloKey = await this.key('hello', new Uint8Array());
    if (this.closed) return;
    this.started = this.heard = performance.now();
    this.board = new Board({ ...this.options, watch: this.topic(this.role), on: {
      ready: () => this.hello(),
      message: (_, data, line) => { this.inWork = this.inWork.then(() => this.receive(data, line)).catch(() => {}); },
      fail: () => this.fail(),
    } });
    this.board.open();
    this.timer = setInterval(() => this.beat(), this.helloMs);
  }

  topic(role) { return `anamnesis/${this.name}/${role}`; }
  how(info, salt) { return { name: 'HKDF', hash: 'SHA-256', salt, info: enc.encode('anamnesis relay ' + info) }; }
  async bits(info, salt, n = 128) { return new Uint8Array(await crypto.subtle.deriveBits(this.how(info, salt), this.base, n)); }
  key(info, salt) { return crypto.subtle.deriveKey(this.how(info, salt), this.base, { name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt']); }

  async hello() {
    if (this.closed) return;
    const iv = crypto.getRandomValues(new Uint8Array(12));
    const body = join(this.me, this.peer, [this.ready ? 1 : 0]);
    const c = await crypto.subtle.encrypt({ name: 'AES-GCM', iv, additionalData: enc.encode(this.role) }, this.helloKey, body);
    if (!this.closed) this.board.send(this.topic(this.other), join([0], iv, new Uint8Array(c)));
  }

  // Anything that was not sealed for this call, by the other role, throws and is forgotten.
  async receive(b, line) {
    if (this.closed || b.length > MAX_BYTES + 100) return;
    if (b[0] === 0) {
      const x = new Uint8Array(await crypto.subtle.decrypt({ name: 'AES-GCM', iv: b.slice(1, 13), additionalData: enc.encode(this.other) }, this.helloKey, b.slice(13)));
      if (x.length !== 33 || this.closed) return;
      const them = x.slice(0, 16);
      if (this.ready ? !same(them, this.peer) : false) return; // somebody else with the link; one call at a time
      this.peer = them;
      this.board.prefer(line);
      if (!this.ready && same(x.subarray(16, 32), this.me)) await this.begin();
      if (!x[32]) await this.hello();
      return;
    }
    if (b[0] !== 1 || !this.ready || b.length < 22) return;
    const n = get32(b, 1);
    if (n <= this.high - WINDOW || this.seen.has(n)) return;
    const x = new Uint8Array(await crypto.subtle.decrypt({ name: 'AES-GCM', iv: nonce(n) }, this.inKey, b.slice(5)));
    if (this.closed) return;
    this.seen.add(n);
    this.high = Math.max(this.high, n);
    if (this.seen.size > 2 * WINDOW) for (const k of this.seen) if (k <= this.high - WINDOW) this.seen.delete(k);
    this.heard = performance.now();
    this.bytes.received += b.length + FRAME;
    for (let o = 0; o + 3 <= x.length && !this.closed; ) {
      const size = (x[o] << 8) | x[o + 1];
      if (o + 3 + size > x.length) return;
      this.take(KINDS[x[o + 2]], x.subarray(o + 3, (o += 3 + size)));
    }
  }

  async begin() {
    const [host, guest] = this.role === 'host' ? [this.me, this.peer] : [this.peer, this.me], salt = join(host, guest);
    [this.outKey, this.inKey, this.code] = await Promise.all([this.key(this.role, salt), this.key(this.other, salt), this.bits('safety', salt, 256)]);
    if (this.closed) return;
    this.ready = true;
    this.heard = performance.now();
    this.on.state('open');
  }

  take(kind, x) {
    if (kind === 'ack' && x.length === 4) {
      const n = get32(x, 0);
      for (const k of this.waiting.keys()) if (k < n) this.waiting.delete(k);
    } else if (kind === 'ping') this.seal('pong', x.slice());
    else if (kind === 'pong') { if (x.length === 8) this.rttMs = performance.now() - new DataView(x.buffer, x.byteOffset).getFloat64(0); }
    else if (kind === 'voice') (this.voiceIn ||= new VoiceIn((s) => this.on.audio?.(s))).add(x.slice());
    else if (SURE.has(kind) && x.length >= 4) {
      const n = get32(x, 0);
      this.owed = true;
      if (n < this.next || n > this.next + MAX_WAITING) return;
      this.early.set(n, [kind, x.slice(4)]);
      for (let m; (m = this.early.get(this.next)); ) {
        this.early.delete(this.next++);
        this.on.message(m[0], m[0] === 'control' ? dec.decode(m[1]) : m[1]);
        if (this.closed) return;
      }
    } else if (kind === 'motion') this.on.message(kind, x.slice());
  }

  send(name, data) {
    if (!this.ready || this.closed || this.waiting.size >= MAX_WAITING) return false;
    const b = typeof data === 'string' ? enc.encode(data) : new Uint8Array(data);
    if (b.length > MAX_BYTES || this.board.busy() > 200_000) return false;
    if (!SURE.has(name)) { this.seal(name, b); return true; }
    const body = join(u32(this.sure), b);
    this.waiting.set(this.sure++, { name, body, at: performance.now() });
    this.seal(name, body);
    return true;
  }

  seal(kind, body) {
    this.pack.push(Uint8Array.of(body.length >> 8, body.length, KINDS.indexOf(kind)), body);
    this.packed += 3 + body.length;
    const wait = this.flushed + this.board.pace() - performance.now();
    if (wait <= 0 || this.packed > 15_000) this.flush();
    else this.later ||= setTimeout(() => this.flush(), wait);
  }
  flush() {
    clearTimeout(this.later);
    this.later = 0;
    if (!this.packed) return;
    const n = ++this.n, all = join(...this.pack);
    this.pack = [];
    this.packed = 0;
    this.flushed = performance.now();
    this.outWork = this.outWork.then(async () => {
      const c = new Uint8Array(await crypto.subtle.encrypt({ name: 'AES-GCM', iv: nonce(n) }, this.outKey, all));
      this.board.send(this.topic(this.other), join([1], u32(n), c));
      this.bytes.sent += c.length + 5 + FRAME;
    }).catch(() => {});
  }

  beat() {
    const now = performance.now();
    if (!this.ready) {
      if (now - this.started > this.giveUpMs) this.fail();
      else this.hello();
      return;
    }
    if (now - this.heard > this.silentMs) return this.fail();
    const t = new Uint8Array(8);
    new DataView(t.buffer).setFloat64(0, now);
    this.seal('ping', t);
    this.confirm();
    let k = 0;
    const late = Math.max(this.againMs, 4 * (this.rttMs || 0));
    for (const w of this.waiting.values()) if (now - w.at > late && k++ < 12) { w.at = now; this.seal(w.name, w.body); }
  }
  confirm() { if (this.owed) { this.owed = false; this.seal('ack', u32(this.next)); } }

  // The same on both screens only if both hold the key of the same call.
  async safety() { return digits(this.code); }

  async setVoice(track) {
    this.voiceOut?.close();
    this.voiceOut = track ? new VoiceOut(track, (b) => this.send('voice', b)) : null;
  }

  async traffic() { return { ...this.bytes, rttMs: this.rttMs, route: 'relay' }; }

  fail() {
    if (this.closed) return;
    this.close();
    this.on.state('failed');
  }

  close() {
    if (this.closed) return;
    if (this.ready) this.flush(); // the goodbye
    this.closed = true;
    clearInterval(this.timer);
    this.voiceOut?.close();
    this.voiceIn?.close();
    this.outWork.then(() => this.board?.close());
  }
}
