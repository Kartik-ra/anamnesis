// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// A notice board on the internet: short texts pinned under a name reach whoever is watching that name.
// It uses free public MQTT brokers, several at once, so a call still starts when one of them is down.
// Only the small part of MQTT 3.1.1 that this needs. Everything read from a broker is untrusted.

// Measured: the first passes on 100 messages a second, the second drops all above 10.
export const BROKERS = ['wss://broker.hivemq.com:8884/mqtt', 'wss://broker.emqx.io:8084/mqtt'];
const PACE_MS = { [BROKERS[0]]: 40 }, SLOW_MS = 115;
const PING_MS = 25_000, MAX_FRAME = 40_000, MAX_TRIES = 4;
const enc = new TextEncoder(), dec = new TextDecoder();

const str = (s) => { const b = enc.encode(s); return [b.length >> 8, b.length & 255, ...b]; };
export function frame(type, body) {
  const head = [type];
  let n = body.length;
  do { head.push((n & 127) | (n > 127 ? 128 : 0)); n >>= 7; } while (n);
  return Uint8Array.from([...head, ...body]);
}

// Cuts a stream of bytes into whole frames: [type, body]. A stream that breaks the rules throws.
export class Frames {
  constructor() { this.rest = new Uint8Array(); }
  *add(bytes) {
    const b = new Uint8Array(this.rest.length + bytes.length);
    b.set(this.rest);
    b.set(bytes, this.rest.length);
    let o = 0;
    for (;;) {
      let size = 0, k = 1, whole = false;
      for (; k <= 4 && o + k < b.length; k++) { size |= (b[o + k] & 127) << (7 * (k - 1)); if (b[o + k] < 128) { whole = true; k++; break; } }
      if ((!whole && k > 4) || size > MAX_FRAME) throw new Error('bad frame');
      if (!whole || o + k + size > b.length) break;
      yield [b[o], b.slice(o + k, o + k + size)];
      o += k + size;
    }
    this.rest = b.slice(o);
  }
}
export const publish = (topic, x) => frame(0x30, [...str(topic), ...(typeof x === 'string' ? enc.encode(x) : x)]);
export function published(body) {
  const n = (body[0] << 8) | body[1];
  return body.length >= 2 + n ? { topic: dec.decode(body.subarray(2, 2 + n)), get text() { return dec.decode(this.data); }, data: body.subarray(2 + n) } : null;
}

export class Board {
  // on: { ready(), message(text, bytes, line), fail() }
  constructor({ watch, on, Socket = WebSocket, brokers = BROKERS, retryMs = 2000 }) {
    Object.assign(this, { watch, on, Socket, retryMs });
    this.lines = brokers.map((url) => ({ url, tries: 0, up: false }));
  }
  open() { for (const l of this.lines) this.connect(l); }

  connect(l) {
    const s = (l.socket = new this.Socket(l.url, 'mqtt')), frames = new Frames();
    s.binaryType = 'arraybuffer';
    s.onopen = () => s.send(frame(0x10, [...str('MQTT'), 4, 2, 0, 60, ...str('an' + crypto.randomUUID().slice(0, 18))]));
    s.onmessage = (e) => {
      if (this.closed || typeof e.data === 'string') return;
      try {
        for (const [type, body] of frames.add(new Uint8Array(e.data))) {
          if (type >> 4 === 2) { if (body[1]) throw new Error('refused'); s.send(frame(0x82, [0, 1, ...str(this.watch), 0])); }
          else if (type >> 4 === 9) {
            if (body[2] === 0x80) throw new Error('refused');
            l.up = true;
            l.tries = 0;
            l.ping = setInterval(() => s.readyState === 1 && s.send(frame(0xc0, [])), PING_MS);
            this.on.ready();
          } else if (type >> 4 === 3) {
            const m = published(body);
            if (m?.topic === this.watch) this.on.message(m.text, m.data, l);
          }
        }
      } catch { s.close(); }
    };
    s.onclose = () => {
      l.up = false;
      clearInterval(l.ping);
      if (this.closed) return;
      if (++l.tries < MAX_TRIES) l.again = setTimeout(() => this.connect(l), this.retryMs);
      else if (this.lines.every((x) => x.tries >= MAX_TRIES)) this.on.fail();
    };
  }

  pin(topic, text) {
    const f = publish(topic, text);
    for (const l of this.lines) if (l.up && l.socket.readyState === 1) l.socket.send(f);
  }

  // For a whole call: over one line, the first on which the other side was heard, or over all while there is none.
  best() {
    const up = this.lines.filter((l) => l.up && l.socket.readyState === 1), one = up.find((l) => l.heard);
    return one ? [one] : up;
  }
  send(topic, bytes) {
    const f = publish(topic, bytes);
    for (const l of this.best()) l.socket.send(f);
  }
  // The shortest time between two messages that the line in use accepts.
  pace() { return Math.max(0, ...this.best().map((l) => PACE_MS[l.url] ?? SLOW_MS)); }
  prefer(line) { line.heard = true; }
  busy() { return Math.max(0, ...this.lines.map((l) => (l.up && l.socket.bufferedAmount) || 0)); }

  close() {
    this.closed = true;
    for (const l of this.lines) { clearInterval(l.ping); clearTimeout(l.again); l.socket?.close(); }
  }
}
