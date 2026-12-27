// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// A .story file: a video of one person talking, kept as a description. Everything needed to show it again is inside.
//   'ANST', version, then parts of: letter (1 B), length (4 B), data
//     M  { seconds, width, height }
//     P  pictures   each: time in ms, length, message of call/wire.js (the key photo comes first)
//     N  motion     each: ms since the one before, length, message of the call's motion channel
//     V  voice      each: length, Opus packet of 60 ms
//     H  the first 16 bytes of SHA-256 over everything before: tells a damaged file
// A file can come from anyone, so every length is checked and the messages go through the call's own checks.

const MAGIC = [0x41, 0x4e, 0x53, 0x54, 1];
const MAX_SECONDS = 1200;

class Out {
  constructor() { this.b = []; }
  num(n) { for (; n > 127; n = Math.floor(n / 128)) this.b.push((n % 128) | 128); this.b.push(n); }
  bytes(x) { this.num(x.length); for (const v of x) this.b.push(v); }
}
class In {
  constructor(b) { this.b = b; this.i = 0; }
  get more() { return this.i < this.b.length; }
  num() {
    let n = 0;
    for (let k = 1; k < 2 ** 35; k *= 128) {
      if (!this.more) throw new Error('the file is cut off');
      const v = this.b[this.i++];
      n += (v & 127) * k;
      if (v < 128) return n;
    }
    throw new Error('the file is damaged');
  }
  bytes() {
    const n = this.num();
    if (this.i + n > this.b.length) throw new Error('the file is cut off');
    return this.b.slice(this.i, (this.i += n));
  }
}
const sum = async (b) => new Uint8Array(await crypto.subtle.digest('SHA-256', b)).slice(0, 16);

// { seconds, width, height, pictures: [{ t, data }], motion: [{ t, data }], voice: [bytes] }
export async function packStory(s) {
  const parts = [['M', new TextEncoder().encode(JSON.stringify({ seconds: s.seconds, width: s.width, height: s.height }))]];
  const P = new Out(), N = new Out(), V = new Out();
  for (const p of s.pictures) { P.num(Math.round(p.t)); P.bytes(p.data); }
  let last = 0;
  for (const p of s.motion) { const t = Math.max(last, Math.round(p.t)); N.num(t - last); N.bytes(p.data); last = t; }
  for (const v of s.voice) V.bytes(v);
  parts.push(['P', P.b], ['N', N.b], ['V', V.b]);
  const b = new Uint8Array(MAGIC.length + parts.reduce((n, [, d]) => n + 5 + d.length, 0) + 5 + 16), d = new DataView(b.buffer);
  b.set(MAGIC);
  let at = MAGIC.length;
  const put = (letter, data) => { b[at] = letter.charCodeAt(0); d.setUint32(at + 1, data.length, true); b.set(data, at + 5); at += 5 + data.length; };
  for (const [letter, data] of parts) put(letter, data);
  put('H', await sum(b.slice(0, at)));
  return b;
}

export async function readStory(b) {
  if (b.length < 30 || MAGIC.some((v, i) => b[i] !== v)) throw new Error('This is not a .story file.');
  const end = b.length - 21, d = new DataView(b.buffer, b.byteOffset, b.byteLength), parts = {}, sizes = {};
  if (b[end] !== 72 || d.getUint32(end + 1, true) !== 16 || (await sum(b.slice(0, end))).some((v, i) => v !== b[end + 5 + i])) throw new Error('This .story file is damaged or was cut off.');
  for (let at = MAGIC.length; at < end;) {
    const n = at + 5 <= end ? d.getUint32(at + 1, true) : Infinity, letter = String.fromCharCode(b[at]);
    if (at + 5 + n > end) throw new Error('the file is damaged');
    parts[letter] = b.slice(at + 5, at + 5 + n);
    sizes[letter] = n + 5;
    at += 5 + n;
  }
  const { seconds, width, height } = JSON.parse(new TextDecoder().decode(parts.M || new Uint8Array()) || '{}');
  if (!(seconds > 0 && seconds <= MAX_SECONDS) || !(width > 0 && width <= 2000) || !(height > 0 && height <= 2000)) throw new Error('the file is damaged');
  const pictures = [], motion = [], voice = [];
  const P = new In(parts.P || []), N = new In(parts.N || []), V = new In(parts.V || []);
  while (P.more) pictures.push({ t: P.num(), data: P.bytes() });
  for (let t = 0; N.more;) motion.push({ t: (t += N.num()), data: N.bytes() });
  while (V.more) voice.push(V.bytes());
  return { seconds, width, height, pictures, motion, voice, bytes: b.length, sizes };
}
