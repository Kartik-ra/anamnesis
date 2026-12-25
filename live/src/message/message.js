// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// A whole video message small enough for one QR code: how the person looks (14 bytes), the mood, the language and the words.
// The receiver's device draws the character and speaks the words. The voice is the device's own, never the sender's.
//
// Layout: version (1) | mood + language (1) | look (14, faceLook.js) | words (UTF-8, deflated when that is shorter)

import { AVATAR } from '../codec/schema.js';
import { LOOK_BYTES, decodeLook, encodeLook } from '../capture/faceLook.js';

export const MOODS = ['calm', 'happy', 'surprised', 'serious'];
export const LANGS = ['en-IN', 'hi-IN', 'kn-IN'];

const pipe = async (bytes, stream) => new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(stream)).arrayBuffer());

export async function packMessage({ look, text, mood = 1, lang = 0 }) {
  const raw = new TextEncoder().encode(text.trim().replace(/\s+/g, ' '));
  const small = await pipe(raw, new CompressionStream('deflate-raw'));
  const packed = small.length < raw.length;
  const head = Uint8Array.from([1, mood | (lang << 2) | (packed ? 128 : 0), ...encodeLook(look)]);
  const out = new Uint8Array(head.length + (packed ? small : raw).length);
  out.set(head);
  out.set(packed ? small : raw, head.length);
  return out;
}

export async function unpackMessage(b) {
  if (b.length < 2 + LOOK_BYTES || b[0] !== 1) throw new Error('not an Anamnesis message');
  const body = b.slice(2 + LOOK_BYTES);
  const raw = b[1] & 128 ? await pipe(body, new DecompressionStream('deflate-raw')) : body;
  return { mood: b[1] & 3, lang: Math.min((b[1] >> 2) & 3, LANGS.length - 1), look: decodeLook(b.slice(2, 2 + LOOK_BYTES)), text: new TextDecoder().decode(raw) };
}

export const toText = (b) => btoa(String.fromCharCode(...b)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
export const fromText = (s) => Uint8Array.from(atob(s.replace(/-/g, '+').replace(/_/g, '/')), (c) => c.charCodeAt(0));

// ---- the mouth, from letters -------------------------------------------------------------------
// [jaw, wide, round] per sound. Indian scripts carry vowels as signs, so those are listed too.
const SHAPES = [
  ['aAआाಆಾ', [0.62, 0.1, 0]], ['eEiIyYइईिीएेಇಈಿೀಎಏೆೇ', [0.26, 0.45, 0]], ['oOओोऔौಒಓೊೋ', [0.42, 0, 0.6]], ['uUwWउऊुूವಉಊುೂ', [0.18, 0, 0.9]],
  ['mMbBpPमबपभफಮಬಪಭಫ', [0, 0, 0.05]], ['fFvVव', [0.08, 0.15, 0]], [' ,.!?;:—-।', [0.02, 0.05, 0]],
];
const shapeOf = (ch) => (SHAPES.find(([set]) => set.includes(ch)) || [0, [0.2, 0.15, 0.05]])[1];

const I = Object.fromEntries(AVATAR.names.map((n, i) => [n, i]));
const FACE = {
  calm: { mouthSmileLeft: 0.18, mouthSmileRight: 0.18 },
  happy: { mouthSmileLeft: 0.6, mouthSmileRight: 0.6, cheekSquintLeft: 0.4, cheekSquintRight: 0.4, browInnerUp: 0.15 },
  surprised: { browInnerUp: 0.75, browOuterUpLeft: 0.6, browOuterUpRight: 0.6, eyeWideLeft: 0.6, eyeWideRight: 0.6 },
  serious: { browDownLeft: 0.4, browDownRight: 0.4 },
};

// Speaks a message with a character: avatar needs setLook / apply / resize / render (render/film.js).
export class MessagePlayer {
  constructor(avatar, onCaption = () => {}) {
    this.avatar = avatar;
    this.onCaption = onCaption;
    this.m = null;
    this.v = new Float32Array(AVATAR.N);
    this.mouth = [0, 0, 0];
    this.playing = false;
    this.nextBlink = 1500;
    const loop = (t) => { this.frame(t); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }

  show(message) {
    this.stop();
    this.m = message;
    this.avatar.setLook(message.look);
    this.onCaption('');
  }

  // Only voices that run on this device: the browser's online voices would send the words to a server.
  async voice(lang) {
    let all = speechSynthesis.getVoices();
    if (!all.length) {
      await new Promise((r) => { speechSynthesis.addEventListener('voiceschanged', r, { once: true }); setTimeout(r, 800); });
      all = speechSynthesis.getVoices();
    }
    const own = all.filter((v) => v.localService), base = lang.slice(0, 2);
    const pool = own.filter((v) => v.lang.replace('_', '-') === lang).concat(own.filter((v) => v.lang.startsWith(base)));
    const female = this.m.look.gender === 2, names = /zira|heera|female|samantha|veena|susan|hazel|kalpana/i;
    return pool.find((v) => names.test(v.name) === female) || pool[0] || null;
  }

  async play() {
    if (!this.m) return;
    this.stop();
    const run = (this.run = {});
    const { text, lang } = this.m;
    this.at = 0; // position in the text, in characters
    this.speed = 14; // characters per second until the voice reports where it is
    const voice = 'speechSynthesis' in window ? await this.voice(LANGS[lang]) : null;
    if (this.run !== run) return;
    this.playing = true;
    this.started = performance.now();
    if (!voice) { this.silent = true; return; } // captions and mouth still play
    this.silent = false;
    const u = new SpeechSynthesisUtterance(text);
    Object.assign(u, { voice, lang: voice.lang, rate: 1, pitch: this.m.look.gender === 2 ? 1.1 : 0.95 });
    u.onboundary = (e) => {
      if (this.run !== run) return;
      this.at = e.charIndex;
      const s = (performance.now() - this.started) / 1000;
      if (s > 0.5) this.speed = Math.min(20, Math.max(8, e.charIndex / s));
    };
    u.onstart = () => { this.started = performance.now(); this.at = 0; };
    u.onend = () => {
      if (this.run !== run) return;
      if (performance.now() - this.started < text.length * 25) this.silent = true; // ended without speaking: captions and mouth carry on
      else this.stop();
    };
    u.onerror = () => { if (this.run === run) this.silent = true; }; // no sound allowed: captions and mouth carry on
    this.utterance = u; // keep a reference: Chrome drops events of collected utterances
    speechSynthesis.speak(u);
  }

  stop() {
    this.run = null;
    if (this.playing && 'speechSynthesis' in window) speechSynthesis.cancel();
    this.playing = false;
    this.onCaption('');
    this.onStop?.();
  }

  frame(t) {
    if (!this.m) return;
    const dt = Math.min(0.1, (t - (this.last || t)) / 1000), v = this.v, { text, mood } = this.m;
    this.last = t;
    v.fill(0);
    v[I.tz] = -45;
    for (const [k, x] of Object.entries(FACE[MOODS[mood]])) v[I[k]] = x;
    let want = [0, 0, 0];
    if (this.playing) {
      this.at += this.speed * dt;
      const i = Math.floor(this.at);
      if (i < text.length) want = shapeOf(text[i]);
      else if (this.silent) { this.stop(); return; }
      const from = Math.max(0, text.lastIndexOf(' ', Math.max(0, i - 28))), to = text.indexOf(' ', Math.min(text.length, i + 22));
      this.onCaption(text.slice(from, to < 0 ? undefined : to).trim());
    }
    const k = 1 - Math.exp(-dt * 22);
    this.mouth = this.mouth.map((m, j) => m + (want[j] - m) * k);
    v[I.jawOpen] = this.mouth[0];
    v[I.mouthPucker] = this.mouth[2];
    v[I.mouthSmileLeft] = v[I.mouthSmileRight] = Math.max(v[I.mouthSmileLeft] * (this.playing ? 0.8 : 1), this.mouth[1] * 0.6);
    if (t > this.nextBlink) this.nextBlink = t + 2200 + 2600 * Math.abs(Math.sin(t));
    const b = this.nextBlink - t;
    v[I.eyeBlinkLeft] = v[I.eyeBlinkRight] = b < 160 ? 1 - Math.abs(b - 80) / 80 : 0;
    const life = this.playing ? 1 : 0.45;
    v[I.yaw] = life * (0.1 * Math.sin(t / 1300) + 0.05 * Math.sin(t / 510));
    v[I.pitch] = life * 0.06 * Math.sin(t / 890) + (this.playing ? 0.05 * this.mouth[0] : 0);
    v[I.roll] = life * 0.05 * Math.sin(t / 1700);
    this.avatar.resize();
    this.avatar.apply(v);
    this.avatar.render();
  }
}
