// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Meeting links. Two browsers that open the same link find each other through public notice boards (board.js),
// which pass on a few short messages and then have no part in the call.
//
// The link ends in #m=<secret>. Browsers never send that part to a website. From the secret both sides
// compute a name to meet under and a key; the messages are encrypted with the key, so a notice board
// can neither read the network addresses in them nor swap the call's encryption keys.

import { Board } from './board.js';

const HELLO_MS = 3000, MAX_TEXT = 30_000;

const b64 = (b) => btoa(String.fromCharCode(...b)).replaceAll('+', '-').replaceAll('/', '_').replace(/=+$/, '');
const unb64 = (s) => Uint8Array.from(atob(s.replaceAll('-', '+').replaceAll('_', '/')), (c) => c.charCodeAt(0));
const random = (n) => b64(crypto.getRandomValues(new Uint8Array(n)));

export const newSecret = () => random(16);
// The secret in a link, or in the bare text of one; null if there is none.
export const secretOf = (text) => /(?:#m=|^\s*)([\w-]{22})\s*$/.exec(text)?.[1] ?? null;

async function derive(secret) {
  const base = await crypto.subtle.importKey('raw', unb64(secret), 'HKDF', false, ['deriveBits', 'deriveKey']);
  const how = (info) => ({ name: 'HKDF', hash: 'SHA-256', salt: new Uint8Array(), info: new TextEncoder().encode('anamnesis meeting ' + info) });
  const name = new Uint8Array(await crypto.subtle.deriveBits(how('name'), base, 128));
  const key = await crypto.subtle.deriveKey(how('key'), base, { name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt']);
  return { name: [...name].map((b) => b.toString(16).padStart(2, '0')).join(''), key };
}

// role: 'host' (made the link) or 'guest'.
// on.guest() -> invite code       host: somebody came
// on.invite(code) -> reply code   guest
// on.reply(code)                  host: the call can start
// on.state('waiting' | 'found'), on.error(Error)
export class Meeting {
  constructor({ secret, role, on, board = {} }) {
    Object.assign(this, { secret, role, on, options: board });
    this.me = random(9); // this visit; a guest who reloads the page gets a new one
    this.work = Promise.resolve();
  }

  async open() {
    Object.assign(this, await derive(this.secret));
    if (this.closed) return;
    this.board = new Board({ ...this.options, watch: this.topic(this.role), on: {
      ready: () => this.ready(),
      message: (x) => { if (!this.closed && x.length <= MAX_TEXT) this.work = this.work.then(() => this.receive(x)).catch((e) => this.fail(e)); },
      fail: () => this.fail('The meeting services cannot be reached. Check the internet connection, or use "Swap codes by hand".'),
    } });
    this.board.open();
  }

  topic(role) { return `anamnesis/${this.name}/${role}`; }

  // Called once for each board that answers.
  ready() {
    if (this.closed || this.found) return;
    if (this.role === 'guest') {
      const hello = () => this.send('hello', '').catch(() => {});
      hello();
      this.asking ||= setInterval(hello, HELLO_MS); // the host may open the page later
    }
    if (!this.visit) this.on.state('waiting');
  }

  // kind and the guest's visit are sealed with the text, so an old message cannot be used again.
  async send(kind, text, visit = this.me) {
    const iv = crypto.getRandomValues(new Uint8Array(12));
    const body = new TextEncoder().encode(JSON.stringify({ kind, visit, text }));
    const c = new Uint8Array(await crypto.subtle.encrypt({ name: 'AES-GCM', iv, additionalData: new TextEncoder().encode(this.role) }, this.key, body));
    if (!this.closed) this.board.pin(this.topic(this.role === 'host' ? 'guest' : 'host'), b64(iv) + '.' + b64(c));
  }

  // Anything that was not sealed with this meeting's key, by the other role, is ignored.
  async unseal(x) {
    try {
      const [iv, c] = x.split('.').map(unb64);
      const from = new TextEncoder().encode(this.role === 'host' ? 'guest' : 'host');
      const m = JSON.parse(new TextDecoder().decode(await crypto.subtle.decrypt({ name: 'AES-GCM', iv, additionalData: from }, this.key, c)));
      return typeof m.kind === 'string' && typeof m.visit === 'string' && typeof m.text === 'string' ? m : null;
    } catch { return null; }
  }

  async receive(x) {
    const m = await this.unseal(x);
    if (!m || this.closed) return;
    if (this.role === 'host') {
      if (m.kind === 'hello' && !(this.done && m.visit === this.visit)) {
        if (m.visit !== this.visit) {
          this.done = false;
          this.visit = m.visit;
          this.on.state('found');
          this.invite = await this.on.guest();
        }
        if (!this.closed) await this.send('invite', this.invite, m.visit);
      } else if (m.kind === 'reply' && m.visit === this.visit && !this.done) {
        this.done = true;
        await this.on.reply(m.text);
      }
    } else if (m.kind === 'invite' && m.visit === this.me && !this.found) {
      this.found = true;
      clearInterval(this.asking);
      this.on.state('found');
      const reply = await this.on.invite(m.text);
      if (!this.closed) await this.send('reply', reply);
    }
  }

  fail(e) {
    if (this.closed) return;
    this.close();
    this.on.error(e instanceof Error ? e : new Error(e));
  }

  close() {
    this.closed = true;
    clearInterval(this.asking);
    this.board?.close();
  }
}
