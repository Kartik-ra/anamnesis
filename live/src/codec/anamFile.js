// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Reads an .anam file in the browser: its parts, its words and events, its checksum and its signature.
// The same rules as genai/anam.py and genai/sign.py.

const CONTEXT = new TextEncoder().encode('anamnesis file v2\0');
const text = (b) => new TextDecoder().decode(b);
const inflate = async (b) => text(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());

export function chunks(b) {
  if (b.length < 5 || text(b.slice(0, 4)) !== 'ANAM') throw new Error('not an .anam file');
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength), out = [];
  for (let pos = 5; pos < b.length;) {
    if (pos + 8 > b.length) throw new Error('the file is cut off');
    const n = dv.getUint32(pos + 4, true);
    if (pos + 8 + n > b.length) throw new Error('the file is cut off');
    out.push({ tag: text(b.slice(pos, pos + 4)), at: pos, data: b.slice(pos + 8, pos + 8 + n) });
    pos += 8 + n;
  }
  return out;
}

export async function readAnam(b) {
  const parts = chunks(b), get = (t) => parts.find((c) => c.tag === t)?.data;
  const meta = JSON.parse(text(get('META')));
  const words = [];
  if (get('WORD')) {
    const [w, times] = JSON.parse(await inflate(get('WORD')));
    let last = 0;
    w.forEach((x, i) => { const a = last + times[2 * i]; last = a + times[2 * i + 1]; words.push({ w: x, t0: a / 100, t1: last / 100 }); });
  }
  const events = get('EVNT') ? JSON.parse(await inflate(get('EVNT'))).map(([t0, t1, what]) => ({ t0, t1, what })) : [];
  return { meta, words, events, seconds: meta.frames / meta.fps, bytes: b.length, sizes: parts.map((c) => ({ tag: c.tag, bytes: c.data.length + 8 })) };
}

// 'invalid' (changed or damaged), 'unsigned' or 'intact' with the signer's public key.
// A key inside a file proves only that nothing changed since that key signed it, not whose key it is.
export async function verifyAnam(b) {
  let parts;
  try { parts = chunks(b); } catch (e) { return { status: 'invalid', why: e.message }; }
  const hash = parts.at(-1);
  if (hash?.tag !== 'HASH') return { status: 'invalid', why: 'the file is cut off' };
  const sum = new Uint8Array(await crypto.subtle.digest('SHA-256', b.slice(0, hash.at))).slice(0, 16);
  if (!sum.every((x, i) => x === hash.data[i])) return { status: 'invalid', why: 'the checksum does not match: something in the file was changed' };
  const sign = parts.at(-2);
  if (sign?.tag !== 'SIGN') return { status: 'unsigned', why: 'intact, but nobody signed it' };
  const body = b.slice(0, sign.at), msg = new Uint8Array(CONTEXT.length + body.length);
  msg.set(CONTEXT);
  msg.set(body, CONTEXT.length);
  const pub = sign.data.slice(0, 32);
  let ok;
  try {
    const key = await crypto.subtle.importKey('raw', pub, { name: 'Ed25519' }, false, ['verify']);
    ok = await crypto.subtle.verify({ name: 'Ed25519' }, key, sign.data.slice(32), msg);
  } catch { return { status: 'unsigned', why: 'checksum fits; this browser cannot check Ed25519 signatures' }; }
  const id = [...pub].map((x) => x.toString(16).padStart(2, '0')).join('');
  return ok ? { status: 'intact', key: id } : { status: 'invalid', why: 'the signature does not match: the file was changed after signing' };
}

// Someone clever changes a byte and then repairs the checksum: only the signature can catch that.
export async function forge(b, at) {
  const out = b.slice(), hash = chunks(b).at(-1);
  out[at] ^= 1;
  out.set(new Uint8Array(await crypto.subtle.digest('SHA-256', out.slice(0, hash.at))).slice(0, 16), hash.at + 8);
  return out;
}

export function search({ words, events }, query) {
  const q = query.toLowerCase().trim().split(/\s+/).filter(Boolean), n = q.length, hits = [];
  if (!n) return hits;
  for (let i = 0; i + n <= words.length; i++) {
    const run = words.slice(i, i + n).map((w) => w.w).join(' ');
    if (run.toLowerCase().includes(q.join(' '))) hits.push({ t0: words[i].t0, what: words.slice(Math.max(0, i - 3), i + n + 4).map((w) => w.w).join(' '), kind: 'said' });
  }
  for (const e of events) if (e.what.toLowerCase().includes(q.join(' '))) hits.push({ t0: e.t0, what: e.what, kind: 'did' });
  return hits.sort((a, b) => a.t0 - b.t0);
}
