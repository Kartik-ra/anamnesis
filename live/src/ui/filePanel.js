// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// "Open the file": search a recorded .anam without decoding any video, and try to forge it.
import { asset } from '../base.js';
import { chunks, forge, readAnam, search, verifyAnam } from '../codec/anamFile.js';

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => Object.assign(document.createElement(tag), { className: cls || '', textContent: text ?? '' });
const NAMES = { META: 'settings', PHOT: 'key photos', MOTN: 'head and face motion', VOIC: 'voice', WORD: 'words', EVNT: 'events', SIGN: 'signature', HASH: 'checksum' };

export async function initFilePanel(url = asset('demo/talk.anam')) {
  let bytes, info;
  try {
    const r = await fetch(url);
    bytes = new Uint8Array(await r.arrayBuffer());
    info = await readAnam(bytes);
  } catch { return; }
  $('fileSize').textContent = `${(bytes.length / 1000).toFixed(1)} kB for ${info.seconds.toFixed(0)} s of video with sound`;

  const bar = $('fileBar'), key = $('fileKey');
  for (const { tag, bytes: n } of info.sizes) {
    const share = n / bytes.length;
    const seg = el('i', `part-${tag.toLowerCase()}`);
    seg.style.flexGrow = n;
    seg.title = `${NAMES[tag] || tag}: ${n} bytes`;
    bar.append(seg);
    if (share > 0.015) key.append(el('span', `part-${tag.toLowerCase()}`, `${NAMES[tag] || tag} ${(n / 1000).toFixed(1)} kB`));
  }

  // Search: words and events only. The video next to it jumps to the moment.
  const box = $('fileQuery'), out = $('fileHits');
  const go = (t) => {
    const tab = document.querySelector('.genai-tabs button');
    if (!tab.classList.contains('on')) tab.click();
    const v = $('genaiVideo'), seek = () => { v.currentTime = Math.max(0, t - 0.3); v.play().catch(() => {}); };
    if (v.readyState >= 1) seek(); else v.addEventListener('loadedmetadata', seek, { once: true });
    v.scrollIntoView({ behavior: 'smooth', block: 'center' });
  };
  const look = () => {
    const t = performance.now(), hits = search(info, box.value), ms = performance.now() - t;
    out.replaceChildren(...hits.slice(0, 6).map((h) => {
      const b = el('button', 'hit');
      b.append(el('b', '', `${h.t0.toFixed(1)} s`), ` ${h.kind === 'did' ? 'face: ' : ''}${h.what}`);
      b.onclick = () => go(h.t0);
      return b;
    }));
    $('fileFound').textContent = box.value.trim() ? `${hits.length} moment${hits.length === 1 ? '' : 's'} in ${ms.toFixed(1)} ms, without decoding any video` : '';
  };
  box.addEventListener('input', look);
  const common = [...new Set(info.words.map((w) => w.w.replace(/[^\p{L}]/gu, '').toLowerCase()).filter((w) => w.length > 5))].slice(0, 3);
  for (const w of [...common, ...new Set(info.events.map((e) => e.what))].slice(0, 5)) {
    const b = el('button', '', w);
    b.onclick = () => { box.value = w; look(); };
    $('fileTry').append(b);
  }

  // Forgery test on a copy in memory.
  const say = (r) => {
    const s = $('sealState');
    s.className = `seal ${r.status}`;
    s.textContent = { intact: 'Genuine: unchanged since it was signed', invalid: 'Forged: rejected', unsigned: 'Not signed' }[r.status];
    $('sealWhy').textContent = r.status === 'intact' ? `Ed25519 signature checked in this browser · key ${r.key.slice(0, 16)}…` : r.why;
  };
  const voice = chunks(bytes).find((c) => c.tag === 'VOIC');
  $('sealCheck').onclick = async () => say(await verifyAnam(bytes));
  $('sealForge').onclick = async () => {
    const at = voice.at + 8 + 200 + Math.floor(Math.random() * (voice.data.length - 400));
    say(await verifyAnam(await forge(bytes, at)));
    $('sealWhy').textContent += ` (one bit of the voice, byte ${at}, was flipped and the checksum repaired)`;
  };
  say(await verifyAnam(bytes));
  $('filePanel').hidden = false;
}
