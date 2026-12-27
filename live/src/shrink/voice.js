// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// The sound of a video as Opus at 8 kb/s, with the browser's own codec, and back.

const RATE = 48000;
const CONFIG = { codec: 'opus', sampleRate: RATE, numberOfChannels: 1 };

// Resolves to Opus packets of 60 ms; none if the video has no sound.
export async function encodeVoice(file, seconds, bitrate = 8000) {
  if (typeof AudioEncoder === 'undefined') return [];
  let sound;
  const ctx = new OfflineAudioContext(1, 1, RATE);
  try { sound = await ctx.decodeAudioData(await file.arrayBuffer()); } catch { return []; }
  const n = Math.min(sound.length, Math.ceil(seconds * RATE)), mono = new Float32Array(n);
  for (let c = 0; c < sound.numberOfChannels; c++) { const x = sound.getChannelData(c); for (let i = 0; i < n; i++) mono[i] += x[i] / sound.numberOfChannels; }
  if (!mono.some((v) => Math.abs(v) > 0.001)) return [];
  const out = [];
  let failed = null;
  const enc = new AudioEncoder({ output: (p) => { const b = new Uint8Array(p.byteLength); p.copyTo(b); out.push(b); }, error: (e) => { failed = e; } });
  enc.configure({ ...CONFIG, bitrate, opus: { frameDuration: 60_000, application: 'voip' } });
  for (let i = 0; i < n; i += RATE) {
    const data = mono.slice(i, i + RATE);
    enc.encode(new AudioData({ format: 'f32-planar', sampleRate: RATE, numberOfFrames: data.length, numberOfChannels: 1, timestamp: Math.round((i / RATE) * 1e6), data }));
  }
  await enc.flush();
  enc.close();
  if (failed) throw failed;
  return out;
}

// Resolves to an AudioBuffer, or null without sound.
export async function decodeVoice(packets, ctx) {
  if (!packets.length || typeof AudioDecoder === 'undefined') return null;
  const parts = [];
  const dec = new AudioDecoder({ output: (d) => { const x = new Float32Array(d.numberOfFrames); d.copyTo(x, { planeIndex: 0, format: 'f32-planar' }); parts.push(x); d.close(); }, error: (e) => console.warn('voice', e) });
  dec.configure(CONFIG);
  packets.forEach((data, i) => dec.decode(new EncodedAudioChunk({ type: 'key', timestamp: i * 60_000, data })));
  await dec.flush();
  dec.close();
  const buf = ctx.createBuffer(1, Math.max(1, parts.reduce((n, p) => n + p.length, 0)), RATE);
  let at = 0;
  for (const p of parts) { buf.copyToChannel(p, 0, at); at += p.length; }
  return buf;
}
