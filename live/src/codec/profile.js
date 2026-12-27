// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// A profile is the shared "dictionary" of a stream: which channels exist, their ranges,
// just-noticeable differences and speed limits. Sender and receiver both hold every profile,
// so only a 3-bit profile id travels in each packet.

export function makeProfile(id, name, channels) {
  const N = channels.length;
  if (N > 255) throw new Error('a profile may have at most 255 channels');
  const p = {
    id,
    name,
    N,
    names: channels.map((c) => c.name),
    labels: channels.map((c) => c.label || c.name),
    MIN: new Float32Array(N),
    MAX: new Float32Array(N),
    JND: new Float32Array(N),
    MAX_VEL: new Float32Array(N),
    REST: new Float32Array(N),
    maskBytes: Math.ceil(N / 8),
  };
  channels.forEach((c, i) => {
    p.MIN[i] = c.min;
    p.MAX[i] = c.max;
    p.JND[i] = c.jnd;
    p.MAX_VEL[i] = c.maxVel;
    p.REST[i] = c.rest ?? (c.min >= 0 ? c.min : (c.min + c.max) / 2);
  });
  p.quantize = (i, v) => {
    const q = Math.round(((v - p.MIN[i]) / (p.MAX[i] - p.MIN[i])) * 255);
    return q < 0 ? 0 : q > 255 ? 255 : q;
  };
  p.dequantize = (i, q) => p.MIN[i] + (q / 255) * (p.MAX[i] - p.MIN[i]);
  p.clamp = (i, v) => (v < p.MIN[i] ? p.MIN[i] : v > p.MAX[i] ? p.MAX[i] : v);
  p.index = new Map(p.names.map((n, i) => [n, i]));
  return p;
}

const REGISTRY = new Map();
export function registerProfile(p) {
  REGISTRY.set(p.id, p);
  return p;
}
export function getProfile(id) {
  const p = REGISTRY.get(id);
  if (!p) throw new Error('unknown profile ' + id);
  return p;
}
