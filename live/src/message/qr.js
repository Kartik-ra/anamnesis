// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// QR code encoder (ISO/IEC 18004): byte mode, error correction level L, versions 1 to 40.
// Written here so the page needs no extra package. qrMatrix(bytes) -> square array of 0/1 rows.

const EC_LEN = [7, 10, 15, 20, 26, 18, 20, 24, 30, 18, 20, 24, 26, 30, 22, 24, 28, 30, 28, 28, 28, 28, 30, 30, 26, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30];
const BLOCKS = [1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 4, 6, 6, 6, 6, 7, 8, 8, 9, 9, 10, 12, 12, 12, 13, 14, 15, 16, 17, 18, 19, 19, 20, 21, 22, 24, 25];

const EXP = new Uint8Array(512), LOG = new Uint8Array(256);
for (let i = 0, x = 1; i < 255; i++) {
  EXP[i] = EXP[i + 255] = x;
  LOG[x] = i;
  x = (x << 1) ^ (x & 128 ? 0x11d : 0);
}
const mul = (a, b) => (a && b ? EXP[LOG[a] + LOG[b]] : 0);

function errorBytes(data, n) {
  let gen = [1];
  for (let i = 0; i < n; i++) {
    const next = new Array(gen.length + 1).fill(0);
    gen.forEach((g, k) => { next[k] ^= g; next[k + 1] ^= mul(g, EXP[i]); });
    gen = next;
  }
  const rem = new Array(n).fill(0);
  for (const d of data) {
    const f = d ^ rem.shift();
    rem.push(0);
    for (let k = 0; k < n; k++) rem[k] ^= mul(gen[k + 1], f);
  }
  return rem;
}

function alignment(v) {
  if (v === 1) return [];
  const n = Math.floor(v / 7) + 2, size = v * 4 + 17;
  const step = v === 32 ? 26 : Math.ceil((v * 4 + 4) / (n * 2 - 2)) * 2;
  const out = [6];
  for (let p = size - 7; out.length < n; p -= step) out.splice(1, 0, p);
  return out;
}

function rawModules(v) {
  let n = (16 * v + 128) * v + 64;
  if (v >= 2) {
    const a = Math.floor(v / 7) + 2;
    n -= (25 * a - 10) * a - 55;
    if (v >= 7) n -= 36;
  }
  return n;
}
const totalBytes = (v) => rawModules(v) >> 3;
const dataBytes = (v) => totalBytes(v) - EC_LEN[v - 1] * BLOCKS[v - 1];
export const capacity = (v) => dataBytes(v) - (v < 10 ? 2 : 3);

const MASKS = [
  (r, c) => (r + c) % 2, (r) => r % 2, (r, c) => c % 3, (r, c) => (r + c) % 3,
  (r, c) => ((r >> 1) + Math.floor(c / 3)) % 2, (r, c) => ((r * c) % 2) + ((r * c) % 3),
  (r, c) => (((r * c) % 2) + ((r * c) % 3)) % 2, (r, c) => (((r + c) % 2) + ((r * c) % 3)) % 2,
];

function penalty(m) {
  const n = m.length;
  let p = 0, dark = 0;
  for (const at of [(i, j) => m[i][j], (i, j) => m[j][i]]) {
    for (let i = 0; i < n; i++) {
      let run = 0, last = -1, bits = 0;
      for (let j = 0; j < n; j++) {
        const x = at(i, j);
        if (x === last) { run++; if (run === 5) p += 3; else if (run > 5) p++; } else { last = x; run = 1; }
        bits = ((bits << 1) | x) & 0x7ff;
        if (j >= 10 && (bits === 0x5d0 || bits === 0x05d)) p += 40;
      }
    }
  }
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    dark += m[r][c];
    if (r && c && m[r][c] === m[r - 1][c] && m[r][c] === m[r][c - 1] && m[r][c] === m[r - 1][c - 1]) p += 3;
  }
  return p + Math.floor(Math.abs(dark * 20 - n * n * 10) / (n * n)) * 10;
}

export function qrMatrix(bytes) {
  let v = 1;
  while (v <= 40 && capacity(v) < bytes.length) v++;
  if (v > 40) throw new Error('too long for one QR code');

  // Mode, length, data, terminator, padding.
  const bits = [];
  const put = (x, n) => { for (let i = n - 1; i >= 0; i--) bits.push((x >> i) & 1); };
  put(4, 4);
  put(bytes.length, v < 10 ? 8 : 16);
  for (const b of bytes) put(b, 8);
  const want = dataBytes(v) * 8;
  put(0, Math.min(4, want - bits.length));
  while (bits.length % 8) bits.push(0);
  for (let pad = 0xec; bits.length < want; pad ^= 0xec ^ 0x11) put(pad, 8);
  const data = [];
  for (let i = 0; i < bits.length; i += 8) data.push(parseInt(bits.slice(i, i + 8).join(''), 2));

  // Split into blocks, add error correction, interleave.
  const nb = BLOCKS[v - 1], ec = EC_LEN[v - 1], raw = totalBytes(v), short = Math.floor(raw / nb), nShort = nb - (raw % nb);
  const blocks = [];
  for (let i = 0, k = 0; i < nb; i++) {
    const n = short - ec + (i < nShort ? 0 : 1), d = data.slice(k, k + n);
    k += n;
    blocks.push([d, errorBytes(d, ec)]);
  }
  const code = [];
  for (let i = 0; i <= short - ec; i++) for (const [d] of blocks) if (i < d.length) code.push(d[i]);
  for (let i = 0; i < ec; i++) for (const [, e] of blocks) code.push(e[i]);

  // Fixed patterns.
  const n = v * 4 + 17;
  const m = Array.from({ length: n }, () => new Array(n).fill(0)), fixed = Array.from({ length: n }, () => new Array(n).fill(0));
  const set = (r, c, x) => { if (r >= 0 && c >= 0 && r < n && c < n) { m[r][c] = x ? 1 : 0; fixed[r][c] = 1; } };
  for (let i = 0; i < n; i++) { set(6, i, i % 2 === 0); set(i, 6, i % 2 === 0); }
  for (const [r0, c0] of [[3, 3], [3, n - 4], [n - 4, 3]])
    for (let r = -4; r <= 4; r++) for (let c = -4; c <= 4; c++) { const d = Math.max(Math.abs(r), Math.abs(c)); set(r0 + r, c0 + c, d !== 2 && d !== 4); }
  const al = alignment(v), last = al.length - 1;
  al.forEach((r0, i) => al.forEach((c0, j) => {
    if ((i === 0 && j === 0) || (i === 0 && j === last) || (i === last && j === 0)) return;
    for (let r = -2; r <= 2; r++) for (let c = -2; c <= 2; c++) set(r0 + r, c0 + c, Math.max(Math.abs(r), Math.abs(c)) !== 1);
  }));
  const format = (mask) => {
    const d = (1 << 3) | mask; // level L is 01
    let rem = d;
    for (let i = 0; i < 10; i++) rem = (rem << 1) ^ ((rem >> 9) * 0x537);
    const f = ((d << 10) | rem) ^ 0x5412, bit = (i) => (f >> i) & 1;
    for (let i = 0; i <= 5; i++) set(i, 8, bit(i));
    set(7, 8, bit(6)); set(8, 8, bit(7)); set(8, 7, bit(8));
    for (let i = 9; i < 15; i++) set(8, 14 - i, bit(i));
    for (let i = 0; i < 8; i++) set(8, n - 1 - i, bit(i));
    for (let i = 8; i < 15; i++) set(n - 15 + i, 8, bit(i));
    set(n - 8, 8, 1);
  };
  format(0);
  if (v >= 7) {
    let rem = v;
    for (let i = 0; i < 12; i++) rem = (rem << 1) ^ ((rem >> 11) * 0x1f25);
    const f = (v << 12) | rem;
    for (let i = 0; i < 18; i++) { const a = n - 11 + (i % 3), b = Math.floor(i / 3), x = (f >> i) & 1; set(a, b, x); set(b, a, x); }
  }

  // Data in the zigzag, then the mask with the lowest penalty.
  let k = 0;
  for (let right = n - 1; right >= 1; right -= 2) {
    if (right === 6) right = 5;
    for (let vert = 0; vert < n; vert++) for (let j = 0; j < 2; j++) {
      const c = right - j, r = ((right + 1) & 2) === 0 ? n - 1 - vert : vert;
      if (!fixed[r][c] && k < code.length * 8) { m[r][c] = (code[k >> 3] >> (7 - (k & 7))) & 1; k++; }
    }
  }
  const flip = (mask) => { for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) if (!fixed[r][c] && MASKS[mask](r, c) === 0) m[r][c] ^= 1; };
  let best = 0, low = Infinity;
  for (let q = 0; q < 8; q++) {
    flip(q); format(q);
    const p = penalty(m);
    if (p < low) { low = p; best = q; }
    flip(q);
  }
  flip(best); format(best);
  return m;
}

export function drawQr(canvas, text) {
  const m = qrMatrix(new TextEncoder().encode(text)), n = m.length, s = Math.max(3, Math.floor(560 / (n + 8)));
  canvas.width = canvas.height = (n + 8) * s;
  const g = canvas.getContext('2d');
  g.fillStyle = '#fff';
  g.fillRect(0, 0, canvas.width, canvas.height);
  g.fillStyle = '#0C2744';
  m.forEach((row, r) => row.forEach((x, c) => x && g.fillRect((c + 4) * s, (r + 4) * s, s, s)));
  return n;
}
