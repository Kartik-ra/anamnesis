// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// A phone in a hand never holds still, and people lean in and out. Moving a drawn head far from where the key photo has it
// leaves traces of the old one, so the square that is read goes along with the face, as video stabilisation does.
// Small movements stay in the picture: the square moves only when the face leaves a free zone around its place.
export const FREE = 0.16, FREE_SIZE = 0.07; // in eye distances, and as a logarithm of the size

const zone = (at, x, free) => Math.max(x - free, Math.min(x + free, at));

// tight: for the bent photo, whose background shows a halo as soon as the head leaves its place.
// at: [x, y, size] so far. v: the position numbers of the photo profile (0 x, 1 y, 3 size).
export function follow(at, v, tight = false) {
  const k = tight ? 0.2 : 1;
  return [zone(at[0], v[0], k * FREE), zone(at[1], v[1], k * FREE), zone(at[2], v[3], k * FREE_SIZE)];
}

// The square of the key photo, moved with the face. mu: the middle of the face in the photo, iod: its eye distance.
export function followedBox(box, at, mu, iod) {
  const s = Math.exp(at[2]);
  return { x: mu[0] + (box.x - mu[0]) * s + at[0] * iod, y: mu[1] + (box.y - mu[1]) * s + at[1] * iod, side: box.side * s };
}

// The position numbers as they are inside the moved square.
export function steadied(v, at) {
  const o = Float32Array.from(v);
  o[0] -= at[0];
  o[1] -= at[1];
  o[3] -= at[2];
  return o;
}
