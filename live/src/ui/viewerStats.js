// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// One number per person first, then the mean over people: answers of one person are not independent of each other.
// Two-sided 95 % t quantiles for 1..30 degrees of freedom; 1.96 beyond.
const T = [12.71, 4.3, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23, 2.2, 2.18, 2.16, 2.14, 2.13, 2.12, 2.11, 2.1, 2.09, 2.09, 2.08, 2.07, 2.07, 2.06, 2.06, 2.06, 2.05, 2.05, 2.05, 2.04];
const avg = (a) => a.reduce((x, y) => x + y, 0) / a.length;

export function interval(perPerson, min, max) {
  const v = perPerson.filter((x) => Number.isFinite(x)), n = v.length;
  if (!n) return null;
  const mean = avg(v);
  if (n === 1) return { n, mean, low: min, high: max };
  const half = ((T[n - 2] || 1.96) * Math.sqrt(v.reduce((s, x) => s + (x - mean) ** 2, 0) / (n - 1))) / Math.sqrt(n);
  return { n, mean, low: Math.max(min, mean - half), high: Math.min(max, mean + half) };
}

export function summarise(viewers) {
  const each = (f) => viewers.map((v) => { const a = f(v); return a.length ? avg(a) : NaN; });
  const quality = (shown) => interval(each((v) => v.single.filter((x) => x.shown === shown).map((x) => x.quality)), 1, 5);
  const camera = (shown) => interval(each((v) => v.single.filter((x) => x.shown === shown).map((x) => (x.guess === 'camera' ? 1 : 0))), 0, 1);
  return {
    people: viewers.length,
    qualityCamera: quality('camera'),
    qualityAnamnesis: quality('computer'),
    anamnesisTakenForCamera: camera('computer'),
    cameraTakenForCamera: camera('camera'),
    pairWrong: interval(each((v) => v.pair.map((x) => (x.right ? 0 : 1))), 0, 1),
  };
}
