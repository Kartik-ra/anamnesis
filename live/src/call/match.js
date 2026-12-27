// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// How well do two pictures of a face agree? The usual measure for face points: their mean distance, divided by
// the distance between the outer eye corners, so the size of the face does not matter.
// Two different mistakes are kept apart: a face that is a little to the side in the picture (shift), and one
// with another expression, head angle or size (error). The score is about the second.

const LEFT = 33, RIGHT = 263;

// A, B: 478 points (x, y, z) in the same square. A is the truth.
export function compareFaces(A, B) {
  const n = A.length / 3, eyes = Math.hypot(A[LEFT * 3] - A[RIGHT * 3], A[LEFT * 3 + 1] - A[RIGHT * 3 + 1]);
  let mx = 0, my = 0, sum = 0;
  for (let i = 0; i < n; i++) { mx += (B[i * 3] - A[i * 3]) / n; my += (B[i * 3 + 1] - A[i * 3 + 1]) / n; }
  for (let i = 0; i < n; i++) sum += Math.hypot(B[i * 3] - A[i * 3] - mx, B[i * 3 + 1] - A[i * 3 + 1] - my);
  return { error: sum / n / eyes, shift: Math.hypot(mx, my) / eyes };
}

// 100: every point in place. 0: a mean error of 10 % of the eye distance, which face-point papers count as a failure.
export const matchScore = (error) => Math.round(100 * Math.max(0, Math.min(1, 1 - error / 0.1))) || 0;

// The last few checks together: one picture alone says little.
export class Recent {
  constructor(n = 5) { this.n = n; this.list = []; }
  add(v) {
    this.list.push(v);
    if (this.list.length > this.n) this.list.shift();
    return this.mean;
  }
  // Fewer than three pictures, or pictures that disagree widely, are no basis for a number.
  get sure() { return this.list.length >= 3 && Math.max(...this.list) - Math.min(...this.list) <= 40; }
  get mean() {
    return Math.round(this.list.reduce((a, b) => a + b, 0) / this.list.length);
  }
}
