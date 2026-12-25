// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Profile 1, "photo": the sender's real face, animated from one reference photo.
//
// The receiver holds one photo of the caller and its 478 face-mesh points: the "instrument",
// sent once per contact and cached, like a contact photo. Each packet then carries only:
//   * 6 global channels: a 3-D head rotation (yaw, pitch, roll), scale and 2-D position,
//   * x/y displacement of 45 key points (lips, eyelids, irises, brows, jaw, cheeks), measured
//     after removing the head motion, in units of the eye distance.
// Every other point of the face is interpolated by the receiver.

import { makeProfile, registerProfile } from './profile.js';

// MediaPipe face-mesh indices. Full contours (used for geometry) ...
export const LIP_INNER_UPPER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308];
export const LIP_INNER_LOWER = [95, 88, 178, 87, 14, 317, 402, 318, 324];
export const LIP_OUTER_UPPER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291];
export const LIP_OUTER_LOWER = [146, 91, 181, 84, 17, 314, 405, 321, 375];
export const EYE_R_UPPER = [246, 161, 160, 159, 158, 157, 173];
export const EYE_R_LOWER = [7, 163, 144, 145, 153, 154, 155];
export const EYE_L_UPPER = [466, 388, 387, 386, 385, 384, 398];
export const EYE_L_LOWER = [249, 390, 373, 374, 380, 381, 382];
export const MOUTH_CORNERS = [61, 291, 78, 308];
export const JAW = [152, 148, 377, 172, 397, 136, 365, 149, 378];
export const FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
  152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];

// ... and the points actually transmitted.
export const KEYPOINTS = [
  61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91, // outer lips
  78, 81, 13, 311, 308, 402, 14, 178, // inner lips
  160, 159, 158, 145, // right eye lids
  387, 386, 385, 374, // left eye lids
  468, 473, // irises
  70, 105, 107, 336, 334, 300, // brows
  152, 148, 377, 172, 397, 136, 365, // jaw
  205, 425, // cheeks
];

// Points that barely move with expression: used to measure the rigid head motion.
export const STABLE = [33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 1, 10, 151, 9, 8, 234, 454, 127, 356];

const LIPS = new Set([...LIP_INNER_UPPER, ...LIP_INNER_LOWER, ...LIP_OUTER_UPPER, ...LIP_OUTER_LOWER]);
const keyJnd = (k) => (LIPS.has(k) ? 0.028 : k === 468 || k === 473 ? 0.03 : 0.035);

export const GLOBAL_CHANNELS = 6;
const channels = [
  { name: 'tx', label: 'head x', min: -5, max: 5, jnd: 0.012, maxVel: 6, rest: 0 },
  { name: 'ty', label: 'head y', min: -5, max: 5, jnd: 0.012, maxVel: 6, rest: 0 },
  { name: 'roll', label: 'head roll', min: -0.8, max: 0.8, jnd: 0.012, maxVel: 3, rest: 0 },
  { name: 'logScale', label: 'head distance', min: -0.8, max: 0.8, jnd: 0.012, maxVel: 2, rest: 0 },
  { name: 'yaw', label: 'head turn', min: -0.9, max: 0.9, jnd: 0.014, maxVel: 3, rest: 0 },
  { name: 'pitch', label: 'head nod', min: -0.9, max: 0.9, jnd: 0.014, maxVel: 3, rest: 0 },
];
for (const k of KEYPOINTS) {
  for (const axis of ['x', 'y']) {
    channels.push({ name: `p${k}${axis}`, label: `point ${k} ${axis}`, min: -0.6, max: 0.6, jnd: keyJnd(k), maxVel: 10, rest: 0 });
  }
}

export const PHOTO = registerProfile(makeProfile(1, 'photo', channels));
