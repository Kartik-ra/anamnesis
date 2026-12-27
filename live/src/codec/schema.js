// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Profile 0, "avatar" (privacy mode): the face described in the vocabulary of expression:
// 51 ARKit-style blendshapes (approximately FACS action units) plus 6 head-pose channels.

import { makeProfile, registerProfile } from './profile.js';

export const BLENDSHAPES = [
  'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight',
  'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight',
  'eyeBlinkLeft', 'eyeBlinkRight',
  'eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight',
  'eyeLookOutLeft', 'eyeLookOutRight', 'eyeLookUpLeft', 'eyeLookUpRight',
  'eyeSquintLeft', 'eyeSquintRight', 'eyeWideLeft', 'eyeWideRight',
  'jawForward', 'jawLeft', 'jawOpen', 'jawRight',
  'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight', 'mouthFrownLeft', 'mouthFrownRight',
  'mouthFunnel', 'mouthLeft', 'mouthLowerDownLeft', 'mouthLowerDownRight',
  'mouthPressLeft', 'mouthPressRight', 'mouthPucker', 'mouthRight',
  'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper',
  'mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight',
  'mouthUpperUpLeft', 'mouthUpperUpRight', 'noseSneerLeft', 'noseSneerRight',
];

export const POSE = ['pitch', 'yaw', 'roll', 'tx', 'ty', 'tz'];
export const CHANNELS = [...BLENDSHAPES, ...POSE];
export const POSE_OFFSET = BLENDSHAPES.length; // 51

// Approximate mapping from ARKit blendshapes to FACS action units, so the stream can be
// read by a person ("AU12 lip-corner puller 0.6" rather than "byte 0x9c").
export const FACS = {
  browInnerUp: 'AU1 inner brow raiser',
  browOuterUpLeft: 'AU2 outer brow raiser (L)', browOuterUpRight: 'AU2 outer brow raiser (R)',
  browDownLeft: 'AU4 brow lowerer (L)', browDownRight: 'AU4 brow lowerer (R)',
  eyeWideLeft: 'AU5 upper lid raiser (L)', eyeWideRight: 'AU5 upper lid raiser (R)',
  cheekSquintLeft: 'AU6 cheek raiser (L)', cheekSquintRight: 'AU6 cheek raiser (R)',
  eyeSquintLeft: 'AU7 lid tightener (L)', eyeSquintRight: 'AU7 lid tightener (R)',
  noseSneerLeft: 'AU9 nose wrinkler (L)', noseSneerRight: 'AU9 nose wrinkler (R)',
  mouthUpperUpLeft: 'AU10 upper lip raiser (L)', mouthUpperUpRight: 'AU10 upper lip raiser (R)',
  mouthSmileLeft: 'AU12 lip corner puller (L)', mouthSmileRight: 'AU12 lip corner puller (R)',
  mouthDimpleLeft: 'AU14 dimpler (L)', mouthDimpleRight: 'AU14 dimpler (R)',
  mouthFrownLeft: 'AU15 lip corner depressor (L)', mouthFrownRight: 'AU15 lip corner depressor (R)',
  mouthLowerDownLeft: 'AU16 lower lip depressor (L)', mouthLowerDownRight: 'AU16 lower lip depressor (R)',
  mouthShrugLower: 'AU17 chin raiser',
  mouthPucker: 'AU18 lip pucker',
  mouthStretchLeft: 'AU20 lip stretcher (L)', mouthStretchRight: 'AU20 lip stretcher (R)',
  mouthFunnel: 'AU22 lip funneler',
  mouthPressLeft: 'AU24 lip pressor (L)', mouthPressRight: 'AU24 lip pressor (R)',
  jawOpen: 'AU26 jaw drop',
  mouthRollLower: 'AU28 lip suck (lower)', mouthRollUpper: 'AU28 lip suck (upper)',
  jawForward: 'AU29 jaw thrust',
  jawLeft: 'AU30 jaw sideways (L)', jawRight: 'AU30 jaw sideways (R)',
  cheekPuff: 'AU34 cheek puff',
  eyeBlinkLeft: 'AU45 blink (L)', eyeBlinkRight: 'AU45 blink (R)',
};

function channelDef(name, i) {
  const ranges = { pitch: [-1, 1], yaw: [-1, 1], roll: [-1, 1], tx: [-25, 25], ty: [-25, 25], tz: [-120, -10] };
  const [min, max] = ranges[name] || [0, 1];
  let jnd;
  if (name.startsWith('eyeBlink')) jnd = 0.1;
  else if (name.startsWith('eyeLook')) jnd = 0.09;
  else if (name === 'jawOpen' || name.startsWith('mouthSmile')) jnd = 0.04;
  else if (i < POSE_OFFSET) jnd = 0.06;
  else if (name === 'tz') jnd = 1.5;
  else if (name === 'tx' || name === 'ty') jnd = 0.6;
  else jnd = 0.014; // ~0.8 degrees of head rotation
  const maxVel = i < POSE_OFFSET ? 12 : name.startsWith('t') ? 60 : 4;
  return { name, label: FACS[name] || name, min, max, jnd, maxVel, rest: name === 'tz' ? -45 : undefined };
}

export const AVATAR = registerProfile(makeProfile(0, 'avatar', CHANNELS.map(channelDef)));

// Backwards-compatible helpers used by the avatar renderer and tests.
export const N_CHANNELS = AVATAR.N;
export const quantize = AVATAR.quantize;
export const dequantize = AVATAR.dequantize;
export const labelOf = (i) => AVATAR.labels[i];
