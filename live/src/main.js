// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Anamnesis Live: wires sender, simulated link, semantic receiver and the pixel-call baseline.

import * as THREE from 'three';
import { loadToonNet, stylize, toonNetBackend } from './render/toonNet.js';
import { FaceTracker, avatarValues, syntheticFace } from './capture/face.js';
import { SemanticEncoder } from './codec/encoder.js';
import { SemanticDecoder } from './codec/decoder.js';
import { AVATAR, BLENDSHAPES, POSE_OFFSET, labelOf } from './codec/schema.js';
import { PHOTO, KEYPOINTS, GLOBAL_CHANNELS, STABLE } from './codec/photoProfile.js';
import { PhotoModel } from './codec/photoModel.js';
import { MAX_SAMPLES, ADD_DISTANCE, nearestSample, quantizeValues } from './codec/samples.js';
import { SampleTransfer } from './net/sampleTransfer.js';
import { FaceVideo, bestCodec, codecName } from './net/faceVideo.js';
import { VoiceStyle } from './capture/voice.js';
import { T_I_FULL, T_TEXT } from './codec/packet.js';
import { SimulatedLink, HEADER_MODELS } from './net/channel.js';
import { PixelCall } from './net/pixelcall.js';
import { AvatarRenderer } from './render/avatar.js';
import { PhotoRenderer } from './render/photoRenderer.js';
import { ClayAvatar } from './render/clay.js';
import { FilmAvatar, characters } from './render/film.js';
import { initFilePanel } from './ui/filePanel.js';
import { initMessagePanel } from './ui/messagePanel.js';
import { measureLook, encodeLook, decodeLook } from './capture/faceLook.js';
import { personMask, cutout, cleanPlate, bodyLayer, blurBackground } from './render/compose.js';
import { CaptionSender, makeTranslator } from './speech/captions.js';
import { initBlind, initVoice } from './ui/blind.js';
import { initLadder, initGenaiTabs } from './ui/ladder.js';
initBlind();
initVoice();
initLadder();
initGenaiTabs();
import { BitrateChart } from './ui/chart.js';

const $ = (id) => document.getElementById(id);
const TYPICAL_CALL_BPS = 500_000;

// ---- pipeline objects -----------------------------------------------------------------
const linkA = new SimulatedLink({ seed: 11 });
const linkP = new SimulatedLink({ seed: 11 });
linkA.maxQueueMs = 300; // a live call should drop, not queue, when the link is overloaded
const encoder = new SemanticEncoder({ profile: PHOTO });
const decoder = new SemanticDecoder();
const avatar = new AvatarRenderer($('avatarCanvas'), { styled: true });
// Avatar look: chosen by hand, or from the sender's voice pitch (one byte, sent once it is known).
// The cartoon avatar's look comes from the sender's face (14 bytes, sent once); the 3D head's
// from the face too, or from the voice pitch until the face look has arrived. The receiver's
// menu always overrides the automatic male/female estimate.
// The film-style characters are drawn pictures; without them (files missing) a modelled one takes over.
const filmCast = await characters().then((m) => m.characters, () => []);
const hasFilm = filmCast.length > 0;
const cartoon = hasFilm ? new FilmAvatar($('cartoonCanvas')) : new ClayAvatar($('cartoonCanvas'));
let receivedLook = null; // receiver: the decoded look bytes
const autoStyle = () => (receivedLook ? (receivedLook.gender === 2 ? 'feminine' : 'masculine') : voice.style || 'masculine');
function applyStyle() {
  const v = $('avatarStyle').value;
  avatar.setStyle(v === 'auto' ? autoStyle() : v);
  if (hasFilm) cartoon.chosen = v; // a character's name, or auto / masculine / feminine, which match none
  if (receivedLook) cartoon.setLook({ ...receivedLook, gender: v === 'feminine' ? 2 : v === 'masculine' ? 1 : receivedLook.gender });
}
initFilePanel();
const messages = hasFilm ? initMessagePanel(() => senderLook) : ($('message').hidden = true, null);
const voice = new VoiceStyle((style, hz) => {
  if ($('avatarStyle').value === 'auto' && !receivedLook) avatar.setStyle(style);
  $('styleLabel').title = `voice pitch ~${Math.round(hz)} Hz → ${style}`;
});
$('avatarStyle').addEventListener('change', applyStyle);
if (hasFilm) {
  const names = { m_short: 'Short hair', m_beard: 'Short hair, beard', m_curly: 'Curly hair', m_beard2: 'Full beard', f_long: 'Long wavy hair', f_long2: 'Long black hair', f_bun: 'Two buns', f_medium: 'Shoulder-length hair' };
  const group = Object.assign(document.createElement('optgroup'), { label: 'Choose a character' });
  for (const c of filmCast) group.append(new Option(names[c.id.replace(/_[^_]*$/, '')] || c.id, c.id));
  $('avatarStyle').append(group);
}
let audioCtx = null;
function listenTo(makeNode) {
  try {
    audioCtx = audioCtx || new AudioContext();
    audioCtx.resume();
    voice.start(audioCtx, makeNode(audioCtx));
  } catch (e) {
    console.warn('voice pitch unavailable', e);
  }
}
const photo = new PhotoRenderer($('photoCanvas'));
const blurOn = () => $('blurBg').checked;
let bgMask = null, bgMaskAt = 0, bgMaskBusy = false;
const pixel = new PixelCall($('pixelCanvas'), linkP);
const chart = new BitrateChart($('chart'), [{ color: '#1B6FB8' }, { color: '#D9601A' }]);
avatar.load().catch((e) => console.error('avatar load failed', e));

let lastPacket = null;
let faceVideo = null; // enhancement layer (real face pixels), created when the call starts
let faceNew = null;
const shapeHistory = [];
const shapeAt = (t) => {
  let best = null;
  for (const h of shapeHistory) if (!best || Math.abs(h.t - t) < Math.abs(best.t - t)) best = h;
  return best && Math.abs(best.t - t) < 400 ? best.values : null;
};
linkA.onDeliver = (pkt, size, now) => {
  if (pkt.face) return faceVideo && faceVideo.receive(pkt);
  if (pkt.look) {
    if (pkt.epoch !== lookEpoch) return; // from before the last source switch or call
    receivedLook = decodeLook(pkt.look);
    applyStyle();
    return;
  }
  if (!(pkt instanceof Uint8Array)) return (pkt.sample && pkt.sample.bg ? bgTransfer : transfer).receive(pkt); // a picture chunk
  const p = decoder.onPacket(pkt, now);
  if (p.type !== T_TEXT) {
    lastPacket = { bytes: pkt, p };
    // Remember the face shape the motion stream described at each sender instant: a face
    // video picture is later animated from the shape it was taken with to the current one.
    if (decoder.anchor) {
      shapeHistory.push({ t: decoder.anchor.ts, values: Float32Array.from(decoder.predictor.value) });
      if (shapeHistory.length > 80) shapeHistory.shift();
    }
  }
};

// Idle motion while the link is silent (dead-reckoning mode only): breathe and blink.
const UPPER_LIDS = [160, 159, 158, 387, 386, 385].map((k) => GLOBAL_CHANNELS + 2 * KEYPOINTS.indexOf(k) + 1);
decoder.idle = (profile, target, localMs) => {
  const s = localMs / 1000;
  const phase = s % 3.7;
  const blink = phase < 0.15 ? Math.sin((phase / 0.15) * Math.PI) : 0;
  if (profile === AVATAR) {
    target[8] = Math.max(target[8], blink);
    target[9] = Math.max(target[9], blink);
    target[POSE_OFFSET] += 0.015 * Math.sin(s * 1.6);
  } else {
    for (const c of UPPER_LIDS) target[c] += 0.07 * blink;
    target[5] += 0.012 * Math.sin(s * 1.6);
  }
};

// ---- controls ---------------------------------------------------------------------------
const capBps = () => 500 * Math.pow(10, (+$('cap').value / 100) * 3.6); // 0.5 kb/s .. 2 Mb/s
const targetBps = () => 300 * Math.pow(10, (+$('target').value / 100) * 2); // 0.3 .. 30 kb/s
// Never aim above 70 % of what the link can carry: queues are what make calls lag.
// Bandwidth plan: the motion (base) layer gets about a quarter of the link, the face video
// most of the rest, and face samples only what is left over.
const faceOn = () => faceVideo && faceVideo.enabled && look === 'photo';
// The film-style cartoon uses the photo pipeline, with a cartoon of the key photo in place of the photo.
const photoLike = () => look === 'photo' || look === 'toon';
const effectiveTarget = () => Math.max(800, Math.min(targetBps(), (faceOn() ? 0.2 : 0.7) * linkA.capacityBps));
const fmtBps = (b) => (b >= 1e6 ? (b / 1e6).toFixed(2) + ' Mb/s' : b >= 1e3 ? (b / 1e3).toFixed(b >= 1e4 ? 0 : 1) + ' kb/s' : Math.round(b) + ' b/s');

for (const [k, v] of Object.entries(HEADER_MODELS)) $('headers').add(new Option(v.label, k));
$('headers').value = 'rohc';

function applyControls() {
  for (const link of [linkA, linkP]) {
    link.capacityBps = capBps();
    link.lossRate = +$('loss').value / 100;
    link.latencyMs = +$('lat').value;
    link.bursty = $('bursty').checked;
    link.header = $('headers').value;
  }
  pixel.setBitrate(capBps());
  const mode = +$('mode').value;
  if (mode !== encoder.mode) encoder.setMode(mode);
  if (!$('autoRate').checked) encoder.detail = Math.pow(10, +$('detail').value / 100);
  $('capOut').textContent = fmtBps(capBps());
  $('lossOut').textContent = $('loss').value + ' %';
  $('latOut').textContent = $('lat').value + ' ms';
  $('detailOut').textContent = '× ' + encoder.detail.toFixed(2) + ' JND';
  $('targetOut').textContent = fmtBps(effectiveTarget());
  $('hzOut').textContent = $('hz').value + ' Hz';
  $('detail').disabled = $('autoRate').checked;
}
document.querySelectorAll('.controls input, .controls select').forEach((el) => el.addEventListener('input', applyControls));
applyControls();

// ---- what the receiver shows --------------------------------------------------------------
let look = $('look').value;
function setLook(v) {
  look = v;
  $('photoCanvas').hidden = !photoLike();
  $('avatarCanvas').hidden = look !== 'avatar';
  $('cartoonCanvas').hidden = look !== 'cartoon';
  $('styleLabel').hidden = look === 'photo';
  $('retakeBtn').hidden = !photoLike() || !running;
  encoder.setProfile(photoLike() ? PHOTO : AVATAR);
  if (running && photoLike()) $('retakeBtn').click(); // a new first picture: real or cartoon
  latest = null;
  requestAnimationFrame(() => (photoLike() ? photo.resize() : look === 'avatar' ? avatar.resize() : cartoon.resize()));
}
$('look').addEventListener('change', () => setLook($('look').value));
$('blurBg').addEventListener('change', () => {
  bgMask = null;
  // A new first picture, so the receiver's background matches the setting.
  if (running && photoLike()) $('retakeBtn').click();
});

// ---- identity and face samples -----------------------------------------------------------
// First contact: one full camera picture (in a real call, sent once and cached like a contact
// photo). After that, new face samples are learned during the call, in spare bandwidth only.
let identity = null; // sender state: { model, W, H, sent: [{values}], epoch, ... }
let receiverBase = null; // receiver: the decoded first picture
let epoch = 0;
let wantIdentityAt = 0;
const snapCanvas = document.createElement('canvas'); // the exact frame the tracker last analysed
const transfer = new SampleTransfer(linkA, (s) => installSample(s));
// Uncovered background (as in video codecs' long-term reference): when the caller moves, the sender
// sees parts of the room that were hidden behind them in the first picture and sends each part once.
const bgTransfer = new SampleTransfer(linkA, (s) => installBackground(s));
const GRID_W = 64, GRID_H = 48;

const toFrame = (L, W, H) => {
  const out = new Float32Array(L.length);
  for (let i = 0; i < L.length; i += 3) {
    out[i] = L[i] * W;
    out[i + 1] = L[i + 1] * H;
    out[i + 2] = L[i + 2] * W;
  }
  return out;
};
const xyOf = (L3) => {
  const out = new Float32Array((L3.length / 3) * 2);
  for (let i = 0, j = 0; i < L3.length; i += 3, j += 2) {
    out[j] = Math.round(L3[i] * 4) / 4; // sent as quarter-pixel integers
    out[j + 1] = Math.round(L3[i + 1] * 4) / 4;
  }
  return out;
};
const jpeg = (canvas, q) => new Promise((res) => canvas.toBlob(res, 'image/jpeg', q));

// The film-style cartoon helper (genai/toon.py serve) runs on the sender's own machine.
const TOON_URL = `http://127.0.0.1:${new URLSearchParams(location.search).get('toonPort') || 8790}/toon`; // ?toonPort= for testing
async function toonify(canvas) {
  try {
    const blob = await jpeg(canvas, 0.92);
    const res = await fetch(TOON_URL, { method: 'POST', body: blob, headers: { 'Content-Type': 'image/jpeg', 'X-Hint': toonHint() } });
    if (!res.ok) return null;
    return await createImageBitmap(await res.blob());
  } catch {
    return null;
  }
}
// A few words about the person for the image model, from the look measured on this device.
function toonHint() {
  const L = senderLook;
  const sel = $('avatarStyle').value;
  const gender = sel === 'feminine' ? 2 : sel === 'masculine' ? 1 : filmCast.find((c) => c.id === sel)?.gender ?? L?.gender;
  const fem = gender === 2, male = gender === 1;
  const words = [fem ? 'young woman' : male ? 'young man' : 'young person'];
  if (L && L.beard >= 0.6) words.push('with a short beard and moustache');
  words.push('closed mouth, calm neutral expression');
  return words.join(', ');
}

let identityPending = false;
let toonSince = 0; // when the sender started making the cartoon (0: not making one)
async function startIdentity(r) {
  if (identityPending) return;
  identityPending = true;
  try {
    await makeIdentity(r);
  } finally {
    identityPending = false;
  }
}

async function makeIdentity(r) {
  const call = epoch;
  const W = r.width, H = r.height;
  const L3 = toFrame(r.landmarks, W, H);
  const model = new PhotoModel(L3, W, H);
  const frame = document.createElement('canvas');
  frame.width = W;
  frame.height = H;
  frame.getContext('2d').drawImage(snapCanvas, 0, 0);
  // Background blur (sender option): the room is blurred before the first picture is encoded,
  // so the receiver never gets it and the picture is smaller.
  let sharpBytes = 0;
  if (blurOn()) {
    const m = personMask(await tracker.segment(frame), L3[3] / W, L3[4] / H);
    sharpBytes = (await jpeg(frame, 0.8)).size;
    const copy = document.createElement('canvas');
    copy.width = W;
    copy.height = H;
    copy.getContext('2d').drawImage(frame, 0, 0);
    blurBackground(copy, m, frame.getContext('2d'), W, H, Math.round(W / 40));
  }
  let toonSeconds = 0, toonNet = false;
  if (look === 'toon' && (await loadToonNet())) {
    // Sender: the trained cartoon network (kaggle/toon_student) repaints the key photo in one pass.
    // It keeps the face's shape, so the real mesh, motion and face samples all still fit the cartoon.
    const t = performance.now();
    frame.getContext('2d').drawImage(await stylize(frame, W, H), 0, 0);
    toonSeconds = Math.max(0.01, (performance.now() - t) / 1000);
    toonNet = true;
  } else if (look === 'toon') {
    // Sender: an image model on this device repaints the key photo as a film-style cartoon,
    // keeping the face where it was, so the live motion drives the cartoon. Only the cartoon is sent.
    $('identityNote').textContent = 'Making your film-style cartoon on this device (about 10 s)…';
    const t = performance.now();
    toonSince = t;
    const toon = await toonify(frame).finally(() => { toonSince = 0; });
    if (!toon) {
      $('identityNote').textContent = 'The cartoon helper is not running on this device. Start it with: python genai/toon.py serve. Showing the 3D cartoon instead.';
      $('look').value = 'cartoon';
      setLook('cartoon');
      return;
    }
    toonSeconds = (performance.now() - t) / 1000;
    frame.getContext('2d').drawImage(toon, 0, 0, W, H);
  }
  if (!running || call !== epoch) return; // the call ended while the picture was being prepared
  const values = quantizeValues(model.measure(L3));
  const my = ++epoch;
  identity = { model, W, H, sent: [{ values }], far: 0, lastAdd: performance.now(), epoch: my, learnedBytes: 0 };
  transfer.reset();
  bgTransfer.reset();
  encoder.setProfile(PHOTO); // next motion packet is a full resync
  latest = null;

  // Receiver side: decode the first picture, separate the person from the background
  // (computed by the receiver itself: no extra bytes), and build the layers.
  const blob = await jpeg(frame, 0.8);
  const img = await createImageBitmap(blob);
  const mask = personMask(await tracker.segment(img), L3[3] / W, L3[4] / H);
  if (my !== epoch) return;
  receiverBase = cutout(img, mask);
  // Sender: which cells of the room the receiver has really seen (the person hid the rest).
  identity.known = knownCells(mask, 0.25);
  identity.bgSent = 0;
  identity.bgBytes = 0;
  identity.firstBytes = blob.size;
  identity.sharpBytes = sharpBytes;
  identity.toonSeconds = toonSeconds;
  identity.toonNet = toonNet;
  // The receiver's mesh. For a cartoon it is built on the cartoon's own face points, found by the
  // receiver in the picture it received (no extra bytes): bigger eyes, smaller chin. The motion
  // stream carries head pose plus how far each key point moved from its rest place, in eye-distance
  // units, so the same numbers that move the real face move the cartoon's features from theirs.
  let rm = model, R3 = L3;
  if (toonSeconds && !toonNet) {
    const T = await tracker.still(img);
    if (my !== epoch) return;
    if (T) {
      R3 = toFrame(T, W, H);
      rm = new PhotoModel(R3, W, H);
    }
  }
  const chinY = R3[152 * 3 + 1], faceH = R3[152 * 3 + 1] - R3[10 * 3 + 1];
  photo.setModel(rm, cleanPlate(img, mask), bodyLayer(img, mask, chinY, faceH));
  const rxy = xyOf(R3);
  const rest = rm === model ? values : quantizeValues(rm.measure(R3));
  photo.addSample({ values: rest, field: rm.residualField(rxy, rest), src: rm.sourcePositions(rxy), image: receiverBase });
  updateIdentityNote();
}

// Sender: measure the cartoon look from one still frame (on this device), then send its 14
// bytes a few times (it is tiny, and losing it would leave the receiver with no avatar).
let senderLook = null;
let lookBusy = false;
let lookEpoch = 0;
let lookTimers = [];
async function takeLook(r) {
  lookBusy = true;
  const my = lookEpoch;
  try {
    const W = r.width, H = r.height;
    const frame = document.createElement('canvas');
    frame.width = W;
    frame.height = H;
    frame.getContext('2d').drawImage(snapCanvas, 0, 0);
    const L3 = toFrame(r.landmarks, W, H);
    const mask = personMask(await tracker.segment(frame), L3[3] / W, L3[4] / H);
    const lk = await measureLook(frame, L3, mask);
    if (my !== lookEpoch || !running) return;
    senderLook = lk;
    messages?.refresh();
    const bytes = encodeLook(lk);
    for (const d of [0, 700, 1600]) {
      lookTimers.push(setTimeout(() => running && my === lookEpoch && linkA.send({ look: bytes, epoch: my }, bytes.length + 4, performance.now()), d));
    }
    const sex = lk.gender === 2 ? 'female' : 'male';
    $('identityNote').innerHTML = `Avatar look measured on this device and sent once: <b>${bytes.length} bytes</b>. ` +
      `Looks ${sex} (${Math.round(lk.confidence * 100)} % sure; an estimate, never stored, change it in the menu). ` +
      `Hair ${['short', 'medium', 'long'][lk.hairLen]}${lk.beard > 0.3 ? ', beard' : ''}. The rest is expression and head motion.`;
  } catch (e) {
    console.warn('look measurement failed', e);
  } finally {
    lookBusy = false;
  }
}
function resetLook() {
  senderLook = null;
  receivedLook = null;
  lookEpoch++;
  lookTimers.forEach(clearTimeout);
  lookTimers = [];
  cartoon.clear();
}

// Sender: is this expression new enough to be worth a real sample?
function considerSample(r, values) {
  const id = identity;
  if (!id || id.sent.length >= MAX_SAMPLES || transfer.pending > 0) return;
  const q = quantizeValues(values);
  id.far = nearestSample(id.sent, q).dist > ADD_DISTANCE ? id.far + 1 : 0;
  const now = performance.now();
  if (id.far < 3 || now - id.lastAdd < 1200) return; // must be held for a few frames, not a flicker
  id.far = 0;
  id.lastAdd = now;
  const L3 = toFrame(r.landmarks, id.W, id.H);
  const xy = xyOf(L3);
  // The patch covers the face plus the hair/neck ring the mesh bends.
  const src = id.model.sourcePositions(xy);
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let j = 0; j < id.model.nV; j++) {
    if (id.model.kind[j] === 3) continue;
    x0 = Math.min(x0, src[j * 2]); x1 = Math.max(x1, src[j * 2]);
    y0 = Math.min(y0, src[j * 2 + 1]); y1 = Math.max(y1, src[j * 2 + 1]);
  }
  x0 = Math.max(0, Math.floor(x0 - 6)); y0 = Math.max(0, Math.floor(y0 - 6));
  x1 = Math.min(id.W, Math.ceil(x1 + 6)); y1 = Math.min(id.H, Math.ceil(y1 + 6));
  const patch = document.createElement('canvas');
  patch.width = x1 - x0;
  patch.height = y1 - y0;
  id.sent.push({ values: q });
  const sample = { id: id.sent.length - 1, epoch: id.epoch, values: q, xy, patch: { x: x0, y: y0 } };
  Promise.resolve(snapCanvas).then((src) => {
    patch.getContext('2d').drawImage(src, x0, y0, patch.width, patch.height, 0, 0, patch.width, patch.height);
    return jpeg(patch, 0.75);
  }).then((blob) => {
    sample.blob = blob;
    sample.bytes = blob.size + xy.length * 2 + PHOTO.N + 8; // picture + 478 points (16-bit) + values
    id.learnedBytes += sample.bytes;
    transfer.send(sample);
  });
}

// Live Aletheia: a warped key photo looks wrong once the caller has moved far from where it was
// taken (leaning, sitting back). When that lasts 2 s, a new key photo is taken the next time the
// caller is still, facing the camera and not talking. At most one every 8 s (each costs ~15-20 kB).
let farSince = 0, lastRekey = 0, rekeys = 0;
function checkRekey(v, a) {
  const id = identity;
  if (!id || !(look === 'photo' || id.toonNet) || !id.firstBytes) return;
  const now = performance.now();
  const k = (import.meta.env.DEV && window.__rekeyScale) || 1; // test hook (dev server only)
  const far = Math.abs(v[0]) > 0.5 * k || Math.abs(v[1]) > 0.45 * k || Math.abs(v[3]) > 0.2 * k;
  if (import.meta.env.DEV) window.__rekey = { x: v[0], y: v[1], s: v[3], far, still: stillFrames };
  if (!far) { farSince = 0; return; }
  if (!farSince) farSince = now;
  if (now - farSince < 1500 || now - lastRekey < 8000) return;
  const facing = Math.abs(a[POSE_OFFSET]) < 0.25 && Math.abs(a[POSE_OFFSET + 1]) < 0.25;
  if (!facing || a[JAW] > 0.2 || stillFrames < 4) return;
  farSince = 0;
  lastRekey = now;
  rekeys++;
  $('retakeBtn').click();
}

// Cells (GRID_W x GRID_H) where the person mask is below `limit`, with a one-cell safety margin.
function knownCells(mask, limit) {
  const g = new Uint8Array(GRID_W * GRID_H);
  const per = new Float32Array(GRID_W * GRID_H);
  for (let y = 0; y < GRID_H; y++) for (let x = 0; x < GRID_W; x++) {
    let mx = 0;
    const x0 = Math.floor((x * mask.width) / GRID_W), x1 = Math.floor(((x + 1) * mask.width) / GRID_W);
    const y0 = Math.floor((y * mask.height) / GRID_H), y1 = Math.floor(((y + 1) * mask.height) / GRID_H);
    for (let yy = y0; yy < y1; yy += 2) for (let xx = x0; xx < x1; xx += 2) mx = Math.max(mx, mask.data[yy * mask.width + xx]);
    per[y * GRID_W + x] = mx / 255;
  }
  for (let y = 0; y < GRID_H; y++) for (let x = 0; x < GRID_W; x++) {
    let ok = 1;
    for (let dy = -1; dy <= 1 && ok; dy++) for (let dx = -1; dx <= 1; dx++) {
      const X = x + dx, Y = y + dy;
      if (X >= 0 && Y >= 0 && X < GRID_W && Y < GRID_H && per[Y * GRID_W + X] >= limit) { ok = 0; break; }
    }
    g[y * GRID_W + x] = ok;
  }
  return g;
}

// Sender: look for room the receiver has never seen and that is visible now; send it once.
let bgCheckAt = 0, bgBusy = false;
async function considerBackground(now) {
  const id = identity;
  if (!id || !id.known || look !== 'photo' || bgBusy || bgTransfer.pending > 0 || now - bgCheckAt < 700) return;
  bgCheckAt = now;
  bgBusy = true;
  try {
    const frame = document.createElement('canvas');
    frame.width = id.W;
    frame.height = id.H;
    frame.getContext('2d').drawImage(snapCanvas, 0, 0, id.W, id.H);
    const L = prevL;
    const m = await tracker.segment(frame);
    if (id !== identity) return;
    const mask = L ? personMask(m, L[3], L[4]) : m;
    const now0 = knownCells(mask, 0.15);
    const fresh = new Uint8Array(GRID_W * GRID_H);
    let n = 0, gx0 = GRID_W, gy0 = GRID_H, gx1 = -1, gy1 = -1;
    for (let y = 0; y < GRID_H; y++) for (let x = 0; x < GRID_W; x++) {
      const i = y * GRID_W + x;
      if (!id.known[i] && now0[i]) {
        fresh[i] = 1;
        n++;
        gx0 = Math.min(gx0, x); gy0 = Math.min(gy0, y); gx1 = Math.max(gx1, x); gy1 = Math.max(gy1, y);
      }
    }
    if (n < 12) return; // a few cells of edge noise are not worth a picture
    const cw = id.W / GRID_W, ch = id.H / GRID_H;
    const px0 = Math.floor(gx0 * cw), py0 = Math.floor(gy0 * ch);
    const px1 = Math.ceil((gx1 + 1) * cw), py1 = Math.ceil((gy1 + 1) * ch);
    let src = frame;
    if (blurOn()) {
      // The receiver's room is blurred; blur the new piece the same way so it matches.
      const b = document.createElement('canvas');
      b.width = id.W;
      b.height = id.H;
      blurBackground(frame, mask, b.getContext('2d'), id.W, id.H, Math.round(id.W / 40));
      src = b;
    }
    const patch = document.createElement('canvas');
    patch.width = px1 - px0;
    patch.height = py1 - py0;
    patch.getContext('2d').drawImage(src, px0, py0, patch.width, patch.height, 0, 0, patch.width, patch.height);
    const cells = [];
    for (let y = gy0; y <= gy1; y++) for (let x = gx0; x <= gx1; x++) cells.push(fresh[y * GRID_W + x]);
    const blob = await jpeg(patch, 0.7);
    if (id !== identity) return;
    for (let i = 0; i < fresh.length; i++) if (fresh[i]) id.known[i] = 1;
    id.bgSent++;
    const bytes = blob.size + Math.ceil(cells.length / 8) + 8;
    id.bgBytes += bytes;
    bgTransfer.send({ bg: true, id: 100000 + id.bgSent, epoch: id.epoch, blob, bytes, gx0, gy0, gx1, gy1, cells, px0, py0 });
  } catch (e) {
    console.warn('background check', e);
  } finally {
    bgBusy = false;
  }
}

// Receiver: paint a newly seen piece of the room into its background, only in the cells it covers.
async function installBackground(s) {
  if (!identity || s.epoch !== epoch) return;
  const img = await createImageBitmap(s.blob);
  const W = identity.W, H = identity.H, cw = W / GRID_W, ch = H / GRID_H;
  const m = document.createElement('canvas');
  m.width = W;
  m.height = H;
  const mg = m.getContext('2d');
  mg.filter = `blur(${Math.round(cw * 0.6)}px)`; // feathered edges
  mg.fillStyle = '#000';
  let k = 0;
  for (let y = s.gy0; y <= s.gy1; y++) for (let x = s.gx0; x <= s.gx1; x++) {
    if (s.cells[k++]) mg.fillRect(x * cw - 0.5, y * ch - 0.5, cw + 1, ch + 1);
  }
  mg.filter = 'none';
  mg.globalCompositeOperation = 'source-in';
  mg.drawImage(img, s.px0, s.py0);
  if (!identity || s.epoch !== epoch) return;
  photo.paintBackground(m);
  updateIdentityNote();
}

// Receiver: a complete sample arrived; paste its face patch (feathered) onto the first picture.
async function installSample(s) {
  if (!identity || s.epoch !== epoch || !receiverBase) return;
  const img = await createImageBitmap(s.blob);
  // Cut the head out of the patch with the receiver's own segmentation, edges feathered.
  const fx = (s.xy[2] - s.patch.x) / img.width, fy = (s.xy[3] - s.patch.y) / img.height;
  const mask = personMask(await tracker.segment(img), fx, fy);
  const feather = document.createElement('canvas');
  feather.width = img.width;
  feather.height = img.height;
  const fg = feather.getContext('2d');
  fg.filter = 'blur(6px)';
  fg.fillStyle = '#000';
  fg.fillRect(10, 10, img.width - 20, img.height - 20);
  const canvas = document.createElement('canvas');
  canvas.width = identity.W;
  canvas.height = identity.H;
  canvas.getContext('2d').drawImage(cutout(img, mask, feather), s.patch.x, s.patch.y);
  if (!identity || s.epoch !== epoch) return;
  const m = identity.model;
  photo.addSample({ values: s.values, field: m.residualField(s.xy, s.values), src: m.sourcePositions(s.xy), image: canvas });
  updateIdentityNote();
}

function updateIdentityNote() {
  if (!identity || !identity.firstBytes) return;
  const n = photo.samples.length - 1;
  $('identityNote').innerHTML =
    `First contact: one picture, <b>${(identity.firstBytes / 1024).toFixed(1)} kB</b>` +
    (identity.sharpBytes ? ` (background blurred; ${(identity.sharpBytes / 1024).toFixed(1)} kB without blur)` : '') + '. ' +
    (rekeys ? `New key photos taken automatically after you moved: <b>${rekeys}</b>. ` : '') +
    (identity.toonNet ? `Cartoon made by the trained network on the sender (${toonNetBackend()}, ${(identity.toonSeconds * 1000).toFixed(0)} ms); the real face never leaves it. ` : identity.toonSeconds ? `Film-style cartoon of the key photo, made on the sender in ${identity.toonSeconds.toFixed(0)} s; the real photo never leaves it. ` : '') +
    `Face samples learned since: <b>${n}</b>` + (n ? ` (${(identity.learnedBytes / 1024).toFixed(1)} kB, sent in spare bandwidth)` : '') +
    (identity.bgSent ? `. Room uncovered since: <b>${identity.bgSent}</b> piece${identity.bgSent > 1 ? 's' : ''} (${(identity.bgBytes / 1024).toFixed(1)} kB)` : '') +
    `. The rest is motion.`;
}

$('retakeBtn').addEventListener('click', () => {
  identity = null;
  epoch++;
  transfer.reset();
  bgTransfer.reset();
  wantIdentityAt = performance.now();
  $('identityNote').textContent = 'Hold still, face the camera, mouth closed: taking the first picture…';
});

// ---- source -------------------------------------------------------------------------------
const video = $('srcVideo');
const tracker = new FaceTracker(onTrack);
let running = false;
let source = null;
let fakeCam = null; // synthetic talker rendered as a virtual camera

$('sourceSelect').addEventListener('change', async () => {
  const kind = $('sourceSelect').value;
  if (kind === 'file' && !running) $('fileInput').click();
  if (!running || kind === 'file') return;
  // Live switch: new source, then a fresh first picture for the receiver.
  try {
    closeSource();
    await openSource(kind);
    source = kind;
    identity = null;
    resetLook();
    epoch++;
    transfer.reset();
    bgTransfer.reset();
    prevL = null;
    stillFrames = 0;
    wantIdentityAt = performance.now() + (kind === 'camera' ? 800 : 300);
    $('identityNote').textContent = 'Switched source: taking a new first picture…';
  } catch (e) {
    console.error(e);
    alert('Could not switch source: ' + (e.message || e));
  }
});
$('fileInput').addEventListener('change', async () => {
  if (!running || !$('fileInput').files[0]) return;
  closeSource();
  await openSource('file');
  identity = null;
  resetLook();
  epoch++;
  transfer.reset();
  bgTransfer.reset();
  wantIdentityAt = performance.now() + 300;
});

// A simple room (wall, door, shelf, lamp) for the synthetic talker's virtual camera.
function roomTexture() {
  const c = document.createElement('canvas');
  c.width = 640;
  c.height = 480;
  const g = c.getContext('2d');
  const wall = g.createLinearGradient(0, 0, 640, 0);
  wall.addColorStop(0, '#c9b99a');
  wall.addColorStop(1, '#e6dcc6');
  g.fillStyle = wall;
  g.fillRect(0, 0, 640, 480);
  g.fillStyle = '#6b4a2f';
  g.fillRect(40, 40, 130, 440); // door
  g.fillStyle = '#7d5a3c';
  g.fillRect(55, 60, 100, 180);
  g.fillRect(55, 260, 100, 200);
  g.fillStyle = '#d8c27a';
  g.beginPath();
  g.arc(140, 270, 7, 0, 7);
  g.fill();
  g.fillStyle = '#4f6d7a';
  g.fillRect(470, 150, 150, 12); // shelf
  ['#c0504d', '#4f81bd', '#9bbb59', '#f2c14e'].forEach((col, i) => {
    g.fillStyle = col;
    g.fillRect(480 + i * 32, 92, 24, 58);
  });
  g.fillStyle = '#3d3d3d';
  g.fillRect(560, 300, 8, 180); // lamp
  g.fillStyle = '#f5e6b8';
  g.beginPath();
  g.moveTo(530, 300); g.lineTo(600, 300); g.lineTo(585, 250); g.lineTo(545, 250);
  g.fill();
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// Open / close the sender's picture source. Switching the Sender menu during a call closes the
// old source and opens the new one; the receiver then takes a fresh first picture.
let openClip = null;
let micStream = null;
function closeSource() {
  voice.stop();
  if (video.srcObject) for (const t of video.srcObject.getTracks()) t.stop();
  if (micStream) for (const t of micStream.getTracks()) t.stop();
  micStream = null;
  if (openClip) { openClip.pause(); openClip.removeAttribute('src'); openClip.load(); }
  openClip = null;
  fakeCam = null;
  video.srcObject = null;
  video.removeAttribute('src');
}
async function openSource(kind) {
    if (kind === 'camera') {
      video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, frameRate: 30 }, audio: false });
      navigator.mediaDevices.getUserMedia({ audio: true })
        .then((mic) => { micStream = mic; listenTo((ctx) => ctx.createMediaStreamSource(mic)); })
        .catch(() => {});
    } else if (kind.startsWith('clip')) {
      // A recorded clip, played through a virtual webcam at webcam resolution (640 wide),
      // so it is tested exactly as a live camera would be.
      const clip = document.createElement('video');
      clip.src = '/test/' + (kind.split(':')[1] || 'me.mp4');
      clip.loop = true;
      clip.muted = false; // its sound goes only into the pitch analyser, not the speakers
      clip.playsInline = true;
      listenTo((ctx) => ctx.createMediaElementSource(clip));
      await clip.play();
      const c = document.createElement('canvas');
      c.width = 640;
      c.height = Math.round((640 * clip.videoHeight) / clip.videoWidth / 2) * 2;
      const g = c.getContext('2d');
      const draw = () => { g.drawImage(clip, 0, 0, c.width, c.height); clip.requestVideoFrameCallback(draw); };
      clip.requestVideoFrameCallback(draw);
      window.anamnesisClip = openClip = clip;
      video.srcObject = c.captureStream(30);
    } else if (kind === 'file') {
      const f = $('fileInput').files[0];
      if (!f) throw new Error('Choose a video file first.');
      video.srcObject = null;
      video.src = URL.createObjectURL(f);
    } else {
      const c = document.createElement('canvas');
      fakeCam = new AvatarRenderer(c, { background: '#7d8794', width: 640, height: 480 });
      await fakeCam.load();
      fakeCam.scene.background = roomTexture(); // a room behind the test face, to show background handling
      fakeCam.camera.position.multiplyScalar(1.6); // sit back like a real webcam user (face ~1/5 of the frame)
      fakeCam.camera.position.y -= fakeCam.headSize * 0.1;
      video.srcObject = c.captureStream(30);
    }
  await video.play();
}

async function start() {
  const kind = $('sourceSelect').value;
  resetLook();
  bgMask = null;
  $('startBtn').disabled = true;
  $('startBtn').textContent = 'Starting…';
  try {
    const trackerReady = tracker.ready ? Promise.resolve(tracker.delegate) : tracker.init();
    await openSource(kind);
    const delegate = await trackerReady;
    $('srcPlaceholder').style.display = 'none';
    const codec = await bestCodec();
    if (codec && !faceVideo) {
      faceVideo = new FaceVideo(linkA, codec);
      faceVideo.onFrame = (out, xq) => { if (xq) faceNew = { q: xq, values: shapeAt(xq.t) }; };
      photo.setFaceVideo(faceVideo.out);
      pixel.codec = codec;
    }
    await pixel.start(video, capBps());
    source = kind;
    running = true;
    wantIdentityAt = performance.now() + (kind === 'camera' ? 800 : 300);
    $('identityNote').textContent = 'Hold still, face the camera, mouth closed: taking the first picture…';
    $('retakeBtn').hidden = !photoLike();
    setCallButton(true);
    $('startBtn').title = `face tracking on ${delegate}`;
  } catch (e) {
    console.error(e);
    alert(e.message || e);
    setCallButton(false);
  }
}

function setCallButton(inCall) {
  const b = $('startBtn');
  b.disabled = false;
  b.textContent = inCall ? 'End call' : 'Start call';
  b.classList.toggle('end', inCall);
  $('callState').textContent = inCall ? 'In call' : '';
  $('callState').hidden = !inCall;
}

// End of call: stop the camera, microphone and clip, both encoders, and clear both receivers.
function endCall() {
  running = false;
  if (captions.active) {
    captions.stop();
    $('captionBtn').textContent = 'Start captions';
  }
  closeSource();
  pixel.stop();
  identity = null;
  receiverBase = null;
  epoch++;
  transfer.reset();
  bgTransfer.reset();
  latest = latestAvatar = null;
  prevL = null;
  stillFrames = 0;
  lastPacket = null;
  photo.clear();
  photo.render();
  resetLook();
  octx.clearRect(0, 0, overlay.width, overlay.height);
  $('srcPlaceholder').style.display = '';
  $('srcPlaceholder').innerHTML = 'Call ended. Press <b>Start call</b>';
  $('retakeBtn').hidden = true;
  $('identityNote').textContent = 'Call ended: camera, microphone and both streams are off.';
  $('caption').textContent = '';
  $('auList').innerHTML = '';
  $('pktHex').textContent = $('pktMeta').textContent = $('pktHuman').textContent = '';
  setCallButton(false);
}
$('startBtn').addEventListener('click', () => (running ? endCall() : start()));

// One button for the main demonstration: the same link gets worse for both calls, then recovers.
const STORM = [[0, 62, 0, 'Good link'], [5, 42, 5, 'Weak link'], [10, 33, 20, 'Village link: 8 kb/s, 1 packet in 5 lost'], [18, 28, 35, 'Almost gone: 5 kb/s, 1 packet in 3 lost'], [26, 62, 0, 'Link is back']];
let storm = [];
$('breakBtn').addEventListener('click', () => {
  storm.forEach(clearTimeout);
  const b = $('breakBtn'), was = { cap: $('cap').value, loss: $('loss').value };
  const set = (cap, loss) => { for (const [id, v] of [['cap', cap], ['loss', loss]]) { $(id).value = v; $(id).dispatchEvent(new Event('input', { bubbles: true })); } };
  if (!running) { b.textContent = 'Start a call first'; storm = [setTimeout(() => { b.textContent = 'Break the network (30 s)'; }, 1800)]; return; }
  document.querySelector('.stages').scrollIntoView({ behavior: 'smooth', block: 'start' });
  storm = STORM.map(([t, cap, loss, name]) => setTimeout(() => { set(cap, loss); $('storm').textContent = b.textContent = name; $('storm').hidden = false; }, t * 1000));
  storm.push(setTimeout(() => { set(was.cap, was.loss); $('storm').hidden = true; b.textContent = 'Break the network (30 s)'; }, 31000));
});

// ---- tracking results (from the worker) ---------------------------------------------------
let latest = null; // channel values for the active profile
let latestAvatar = null; // always kept, for the expression readout
const overlay = $('srcOverlay');
const octx = overlay.getContext('2d');

// Pictures are only taken from still frames (no motion blur, no half-finished movement).
let prevL = null;
let stillFrames = 0;
let motionPx = 99;
const JAW = BLENDSHAPES.indexOf('jawOpen');

function onTrack(r) {
  if (!running) return; // a last result can arrive after the call has ended
  if (!r.found) {
    stillFrames = 0;
    return;
  }
  const L = r.landmarks;
  if (prevL) {
    motionPx = 0;
    for (const i of STABLE) motionPx += Math.hypot((L[i * 3] - prevL[i * 3]) * r.width, (L[i * 3 + 1] - prevL[i * 3 + 1]) * r.height);
    motionPx /= STABLE.length;
  }
  prevL = L;
  stillFrames = motionPx < 1.2 ? stillFrames + 1 : 0;
  latestAvatar = avatarValues(r);
  if (!photoLike()) {
    latest = latestAvatar;
    if (!senderLook && !lookBusy && r.snapshot && performance.now() >= wantIdentityAt) {
      const a = latestAvatar;
      const facing = Math.abs(a[POSE_OFFSET]) < 0.25 && Math.abs(a[POSE_OFFSET + 1]) < 0.25;
      if (facing && a[JAW] < 0.2 && (stillFrames >= 4 || source === 'synthetic')) takeLook(r);
    }
  } else {
    if (!identity && performance.now() >= wantIdentityAt && r.snapshot) {
      const a = latestAvatar;
      // Best: still, facing the camera, mouth closed. If that does not come (headphones, looking down,
      // talking), accept a looser frame after 3 s and any face after 6 s: a picture now beats a perfect one later.
      const waited = performance.now() - wantIdentityAt;
      const lim = waited > 3000 ? 0.35 : 0.2;
      const facing = Math.abs(a[POSE_OFFSET]) < lim && Math.abs(a[POSE_OFFSET + 1]) < lim;
      const neutral = waited > 3000 ? a[JAW] < 0.3 : a[JAW] < 0.15 && a[8] < 0.4 && a[9] < 0.4;
      const steady = source === 'synthetic' || stillFrames >= (waited > 3000 ? 2 : 6);
      if ((facing && neutral && steady) || waited > 6000) startIdentity(r);
    }
    if (identity) {
      latest = identity.model.measure(toFrame(r.landmarks, identity.W, identity.H));
      checkRekey(latest, latestAvatar);
      // Cartoon calls learn no face samples: real ones would leak the face, and restyled ones were tested
      // (19 Dec) and left seams, because each frame's cartoon differs a little. The cartoon key photo
      // moved by the mesh carries the expressions; a new cartoon key photo comes after a big move.
      if (r.snapshot && motionPx < 1.5 && look === 'photo') considerSample(r, latest);
      if (r.snapshot && faceVideo && look === 'photo') {
        const q = [0, 1, 2, 3].map((i) => PHOTO.quantize(i, latest[i]));
        faceVideo.encode(snapCanvas, identity.model, q, performance.now(), Math.round(performance.now() - t0));
      }
    } else latest = null;
  }
  drawLandmarks(r.landmarks);
}

function drawLandmarks(L) {
  const w = overlay.clientWidth, h = overlay.clientHeight;
  if (overlay.width !== w || overlay.height !== h) {
    overlay.width = w;
    overlay.height = h;
  }
  octx.clearRect(0, 0, w, h);
  // The video is drawn with object-fit: cover; match that mapping.
  const vw = video.videoWidth || 640, vh = video.videoHeight || 480;
  const s = Math.max(w / vw, h / vh);
  const ox = (w - vw * s) / 2, oy = (h - vh * s) / 2;
  octx.fillStyle = 'rgba(225,236,230,0.85)';
  for (let i = 0; i < 468; i += 2) octx.fillRect(ox + L[i * 3] * vw * s, oy + L[i * 3 + 1] * vh * s, 1.5, 1.5);
  octx.fillStyle = '#FDEBDD';
  for (const k of KEYPOINTS) octx.fillRect(ox + L[k * 3] * vw * s - 1, oy + L[k * 3 + 1] * vh * s - 1, 2.5, 2.5);
}

// ---- captions ----------------------------------------------------------------------------
let translator = null;
let captionTimer = null;
const t0 = performance.now();
const captions = new CaptionSender({
  onFinal: (text) => {
    const lang = $('speechLang').value.slice(0, 2);
    const pkt = encoder.text(Math.round(performance.now() - t0), lang, text);
    linkA.send(pkt, pkt.length, performance.now());
  },
  onInterim: () => {},
});
decoder.onText = async (text) => {
  let shown = text;
  if (translator) {
    try { shown = await translator.translate(text); } catch (e) { console.warn(e); }
  }
  $('caption').textContent = shown;
  clearTimeout(captionTimer);
  captionTimer = setTimeout(() => { $('caption').textContent = ''; }, 5000);
};
$('captionBtn').addEventListener('click', () => {
  if (!captions.supported) {
    $('captionNote').textContent = 'Speech recognition needs Chrome or Edge.';
    return;
  }
  if (captions.active) {
    captions.stop();
    $('captionBtn').textContent = 'Start captions';
  } else {
    captions.start($('speechLang').value);
    $('captionBtn').textContent = 'Stop captions';
    $('captionNote').textContent = 'Words are sent as text and count toward the bitrate.';
  }
});
$('targetLang').addEventListener('change', async () => {
  const target = $('targetLang').value;
  const sourceLang = $('speechLang').value.slice(0, 2);
  translator = null;
  if (target === 'same' || target === sourceLang) return;
  $('captionNote').textContent = 'Preparing on-device translation…';
  try {
    translator = await makeTranslator(sourceLang, target, (p) => {
      $('captionNote').textContent = `Downloading the on-device language model… ${Math.round(p * 100)} %`;
    });
    $('captionNote').textContent = `Captions are translated on this device (${sourceLang} → ${target}).`;
  } catch (e) {
    $('captionNote').textContent = e.message;
  }
});

// ---- the stream: its own timer, independent of screen redraws -----------------------------
let lastSend = 0;
let lastRate = 0;
let lastFake = 0;
let lastVideoTime = -1;

const faceBps = (now) => (faceVideo ? faceVideo.bps(now) : 0);
const motionBps = (now) => Math.max(0, linkA.bitrate(now, 2000) - transfer.bitrate(now, 2000) - faceBps(now));

function tick() {
  const now = performance.now();
  const t = Math.round(now - t0);
  if (fakeCam && fakeCam.ready && now - lastFake >= 33) {
    lastFake = now;
    fakeCam.apply(syntheticFace(t));
    fakeCam.render();
  }
  if (running) {
    if (video.readyState >= 2 && !tracker.busy && video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      tracker.offer(video, now, photoLike() || (!senderLook && !lookBusy) ? snapCanvas : null);
    }
    // With the face video carrying the expression, the base layer only has to place the head
    // and stand in during stalls: 8 updates a second are enough, and the bits go to the face.
    const hz = faceOn() ? Math.min(8, +$('hz').value) : +$('hz').value;
    if (latest && now - lastSend >= 1000 / hz) {
      lastSend = now;
      const pkt = encoder.step(latest, t);
      if (pkt) linkA.send(pkt, pkt.length, now);
    }
    if ($('autoRate').checked && now - lastRate > 500) {
      lastRate = now;
      encoder.controlRate(motionBps(now), effectiveTarget(), linkA.queueDelay(now));
      $('detailOut').textContent = '× ' + encoder.detail.toFixed(2) + ' JND (auto)';
    }
    if (identity && (look === 'photo' || identity.toonNet)) {
      // Face samples use only what the motion stream leaves free.
      const cap = linkA.capacityBps;
      if (faceVideo && look === 'photo') faceVideo.setBitrate(Math.max(0, 0.8 * cap - motionBps(now)));
      // Face samples only improve the stand-in layer; while the real face video runs they would
      // just take its bits, so they are learned only when the face video is off.
      if (!faceOn()) transfer.pump(now, Math.max(0.03 * cap, 0.9 * cap - motionBps(now)));
      // Uncovered room pieces are real camera pixels, so a cartoon call does not send them.
      if (look === 'photo') {
        considerBackground(now);
        bgTransfer.pump(now, Math.max(0.05 * cap, 0.9 * cap - motionBps(now)));
      }
    }
    if (faceVideo) faceVideo.pump(now);
    if (blurOn() && tracker.ready && !bgMaskBusy && now - bgMaskAt > 250 && video.readyState >= 2) {
      bgMaskBusy = true;
      bgMaskAt = now;
      tracker.segment(video)
        .then((m) => { bgMask = prevL ? personMask(m, prevL[3], prevL[4]) : m; })
        .catch(() => {})
        .finally(() => { bgMaskBusy = false; });
    }
    pixel.preprocess = blurOn() && bgMask ? (g, src, w, h) => blurBackground(src, bgMask, g, w, h, Math.max(4, Math.round(w / 32))) : null;
    pixel.tick(now);
  }
  linkA.pump(now);
  linkP.pump(now);
}
setInterval(tick, 8);

// ---- display ------------------------------------------------------------------------------
let lastFrame = performance.now();
let lastStats = 0;
function loop() {
  const now = performance.now();
  const dt = (now - lastFrame) / 1000;
  lastFrame = now;
  const shown = decoder.frame(now, dt);
  if (shown && decoder.profile === PHOTO && photoLike()) {
    photo.apply(shown);
    if (faceVideo) {
      // The face window holds a stabilised face, so it is placed with the head pose the base
      // layer shows right now: it stays glued to the head between its (fewer) frames.
      photo.updateFaceVideo(faceVideo.xf ? shown : null, faceVideo.staleMs(now), faceNew);
      faceNew = null;
    }
    photo.render();
  } else if (shown && decoder.profile === AVATAR && look === 'avatar') {
    avatar.apply(shown);
    avatar.render();
  } else if (shown && decoder.profile === AVATAR && look === 'cartoon') {
    cartoon.resize();
    cartoon.apply(shown);
    cartoon.render();
  }
  if (now - lastStats > 250) {
    lastStats = now;
    updateStats(now);
  }
  requestAnimationFrame(loop);
}

function updateStats(now) {
  const a = linkA.bitrate(now);
  const p = pixel.encoder ? linkP.bitrate(now) : 0;
  const learning = transfer.bitrate(now);
  $('anamRate').textContent = fmtBps(linkA.bitrate(now)) + ' total';
  $('pixelRate').textContent = pixel.encoder ? fmtBps(p) : '–';
  $('sA').textContent = fmtBps(a);
  $('sA2').textContent = `motion ${fmtBps(motionBps(now))} · face video ${fmtBps(faceBps(now))}${faceVideo ? ' (' + codecName(faceVideo.codec) + ')' : ''} · samples ${fmtBps(learning)}`;
  $('sP').textContent = pixel.encoder ? fmtBps(p) : '–';
  $('sP2').textContent = pixel.encoder ? `${pixel.fps(now).toFixed(1)} fps delivered · ${pixel.resolution}` : 'starts with the call';
  $('sX').textContent = a > 0 ? '× ' + Math.round(TYPICAL_CALL_BPS / a).toLocaleString() : '–';
  const s = linkA.stats;
  $('sN').textContent = s.sent.toLocaleString();
  $('sN2').textContent = `${s.lostRandom + s.lostOverflow} lost on the link · ${linkA.queueDelay(now).toFixed(0)} ms queue`;
  $('trackMs').textContent = tracker.ready ? `${tracker.lastMs.toFixed(0)} ms/frame (${tracker.delegate}, background thread)` : '–';
  chart.push([a, p]);
  chart.draw([{ value: linkA.capacityBps, label: 'capacity ' + fmtBps(linkA.capacityBps), color: '#56687A' }]);

  const silent = decoder.silenceMs(now);
  const st = $('anamState');
  if (running && toonSince) {
    st.className = 'linkstate on ok';
    st.textContent = `making your cartoon on the sender · ${((now - toonSince) / 1000).toFixed(0)} s`;
  } else if (running && decoder.started && silent > 700) {
    st.className = 'linkstate on ' + (encoder.mode === 1 ? 'ok' : 'bad');
    st.textContent = `no data for ${(silent / 1000).toFixed(1)} s · ${encoder.mode === 1 ? 'predicting' : 'frozen'}`;
  } else st.className = 'linkstate';
  const ps = $('pixelState');
  const frozen = pixel.frozenMs(now);
  if (pixel.encoder && frozen > 500) {
    ps.className = 'linkstate on bad';
    ps.textContent = frozen === Infinity ? 'no picture yet' : `frozen for ${(frozen / 1000).toFixed(1)} s`;
  } else ps.className = 'linkstate';

  if (latestAvatar) {
    const top = BLENDSHAPES.map((n, i) => [i, latestAvatar[i]]).sort((x, y) => y[1] - x[1]).slice(0, 6);
    $('auList').innerHTML = top
      .map(([i, v]) => `<div class="au"><span>${labelOf(i)}</span><i style="width:${Math.round(v * 90)}px"></i><em>${v.toFixed(2)}</em></div>`)
      .join('');
  }
  if (lastPacket) {
    const { bytes, p } = lastPacket;
    const P = p.profile;
    $('pktHex').textContent = Array.from(bytes.slice(0, 40), (b) => b.toString(16).padStart(2, '0')).join(' ') + (bytes.length > 40 ? ' …' : '');
    $('pktMeta').textContent = `#${p.seq} · ${bytes.length} bytes · ${p.type === T_I_FULL ? 'I-packet (full resync)' : p.updates.length + ' of ' + P.N + ' channels changed'}`;
    $('pktHuman').textContent = p.updates
      .slice(0, 5)
      .map(([ch, q]) => `${P.labels[ch].replace(/^AU\d+ /, '')} → ${P.dequantize(ch, q).toFixed(2)}`)
      .join(' · ') + (p.updates.length > 5 ? ' …' : '');
  }
}

window.addEventListener('resize', () => {
  avatar.resize();
  cartoon.resize();
  photo.resize();
});
setLook(look);
requestAnimationFrame(loop);

// Exposed for debugging in the browser console.
window.anamnesis = { avatar, cartoon, get senderLook() { return senderLook; }, get receivedLook() { return receivedLook; }, voice, get audioCtx() { return audioCtx; }, get faceVideo() { return faceVideo; }, encoder, decoder, linkA, linkP, pixel, tracker, photo, transfer, get identity() { return identity; } };
