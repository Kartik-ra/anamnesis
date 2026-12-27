// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Makes a talking video small: the sender of a call watches the video, and what it would send becomes a file.
// The receiver of a call shows the file again. Nothing leaves this device.

import { asset } from '../base.js';
import { FaceTracker } from '../capture/face.js';
import { SimulatedLink } from '../net/channel.js';
import { PhotoRenderer } from '../render/photoRenderer.js';
import { FaceNet } from '../render/faceNet.js';
import { Sender } from '../call/sender.js';
import { Receiver } from '../call/receiver.js';
import { Inbox, unpack, M_PHOTO } from '../call/wire.js';
import { packStory, readStory } from '../codec/storyFile.js';
import { FACE } from '../codec/faceProfile.js';
import { encodeVoice, decodeVoice } from './voice.js';

const $ = (id) => document.getElementById(id);
const MAX_SECONDS = 600, MAX_BYTES = 700e6;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const size = (b) => (b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${(b / 1e3).toFixed(1)} kB`);
const say = (t, part = null) => { $('state').textContent = t; $('bar').hidden = part === null; $('bar').value = part ?? 0; };

let sender = null;
const tracker = new FaceTracker((r) => { seen = r; sender?.onTrack(r); });
const net = new FaceNet();
const photo = new PhotoRenderer($('photoCanvas'));
let seen = null, ready = null, source = null, player = null, result = null, stopped = false;

const prepare = () => (ready ||= Promise.all([tracker.init(), net.load()]));

// The tracker sees the video at webcam size.
function small(video) {
  const k = Math.min(1, 480 / Math.min(video.videoWidth, video.videoHeight), 854 / Math.max(video.videoWidth, video.videoHeight));
  const c = Object.assign(document.createElement('canvas'), { width: Math.round((video.videoWidth * k) / 2) * 2, height: Math.round((video.videoHeight * k) / 2) * 2 });
  const g = c.getContext('2d');
  Object.defineProperty(c, 'readyState', { get: () => video.readyState });
  Object.defineProperty(c, 'currentTime', { get: () => { g.drawImage(video, 0, 0, c.width, c.height); return video.currentTime; } });
  return c;
}

async function shrink(file) {
  closePlayer();
  stopped = false;
  $('result').hidden = true;
  $('stages').hidden = false;
  if (file.size > MAX_BYTES) throw new Error('This video is larger than 700 MB. Cut out a shorter piece first.');
  if (source) URL.revokeObjectURL(source);
  const video = $('original');
  video.src = source = URL.createObjectURL(file);
  video.muted = true;
  await new Promise((ok, no) => { video.onloadeddata = ok; video.onerror = () => no(new Error('This browser cannot open that video.')); });
  if (!(video.duration <= MAX_SECONDS)) throw new Error('This works on videos of up to 10 minutes.');
  $('sizeA').textContent = size(file.size);
  say('Getting our networks ready…');
  await prepare();

  // One face, in most of the video? Everything else cannot be told from one photo.
  let faces = 0;
  const view = small(video);
  for (let i = 0; i < 6; i++) {
    video.currentTime = (video.duration * (i + 0.5)) / 6;
    await new Promise((r) => { video.onseeked = r; });
    void view.currentTime;
    faces += !!(await tracker.still(view));
  }
  if (faces < 4) throw new Error('No clear face in most of this video. This works for one person who talks to the camera: a lesson, a message, an interview. A match or a landscape cannot be rebuilt from one photo; use an ordinary video codec for it.');

  const link = new SimulatedLink(), story = { width: view.width, height: view.height, pictures: [], motion: [], voice: [] };
  Object.assign(link, { header: 'payload', capacityBps: 2e6, latencyMs: 0, jitterMs: 0 });
  const inbox = new Inbox();
  let recording = false, hasPhoto = false;
  sender = new Sender({ tracker, link, net, note() {} });
  sender.quality = 0.6;
  link.onDeliver = (p) => {
    const t = recording ? Math.max(0, video.currentTime * 1000 - (performance.now() - tracker.taken)) : 0;
    if (p.motion) { if (recording) story.motion.push({ t, data: p.motion }); return; }
    const m = inbox.add(p.picture), what = m && unpack(m);
    if (!what || what.type !== M_PHOTO && !hasPhoto) return;
    story.pictures.push({ t, data: m });
    if (what.type !== M_PHOTO) return;
    hasPhoto = true;
    sender.confirmed(what.epoch);
    sender.realistic(what.epoch);
  };
  const clock = new Worker(URL.createObjectURL(new Blob(['setInterval(() => postMessage(0), 16)'], { type: 'text/javascript' })));
  clock.onmessage = () => { const now = performance.now(); sender.tick(now, view); link.pump(now); };
  try {
    say('Choosing the one photo…');
    video.loop = true;
    video.currentTime = 0;
    await video.play();
    for (let i = 0; !hasPhoto && i < 200; i++) await wait(100);
    if (!hasPhoto) throw new Error('No frame was clear enough to be the one photo.');
    video.pause();
    video.loop = false;
    video.currentTime = 0;
    await new Promise((r) => { video.onseeked = r; });
    await wait(300);
    sender.resync(); // the story starts with a complete set of numbers
    recording = true;
    const voice = encodeVoice(file, video.duration);
    await video.play();
    while (!video.ended && !stopped) {
      const used = story.pictures.reduce((n, p) => n + p.data.length, 0) + story.motion.reduce((n, p) => n + p.data.length + 2, 0);
      say(`Watching the video once: ${Math.round(video.currentTime)} of ${Math.round(video.duration)} s, ${size(used)} so far`, video.currentTime / video.duration);
      await wait(250);
    }
    recording = false;
    story.seconds = Math.max(0.5, video.currentTime);
    video.pause();
    story.voice = (await voice).slice(0, Math.ceil(story.seconds / 0.06));
  } finally {
    clock.terminate();
    sender = null;
    video.pause();
  }
  const b = await packStory(story);
  result = new Blob([b], { type: 'application/octet-stream' });
  // Stopped early: compare with the same part of the video.
  await show(b, { size: file.size * Math.min(1, story.seconds / video.duration) });
}

// ---- playing a story --------------------------------------------------------------------------
function closePlayer() {
  if (!player) return;
  player.closed = true;
  player.sound?.stop();
  player.ctx?.close();
  player.receiver.close();
  player = null;
  $('playBtn').textContent = 'Play both';
}

async function show(bytes, original = null) {
  closePlayer();
  const s = await readStory(bytes);
  say('Opening the small file…');
  await prepare();
  const realistic = s.motion.some((p) => ((p.data[1] >> 4) & 7) === FACE.id);
  if (realistic && !net.ready) throw new Error('This file holds the realistic face, which this device cannot draw. Open it in Chrome or Edge on a laptop with a working graphics chip.');
  let face;
  const drawn = new Promise((r) => { face = r; });
  const p = (player = { story: s, epoch: null });
  p.receiver = new Receiver({ tracker, photo, film: { setLook() {}, clear() {} }, net: realistic ? net : null, face: $('faceCanvas'), reply: (m) => { if (realistic ? m.face : m.have) face(); } });
  $('faceCanvas').hidden = !realistic;
  $('photoCanvas').hidden = realistic;
  // Later pictures are given to the receiver when their time comes; the first one now.
  p.receiver.onPicture(Uint8Array.from([3, ...s.pictures[0]?.data || []]));
  await Promise.race([drawn, wait(20_000).then(() => { throw new Error('The photo in this file could not be opened.'); })]);
  if (p.closed) return;
  $('originalBox').hidden = !original;
  $('stages').hidden = $('result').hidden = false;
  $('stages').style.setProperty('--shape', `${s.width} / ${s.height}`);
  $('sizeB').textContent = size(s.bytes);
  if (original) $('sizeA').textContent = size(original.size);
  $('rate').textContent = `${((s.bytes * 8) / s.seconds / 1000).toFixed(1)} kb/s`;
  $('rateNote').textContent = `${Math.round(s.seconds)} s, voice included`;
  $('times').textContent = original ? `${Math.round(original.size / s.bytes).toLocaleString('en')} ×` : '–';
  $('timesNote').textContent = original ? `smaller: ${size(original.size)} to ${size(s.bytes)}` : 'the first video is not on this device';
  $('inside').textContent = `Inside: photo ${size(s.sizes.P)}, face motion ${size(s.sizes.N)}, voice ${size(s.sizes.V)}.`;
  $('saveBtn').hidden = !original;
  say('');
  await play();
}

async function play() {
  const p = player, s = p.story;
  p.sound?.stop();
  p.ctx ||= new AudioContext();
  p.voice ??= await decodeVoice(s.voice, p.ctx);
  await p.ctx.resume();
  if (p !== player) return;
  const run = (p.run = (p.run || 0) + 1), video = $('original'), beside = !$('originalBox').hidden;
  p.receiver.epoch = null; // motion starts again from a full packet
  let n = 0, k = 1, last = performance.now();
  if (beside) { video.muted = true; video.currentTime = 0; await video.play().catch(() => {}); }
  const t0 = performance.now();
  if (p.voice) {
    p.sound = p.ctx.createBufferSource();
    p.sound.buffer = p.voice;
    p.sound.connect(p.ctx.destination);
    p.sound.start();
  }
  $('playBtn').textContent = 'Stop';
  p.playing = true;
  requestAnimationFrame(function step() {
    if (p !== player || run !== p.run || !p.playing) return;
    const now = performance.now(), t = now - t0;
    for (; k < s.pictures.length && s.pictures[k].t <= t; k++) p.receiver.onPicture(Uint8Array.from([3, ...s.pictures[k].data]));
    for (; n < s.motion.length && s.motion[n].t <= t; n++) p.receiver.onMotion(s.motion[n].data, now);
    p.receiver.frame(now, (now - last) / 1000);
    last = now;
    $('clock').textContent = `${Math.min(s.seconds, t / 1000).toFixed(0)} / ${s.seconds.toFixed(0)} s`;
    if (t > s.seconds * 1000) return halt();
    requestAnimationFrame(step);
  });
}
function halt() {
  if (!player) return;
  player.playing = false;
  player.sound?.stop();
  player.sound = null;
  $('original').pause();
  $('playBtn').textContent = 'Play again';
}

// ---- controls ---------------------------------------------------------------------------------
async function work(job) {
  for (const b of ['pickBtn', 'clipBtn', 'openBtn']) $(b).disabled = true;
  $('err').textContent = '';
  $('stopBtn').hidden = false;
  try { await job(); } catch (e) { console.error(e); say(''); $('stages').hidden = $('result').hidden; $('err').textContent = e.message || String(e); } finally {
    for (const b of ['pickBtn', 'clipBtn', 'openBtn']) $(b).disabled = false;
    $('stopBtn').hidden = true;
  }
}
const take = (file) => work(async () => (file.name.endsWith('.story') ? show(new Uint8Array(await file.arrayBuffer())) : shrink(file)));
for (const [button, input] of [['pickBtn', 'videoIn'], ['openBtn', 'storyIn']]) {
  $(button).onclick = () => $(input).click();
  $(input).onchange = () => { const f = $(input).files[0]; $(input).value = ''; if (f) take(f); };
}
$('clipBtn').onclick = () => work(async () => {
  say('Loading our clip…');
  const r = await fetch(asset('test/talk.mp4'));
  await shrink(new File([await r.blob()], 'talk.mp4', { type: 'video/mp4' }));
});
$('stopBtn').onclick = () => { stopped = true; };
$('playBtn').onclick = () => { if (player?.playing) halt(); else if (player) play(); };
$('saveBtn').onclick = () => {
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(result), download: 'video.story' });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
};
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f && !$('pickBtn').disabled) take(f); });
if (import.meta.env.DEV) window.shrinker = { get sender() { return sender; }, get player() { return player; }, get result() { return result; }, get seen() { return seen; }, net };
