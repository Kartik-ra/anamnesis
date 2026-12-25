// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// "A video message in one QR code": write, preview, scan.
import { asset } from '../base.js';
import { FilmAvatar } from '../render/film.js';
import { MessagePlayer, packMessage, toText, unpackMessage } from '../message/message.js';
import { drawQr } from '../message/qr.js';

const $ = (id) => document.getElementById(id);
const LOOKS = {
  him: { skin: [205, 160, 125], hair: [45, 34, 28], eye: [70, 45, 30], shirt: [52, 82, 128], hairLen: 0, gender: 1, beard: 0, faceRatio: 0.78 },
  her: { skin: [214, 170, 138], hair: [70, 46, 34], eye: [80, 52, 34], shirt: [196, 172, 140], hairLen: 2, gender: 2, beard: 0, faceRatio: 0.76 },
};
const MAX = 400;

export function initMessagePanel(callLook) {
  const avatar = new FilmAvatar($('msgCanvas'));
  const player = new MessagePlayer(avatar, (t) => { $('msgCaption').textContent = t; });
  player.onStop = () => { $('msgPlay').textContent = 'Play'; };
  let turn = 0;
  const make = async () => {
    const my = ++turn, words = $('msgText').value.slice(0, MAX), who = $('msgWho').value;
    const look = who === 'me' ? callLook() || LOOKS.him : LOOKS[who];
    $('msgMe').disabled = !callLook();
    if (!words.trim()) return;
    const bytes = await packMessage({ look, text: words, mood: +$('msgMood').value, lang: +$('msgLang').value });
    if (my !== turn) return;
    const base = ($('msgBase').value.trim() || location.origin + asset('')).replace(/\/+$/, '');
    const size = drawQr($('msgQr'), `${base}/message.html#${toText(bytes)}`);
    const secs = Math.max(1, words.trim().length / 14);
    $('msgSize').textContent = `${bytes.length} bytes`;
    $('msgNote').textContent = `About ${secs.toFixed(0)} s of talking, ${((bytes.length * 8) / secs / 1000).toFixed(2)} kb/s, in a ${size} × ${size} code. `
      + `The lowest rate we measured for AV1 video, 17 kb/s without sound, would need ${((17000 * secs) / 8 / 1000).toFixed(0)} kB.`;
    player.show(await unpackMessage(bytes)); // the preview plays what is in the code, not what was typed
  };
  for (const id of ['msgText', 'msgWho', 'msgMood', 'msgLang', 'msgBase']) $(id).addEventListener('input', make);
  $('msgPlay').onclick = () => { if (player.playing) player.stop(); else { player.play(); $('msgPlay').textContent = 'Stop'; } };
  const local = /^(localhost|127\.|\[::1\])/.test(location.hostname);
  if (local) {
    fetch(asset('lan.json')).then((r) => r.json()).then(({ url }) => { if (url) { $('msgBase').value = url; make(); } else $('msgLocal').hidden = false; }).catch(() => { $('msgLocal').hidden = false; });
  }
  document.fonts.ready.then(make);
  return { refresh: make };
}
