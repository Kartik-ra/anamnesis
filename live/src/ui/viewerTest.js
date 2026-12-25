// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Guided viewer test, one person at a time on this computer. Answers are never revealed before the end, and each
// person sees a given moment in one version only in part 1, so nothing can be learned from one question to the next.
//   Part 1, as in a real call (one picture, nothing to compare with): quality 1-5, and camera or computer?
//   Part 2, the hardest case: original and Anamnesis side by side, which one is the camera?
import { asset } from '../base.js';
import { summarise } from './viewerStats.js';

const KEY = 'anamnesis.viewers.v1';
const app = document.getElementById('app');
const stored = () => { try { return JSON.parse(localStorage.getItem(KEY)) || []; } catch { return []; } };
const shuffle = (a) => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
const clips = await (await fetch(asset('blind/manifest.json'))).json();

// Shows questions and resolves with the answers once all are given and the video has been played.
function ask(title, step, videos, questions, button = 'Next') {
  return new Promise((done) => {
    app.innerHTML = `<h2>${title}</h2><p class="steps">${step}</p>` +
      (videos.length ? `<div class="clips ${videos.length === 1 ? 'one' : ''}">${videos.map((v, i) => `<figure style="margin:0">${videos.length > 1 ? `<figcaption><b>${'AB'[i]}</b></figcaption>` : ''}<video controls playsinline preload="auto" controlslist="nodownload" src="${asset('blind/')}${v}"></video></figure>`).join('')}</div>` : '') +
      questions.map((q, i) => `<div class="q"><p>${q.text}</p>${q.options.map(([value, label]) => `<button data-q="${i}" data-v="${value}">${label}</button>`).join('')}</div>`).join('') +
      `<button class="primary" id="go" disabled>${button}</button>`;
    const answers = {}, played = new Set(), vids = [...app.querySelectorAll('video')], go = app.querySelector('#go');
    const check = () => { go.disabled = played.size < vids.length || questions.some((q) => !(q.id in answers)); };
    vids.forEach((v, i) => {
      v.addEventListener('play', () => vids.forEach((o) => o !== v && o.pause()));
      v.addEventListener('ended', () => { played.add(i); check(); });
      v.addEventListener('error', () => { app.querySelector('.steps').textContent = 'This video did not load. Tell the person running the test.'; });
    });
    for (const b of app.querySelectorAll('[data-q]')) {
      b.onclick = () => {
        answers[questions[b.dataset.q].id] = b.dataset.v;
        for (const o of app.querySelectorAll(`[data-q="${b.dataset.q}"]`)) o.classList.toggle('on', o === b);
        check();
      };
    }
    go.onclick = () => done(answers);
    check();
  });
}

async function session() {
  const number = stored().length;
  const about = await ask('Before you start', 'You will watch short clips of a person talking. Some come straight from a camera. Others were redrawn by a computer from very little data. Play each clip to the end.', [], [
    { id: 'knows', text: 'Do you know Kartik, the person in the videos, personally?', options: [['yes', 'Yes'], ['no', 'No']] },
    { id: 'agrees', text: 'Your answers are stored without your name and may appear in our report as totals. Is that fine?', options: [['yes', 'Yes, start']] },
  ], 'Start');
  const viewer = { viewer: number + 1, date: new Date().toISOString().slice(0, 10), knows: about.knows, single: [], pair: [] };
  // Which half is shown as the original alternates from viewer to viewer, so both versions get equal numbers.
  const first = shuffle(clips.map((c, i) => ({ c, real: (i + number) % 2 === 0 })));
  for (const [i, { c, real }] of first.entries()) {
    const a = await ask('One clip', `Part 1 of 2, clip ${i + 1} of ${first.length}`, [real ? c.real : c.anam], [
      { id: 'quality', text: 'How good is the picture and sound for a video call?', options: [[1, '1 bad'], [2, '2 poor'], [3, '3 fair'], [4, '4 good'], [5, '5 excellent']] },
      { id: 'guess', text: 'What did you just watch?', options: [['camera', 'A camera recording'], ['computer', 'Redrawn by a computer']] },
    ]);
    viewer.single.push({ clip: c.id, shown: real ? 'camera' : 'computer', quality: Number(a.quality), guess: a.guess });
  }
  for (const [i, c] of shuffle([...clips]).entries()) {
    const realAt = Math.random() < 0.5 ? 0 : 1;
    const a = await ask('Two versions of the same moment', `Part 2 of 2, pair ${i + 1} of ${clips.length}`, realAt ? [c.anam, c.real] : [c.real, c.anam], [
      { id: 'pick', text: 'Which one came from the camera? If you are not sure, guess.', options: [[0, 'A'], [1, 'B']] },
    ]);
    viewer.pair.push({ clip: c.id, right: Number(a.pick) === realAt });
  }
  localStorage.setItem(KEY, JSON.stringify([...stored(), viewer])); // only complete tests are stored
  home('Thank you. Your answers are saved. Please call the next person.');
}

function home(message) {
  const all = stored(), s = summarise(all);
  const pct = (x) => (x ? `${Math.round(100 * x.mean)}% (95% range ${Math.round(100 * x.low)} to ${Math.round(100 * x.high)})` : '-');
  const num = (x) => (x ? `${x.mean.toFixed(2)} (${x.low.toFixed(2)} to ${x.high.toFixed(2)})` : '-');
  app.innerHTML = `<h2>${message || 'Viewer test'}</h2><p class="steps">${all.length} ${all.length === 1 ? 'person has' : 'people have'} finished. Aim for 10 or more.</p>
    <button class="primary" id="start">Start for a new person</button>
    ${all.length ? `<details style="margin-top:18px"><summary>Results (do not show to people who have not taken the test)</summary>
      <table><tr><th>Quality of camera clips, 1 to 5</th><td>${num(s.qualityCamera)}</td></tr>
      <tr><th>Quality of Anamnesis clips, 1 to 5</th><td>${num(s.qualityAnamnesis)}</td></tr>
      <tr><th>Anamnesis clips taken for a camera, seen alone</th><td>${pct(s.anamnesisTakenForCamera)}</td></tr>
      <tr><th>Camera clips taken for a camera, seen alone</th><td>${pct(s.cameraTakenForCamera)}</td></tr>
      <tr><th>Wrong choice, side by side (50% is pure guessing)</th><td>${pct(s.pairWrong)}</td></tr></table>
      <button id="save">Download results</button></details>` : ''}`;
  document.getElementById('start').onclick = session;
  const save = document.getElementById('save');
  if (save) save.onclick = () => {
    const blob = new Blob([JSON.stringify({ test: 'viewer test 1', clips: clips.map(({ id, seconds, anam_kbps }) => ({ id, seconds, anam_kbps })), summary: s, viewers: all }, null, 1)], { type: 'application/json' });
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: 'anamnesis_viewer_test.json' });
    a.click();
    URL.revokeObjectURL(a.href);
  };
}
home();
