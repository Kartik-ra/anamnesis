// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// The semantic ladder: the same seconds of the same .anam file, decoded at three rungs.
// Drag the slider while it plays: the rung changes in place, at the same moment, like a call losing bandwidth.
import { asset } from '../base.js';
const $ = (id) => document.getElementById(id);

export async function initLadder() {
  const root = $('ladder');
  let m;
  try { m = await (await fetch(asset('ladder/manifest.json'))).json(); } catch { return; }
  if (!m?.rungs?.length) return;
  const stage = $('ladderStage');
  const vids = m.rungs.map((r) => {
    const v = document.createElement('video');
    Object.assign(v, { src: asset(`ladder/${r.file}`), preload: 'auto', playsInline: true, loop: true, muted: true });
    stage.appendChild(v);
    return v;
  });
  const slider = $('ladderRung');
  slider.max = String(m.rungs.length - 1);
  slider.value = '0';
  let cur = 0;
  const show = (k) => {
    const r = m.rungs[k];
    const from = vids[cur];
    const t = from.currentTime;
    const playing = !from.paused;
    vids.forEach((v, j) => {
      v.style.opacity = j === k ? '1' : '0';
      v.muted = j !== k;
    });
    const to = vids[k];
    if (to !== from) {
      to.currentTime = t;
      if (playing) { to.play().catch(() => {}); from.pause(); }
    }
    cur = k;
    $('ladderRate').textContent = `${Number(r.kbps).toFixed(1)} kb/s`;
    $('ladderPhoto').textContent = r.kbps_without_photo != null ? `${Number(r.kbps_without_photo).toFixed(2)} kb/s after ${r.once || 'the one-time photo'}` : '';
    $('ladderName').textContent = r.label;
    $('ladderSends').textContent = r.sends;
    $('ladderMakes').textContent = r.makes;
  };
  slider.addEventListener('input', () => show(Number(slider.value)));
  $('ladderPlay').addEventListener('click', () => {
    const v = vids[cur];
    if (v.paused) { v.muted = false; v.play().catch(() => {}); $('ladderPlay').textContent = 'Pause'; }
    else { v.pause(); $('ladderPlay').textContent = 'Play'; }
  });
  show(0);
  root.hidden = false;
}

// GenAI section: switch between the recorded comparisons.
export function initGenaiTabs() {
  const v = $('genaiVideo');
  if (!v) return;
  const file = $('anamFile');
  if (file) {
    file.addEventListener('toggle', async () => {
      if (!file.open || file.dataset.loaded) return;
      file.dataset.loaded = '1';
      try { $('anamText').textContent = (await (await fetch(asset('demo/talk.anam.txt'))).text()).replace(/^runs\/talk\/clip\.anam/, 'talk.anam'); }
      catch { $('anamText').textContent = 'could not load the file description'; }
    });
  }
  const btns = [...document.querySelectorAll('.genai-tabs button')];
  for (const b of btns) {
    b.addEventListener('click', () => {
      btns.forEach((o) => o.classList.toggle('on', o === b));
      v.src = b.dataset.src;
      v.muted = b.dataset.muted === '1';
      for (const p of document.querySelectorAll('#genai [data-for]')) p.hidden = p.dataset.for !== b.dataset.note;
    });
  }
}
