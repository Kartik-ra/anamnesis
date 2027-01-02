// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Anamnesis final deck. node build.js  ->  Anamnesis_slides.pptx
// Palette = the live site's (each colour has one job); infographic shapes drawn natively.
const pptxgen = require('pptxgenjs');
const React = require('react');
const RDS = require('react-dom/server');
const sharp = require('sharp');
const fa = require('react-icons/fa');

// Dark plum like the site. Every accent is bright: it reads as text on the plum, and as a fill it carries dark text (C.on).
const C = {
  bg: '17101A', card: '2A1E2A', line: '5A4550', ink: 'FBF1EA', muted: 'D3BDB3', on: '1B1019', white: 'FFFFFF', grey: 'A8939B',
  primary: 'A6BCF5', primaryDk: '6F84C4', good: '7FDCC5', goodDk: '4FA893', warn: 'FFB765', warnDk: 'D98A3A', crit: 'FF9A8F', critDk: 'C9675E',
  goodBg: '1F3F3A', goodTx: 'A9F0DD', warnBg: '4A3320', warnTx: 'FFD29B', critBg: '4C2529', critTx: 'FFC0B8',
};
const HEAD = 'Cambria', BODY = 'Calibri';
const STEP = [C.primary, C.good, C.warn, C.crit];
const STEP_DK = [C.primaryDk, C.goodDk, C.warnDk, C.critDk];

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE'; // 13.333 x 7.5
pres.title = 'Anamnesis: send the story, not the pixels';
pres.subject = 'A codec for talking-person video';
// Names on the first and last slide: team.json, kept out of the repository.
const T = require('fs').existsSync('team.json') ? JSON.parse(require('fs').readFileSync('team.json', 'utf8')) : { team: 'The Anamnesis team', event: '', line: '', college: '', members: [] };
pres.author = T.team;
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

const sh = (o = 0.18, b = 6, off = 2) => ({ type: 'outer', color: '000000', opacity: o, blur: b, offset: off, angle: 90 });

async function icon(Comp, color, size = 256) {
  const svg = RDS.renderToStaticMarkup(React.createElement(Comp, { color: '#' + color, size }));
  const png = await sharp(Buffer.from(svg)).png().toBuffer();
  return 'image/png;base64,' + png.toString('base64');
}

pres.defineSlideMaster({
  title: 'CONTENT',
  background: { color: C.bg },
  objects: [
    { text: { text: ['Anamnesis', T.team, T.event].filter(Boolean).join('  ·  '), options: { x: 0.6, y: 7.02, w: 8, h: 0.3, fontFace: BODY, fontSize: 10, color: C.muted, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.02, w: 0.6, h: 0.3, fontFace: BODY, fontSize: 10, color: C.muted, align: 'right' },
});
pres.defineSlideMaster({ title: 'DARK', background: { color: C.bg } });

function header(s, kicker, title) {
  s.addText(kicker.toUpperCase(), { x: 0.6, y: 0.38, w: 9, h: 0.3, fontFace: BODY, fontSize: 12, bold: true, color: C.warn, charSpacing: 3, margin: 0, isTextBox: true });
  s.addText(title, { x: 0.6, y: 0.68, w: 12.1, h: 0.75, fontFace: HEAD, fontSize: 34, bold: true, color: C.ink, margin: 0, isTextBox: true });
}
function chip(s, text, kind, x, y, w = 1.6) {
  const m = { good: [C.goodBg, C.goodTx], warn: [C.warnBg, C.warnTx], crit: [C.critBg, C.critTx] }[kind];
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.3, fill: { color: m[0] }, line: { color: m[0] }, rectRadius: 0.15 });
  s.addText(text.toUpperCase(), { x, y, w, h: 0.3, fontFace: BODY, fontSize: 10, bold: true, color: m[1], align: 'center', valign: 'middle', charSpacing: 1, margin: 0, isTextBox: true });
}
function card(s, x, y, w, h, opts = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: opts.fill || C.card }, line: { color: opts.line || C.line, width: 0.75 }, rectRadius: 0.12, shadow: sh(0.12, 8, 2) });
}
const polar = (cx, cy, r, deg) => [cx + r * Math.cos((deg * Math.PI) / 180), cy + r * Math.sin((deg * Math.PI) / 180)];
function circleNum(s, x, y, d, color, text, fs = 16) {
  s.addShape(pres.shapes.OVAL, { x: x - d / 2, y: y - d / 2, w: d, h: d, fill: { color }, line: { color: C.bg, width: 2 }, shadow: sh(0.2, 4, 1) });
  s.addText(text, { x: x - d / 2, y: y - d / 2, w: d, h: d, fontFace: HEAD, fontSize: fs, bold: true, color: C.on, align: 'center', valign: 'middle', margin: 0, isTextBox: true });
}

(async () => {
  const I = {
    video: await icon(fa.FaVideo, C.on), mic: await icon(fa.FaMicrophone, C.on), font: await icon(fa.FaFont, C.on),
    smile: await icon(fa.FaSmile, C.on), image: await icon(fa.FaImage, C.on), shield: await icon(fa.FaUserShield, C.on),
    bolt: await icon(fa.FaBolt, C.on), signal: await icon(fa.FaSignal, C.on), hands: await icon(fa.FaSignLanguage, C.on),
    book: await icon(fa.FaBookOpen, C.on), users: await icon(fa.FaUsers, C.on), flask: await icon(fa.FaFlask, C.on),
    microchip: await icon(fa.FaMicrochip, C.on), lock: await icon(fa.FaLock, C.on),
    star: await icon(fa.FaStar, C.warn),
  };

  // ---------------------------------------------------------------- Title: the call crosses the valley as a description
  {
    const s = pres.addSlide({ masterName: 'DARK' });
    s.background = { path: 'assets/title_hero.jpg' };
    s.addText(T.line, { x: 0.7, y: 0.6, w: 8, h: 0.3, fontFace: BODY, fontSize: 13, bold: true, color: 'F5C76B', charSpacing: 2, margin: 0, isTextBox: true });
    s.addText('Anamnesis', { x: 0.7, y: 1.75, w: 5.4, h: 1.15, fontFace: HEAD, fontSize: 64, bold: true, color: C.white, margin: 0, isTextBox: true });
    s.addText('Send the story, not the pixels', { x: 0.7, y: 2.9, w: 5.3, h: 0.55, fontFace: HEAD, fontSize: 25, italic: true, color: 'FFE3B0', margin: 0, isTextBox: true });
    s.addText('Video calls for links too weak for video: generative models redraw the caller from a photo and a description.', { x: 0.7, y: 3.65, w: 4.9, h: 0.75, fontFace: BODY, fontSize: 17, color: 'F3E4DA', margin: 0, valign: 'top', isTextBox: true });
    const cap = (big, small, x, color) => s.addText([{ text: big, options: { fontSize: 20, bold: true, color, breakLine: true } }, { text: small, options: { fontSize: 13, color: 'F3E4DA' } }], { x, y: 4.42, w: 2.7, h: 0.75, fontFace: BODY, align: 'center', valign: 'top', margin: 0, isTextBox: true });
    cap('92.9 MB', 'filmed by the camera', 5.94, C.white);
    cap('23.9 kB', 'rebuilt by the receiver', 10.39, 'FFC857');
    s.addText([{ text: '4.7 kb/s', options: { fontSize: 18, bold: true, color: 'FFC857', breakLine: true } }, { text: '41 s, with voice', options: { fontSize: 13, color: 'F3E4DA' } }], { x: 8.45, y: 3.6, w: 2.13, h: 0.65, fontFace: BODY, align: 'center', valign: 'top', margin: 0, isTextBox: true });
    s.addText([
      { text: T.team, options: { bold: true, color: C.white, fontSize: 18, breakLine: true } },
      { text: T.members.map(([n, id]) => `${n} (${id})`).join('  ·  '), options: { color: 'F3E4DA', breakLine: true } },
      { text: T.college, options: { color: 'E0CBC0' } },
    ], { x: 0.7, y: 5.75, w: 11.5, h: 1.05, fontFace: BODY, fontSize: 15, margin: 0, paraSpaceAfter: 3, isTextBox: true });
  }

  // ---------------------------------------------------------------- Problem (bubbles on a log scale)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'The problem', 'Calls send pixels. People need the meaning.');
    const items = [
      ['18,100', 'kb/s', 'the camera file of our 41 s talking clip', C.grey],
      ['17.2', 'kb/s', 'the lowest rate AV1 can reach on the public benchmark', C.warn],
      ['3.8', 'kb/s', 'Anamnesis video, same benchmark', C.good],
      ['0.18', 'kb/s', 'Anamnesis words rung, after one photo and an 8 s voice sample', C.primary],
    ];
    const ds = [2.7, 2.0, 1.6, 1.2];
    let x = 0.7;
    const yc = 3.55;
    items.forEach(([n, u, label, col], i) => {
      const d = ds[i];
      s.addShape(pres.shapes.OVAL, { x, y: yc - d / 2, w: d, h: d, fill: { color: col }, line: { color: C.bg, width: 3 }, shadow: sh(0.2, 10, 3) });
      s.addText([{ text: n, options: { fontSize: d > 2 ? 30 : 24, bold: true, breakLine: true } }, { text: u, options: { fontSize: 13 } }], { x, y: yc - d / 2, w: d, h: d, fontFace: HEAD, color: C.on, align: 'center', valign: 'middle', margin: 0, isTextBox: true });
      s.addText(label, { x: x + d / 2 - 1.25, y: 5.2, w: 2.5, h: 0.75, fontFace: BODY, fontSize: 13, color: C.ink, align: 'center', margin: 0, isTextBox: true });
      if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + d + 0.375, y: yc - 0.14, w: 0.45, h: 0.28, fill: { color: C.line }, line: { type: 'none' } });
      x += d + 1.2;
    });
    s.addText('Circle sizes on a log scale.  Who feels it: people on 2G or patchy signal, small data packs, trains, villages, disaster zones.', { x: 0.6, y: 6.4, w: 12.1, h: 0.4, fontFace: BODY, fontSize: 13, italic: true, color: C.muted, margin: 0, isTextBox: true });
  }

  // ---------------------------------------------------------------- Architecture (winding step path)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'Architecture', 'Mneme writes, Eikon recollects, Aletheia checks');
    const xs = [1.95, 4.95, 7.95, 10.95], yc = 3.35, d = 1.35, sp = 3.0;
    s.addShape(pres.shapes.RECTANGLE, { x: 0, y: yc - 0.1, w: xs[0], h: 0.2, fill: { color: STEP[0] }, line: { type: 'none' } });
    s.addShape(pres.shapes.RECTANGLE, { x: xs[3], y: yc - 0.1, w: 13.333 - xs[3], h: 0.2, fill: { color: STEP[3] }, line: { type: 'none' } });
    for (let i = 0; i < 3; i++)
      s.addShape(pres.shapes.BLOCK_ARC, { x: xs[i], y: yc - sp / 2, w: sp, h: sp, angleRange: i % 2 ? [0, 180] : [180, 360], arcThicknessRatio: 0.135, fill: { color: STEP[i] }, line: { type: 'none' } });
    const steps = [
      ['Mneme encoder', 'sender', 'Reads the face (LivePortrait motion), voice (Mimi), words (Whisper) and events, on the sender\'s device.', I.video],
      ['.anam bitstream', 'the link', 'One file of chunks: photo once, 69 numbers per frame, voice tokens, words, events. 4.7 kb/s with voice.', I.signal],
      ['Eikon decoder', 'receiver', 'Generative models redraw the person and speak the voice: photoreal offline, live in the browser.', I.image],
      ['Aletheia verifier', 'inside the encoder', 'Runs the decoder while encoding; sends a new key photo only when a viewer would see drift (12 → 3).', I.shield],
    ];
    steps.forEach(([name, where, body, ic], i) => {
      const x = xs[i];
      s.addShape(pres.shapes.OVAL, { x: x - d / 2, y: yc - d / 2, w: d, h: d, fill: { color: C.card }, line: { color: C.line, width: 1 }, shadow: sh(0.22, 10, 3) });
      s.addText([{ text: 'STEP', options: { fontSize: 10, color: C.muted, breakLine: true } }, { text: '0' + (i + 1), options: { fontSize: 30, bold: true, color: STEP[i] } }], { x: x - d / 2, y: yc - d / 2, w: d, h: d, fontFace: HEAD, align: 'center', valign: 'middle', margin: 0, isTextBox: true });
      const cxl = x - 1.38;
      card(s, cxl, 5.0, 2.76, 1.85);
      s.addShape(pres.shapes.OVAL, { x: cxl + 0.18, y: 5.15, w: 0.46, h: 0.46, fill: { color: STEP[i] }, line: { type: 'none' } });
      s.addImage({ data: ic, x: cxl + 0.29, y: 5.26, w: 0.24, h: 0.24 });
      s.addText([{ text: name, options: { bold: true, color: STEP[i], fontSize: 14, breakLine: true } }, { text: where, options: { color: C.muted, fontSize: 10 } }], { x: cxl + 0.72, y: 5.12, w: 1.95, h: 0.55, fontFace: BODY, margin: 0, valign: 'middle', isTextBox: true });
      s.addText(body, { x: cxl + 0.18, y: 5.72, w: 2.42, h: 1.05, fontFace: BODY, fontSize: 11.5, color: C.ink, margin: 0, valign: 'top', isTextBox: true });
    });
  }

  // ---------------------------------------------------------------- What the encoder keeps, and why it is enough
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'The core question', 'What to keep, and what the decoder does with it');
    const cell = (t, o = {}) => ({ text: t, options: { fontFace: BODY, fontSize: 14, color: C.ink, valign: 'middle', ...o } });
    const top = (t) => cell(t, { bold: true, fontSize: 12, color: C.muted });
    const rows = [
      ['Who: one photo', '9.5 kB', 'Draws the face, hair and room of every frame from it', 'No face. A new photo is sent only when the result drifts', STEP[0]],
      ['How they move: 69 numbers per frame', '5.3 kB', 'Bends and repaints the photo, 25 frames a second', 'Movement is guessed from the voice: real lips are missed (match 0.05 of 1)', STEP[1]],
      ['How they sound: voice tokens', '8.1 kB', 'Speaks again in the same voice (similarity 0.99)', 'A cloned voice: still the same person (0.88), but its own rhythm', STEP[2]],
      ['What they say: words with times', '0.5 kB', 'Captions, search, and speech when nothing else arrives', 'No lowest level at 0.18 kb/s', STEP[3]],
      ['What happens: smiles, nods, turns', '0.1 kB', 'Finds a moment without decoding video. In the redrawn video 13 of 13 are still there', 'The picture stays the same; search by event is lost', STEP[0]],
    ];
    s.addTable([[top('Kept by the encoder'), top('In the 41 s file'), top('What the decoder does with it'), top('What is lost without it')],
      ...rows.map(([a, b, c, d, k]) => [cell(a, { bold: true, color: k }), cell(b, { bold: true }), cell(c), cell(d, { color: C.muted })])],
    { x: 0.6, y: 1.6, w: 12.15, colW: [3.15, 1.45, 3.75, 3.8], rowH: [0.4, 0.72, 0.72, 0.72, 0.72, 0.72], border: { type: 'solid', pt: 0.5, color: C.line }, fill: { color: C.card } });
    s.addText([{ text: 'Left out: ', options: { bold: true, color: C.warn } }, { text: 'the pixels of 1,023 of 1,024 frames, wall texture, camera noise, and movement too small to see. Time costs nothing: the place in the file is the time, and mouth and voice stay within 40 ms.' }],
      { x: 0.6, y: 5.95, w: 12.15, h: 0.75, fontFace: BODY, fontSize: 14, color: C.ink, valign: 'top', margin: 0, isTextBox: true });
  }

  // ---------------------------------------------------------------- Same moment, three ways (real frames)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'See it', 'Same moment, three ways: camera, Anamnesis, AV1');
    card(s, 0.6, 1.65, 12.15, 5.1);
    const iw = 11.2, ih = iw * 511 / 1581, ix = 1.075, iy = 1.85, pw = iw * 511 / 1581, gp = iw * 24 / 1581;
    s.addImage({ path: 'assets/compare_3way.jpg', x: ix, y: iy, w: iw, h: ih });
    const labels = [
      ['The camera, at the sender', 'never sent', C.ink],
      ['Anamnesis: 4.7 kb/s', 'all-in, voice included; redrawn from the 23.9 kB .anam file', C.good],
      ['AV1, asked for 5.8 kb/s', 'used 21.4 kb/s, 4.6× our bits, and still breaks into blocks', C.crit],
    ];
    labels.forEach(([t, d, col], i) => {
      s.addText([{ text: t, options: { bold: true, color: col, breakLine: true } }, { text: d, options: { color: C.muted, fontSize: 12 } }],
        { x: ix + i * (pw + gp), y: iy + ih + 0.12, w: pw, h: 0.72, fontFace: BODY, fontSize: 15, margin: 0, valign: 'top', isTextBox: true });
    });
    s.addText('The same frame (14.0 s) of our 41 s talking clip. Anamnesis is redrawn by the GenAI decoder (rendered offline); AV1 runs in its real-time call mode.',
      { x: ix, y: 6.38, w: iw, h: 0.3, fontFace: BODY, fontSize: 11, italic: true, color: C.muted, margin: 0, isTextBox: true });
  }

  // ---------------------------------------------------------------- Benchmark
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'Public benchmark', '4.5× less than the lowest rate AV1 can reach');
    card(s, 0.6, 1.7, 7.4, 5.05);
    s.addChart(pres.charts.BAR, [{ name: 'Video bit rate (kb/s)', labels: ['Anamnesis', 'H.264 (picture breaks)', 'AV1, lowest it reached', 'H.265, lowest it reached'], values: [3.8, 8.5, 17.2, 23.4] }], {
      x: 0.8, y: 1.85, w: 7.0, h: 4.4, barDir: 'bar', chartColors: [C.good, C.grey, C.warn, C.grey], showLegend: false,
      showValue: true, dataLabelPosition: 'outEnd', dataLabelFontFace: BODY, dataLabelFontSize: 12, dataLabelColor: C.ink, dataLabelFormatCode: '0.0" kb/s"',
      catAxisLabelFontFace: BODY, catAxisLabelFontSize: 12, catAxisLabelColor: C.ink, catAxisOrientation: 'maxMin',
      valAxisHidden: true, valAxisMaxVal: 30, valAxisMinVal: 0, valGridLine: { style: 'none' }, catGridLine: { style: 'none' }, barGapWidthPct: 55,
      showTitle: true, title: 'Video bit rate, kb/s (lower is better)', titleFontFace: BODY, titleFontSize: 13, titleColor: C.muted,
    });
    s.addText('RAVDESS, 4 speakers never seen in training, 15 min, 22,735 frames. Our rate includes the key photo.', { x: 0.8, y: 6.25, w: 7.0, h: 0.4, fontFace: BODY, fontSize: 11, italic: true, color: C.muted, margin: 0, isTextBox: true });
    const tiles = [
      ['0.93', 'vs AV1 0.91', 'same person? (identity, higher is better)', 'good', 'we win'],
      ['0.061', 'vs AV1 0.103', 'texture error (DISTS, lower is better)', 'good', 'we win'],
      ['0.149', 'vs AV1 0.115', 'picture error (LPIPS, lower is better)', 'crit', 'AV1 wins'],
    ];
    tiles.forEach(([n, vs, what, kind, tag], i) => {
      const y = 1.7 + i * 1.72;
      card(s, 8.3, y, 4.45, 1.55);
      s.addText(n, { x: 8.5, y: y + 0.15, w: 2.0, h: 0.75, fontFace: HEAD, fontSize: 34, bold: true, color: kind === 'good' ? C.good : C.crit, margin: 0, isTextBox: true });
      s.addText(vs, { x: 10.55, y: y + 0.6, w: 2.0, h: 0.35, fontFace: BODY, fontSize: 13, color: C.muted, align: 'right', margin: 0, isTextBox: true });
      chip(s, tag, kind, 11.4, y + 0.2, 1.15);
      s.addText(what, { x: 8.5, y: y + 0.95, w: 4.1, h: 0.45, fontFace: BODY, fontSize: 12, color: C.ink, margin: 0, isTextBox: true });
    });
  }

  // ---------------------------------------------------------------- An outside AI as a blind judge
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    const J = JSON.parse(require('fs').readFileSync('../results/ai_judge/ai_judge.json', 'utf8')), same = J.same_answer_as_camera, over = J.chosen_over_av1;
    header(s, 'Blind AI judge', 'An outside AI finds our picture clearer than AV1');
    card(s, 0.6, 1.7, 7.4, 5.05);
    s.addChart(pres.charts.BAR, [{ name: 'Read as from the camera (%)', labels: ['Camera, shown twice', 'Anamnesis, offline', 'Anamnesis, live call', 'AV1, 25 % more bytes'],
      values: [same.camera_shown_twice, same.anamnesis_offline, same.anamnesis_live_call, same.av1].map((v) => v.all.share * 100) }], {
      x: 0.8, y: 1.85, w: 7.0, h: 3.9, barDir: 'bar', chartColors: [C.grey, C.good, C.good, C.warn], showLegend: false,
      showValue: true, dataLabelPosition: 'outEnd', dataLabelFontFace: BODY, dataLabelFontSize: 12, dataLabelColor: C.ink, dataLabelFormatCode: '0.0" %"',
      catAxisLabelFontFace: BODY, catAxisLabelFontSize: 12, catAxisLabelColor: C.ink, catAxisOrientation: 'maxMin',
      valAxisHidden: true, valAxisMaxVal: 115, valAxisMinVal: 0, valGridLine: { style: 'none' }, catGridLine: { style: 'none' }, barGapWidthPct: 55,
      showTitle: true, title: 'Head, eyes, mouth, expression: same answer as for the camera', titleFontFace: BODY, titleFontSize: 13, titleColor: C.muted,
    });
    s.addText(`GPT 6.3 Astra, ${J.pictures} pictures of ${J.people} public speakers never used in training, 1,908 questions. It was not told which system drew what. AV1 always had at least as many bytes. The ranges of ours and AV1 overlap here, so this part is a draw.`, { x: 0.8, y: 5.8, w: 7.0, h: 0.8, fontFace: BODY, fontSize: 11, italic: true, color: C.muted, margin: 0, valign: 'top', isTextBox: true });
    const p = (v) => `${+(v.share * 100).toFixed(1)} %`;
    [
      [p(over.anamnesis_offline.clearer_photograph), 'the clearer photograph: ours over AV1, 422 of 422 answers', 'good', 'we win'],
      [p(over.anamnesis_offline.same_moment), 'closer to the camera\'s moment: ours over AV1 (95 % range 68.5 to 82.6)', 'good', 'we win'],
      [p(over.anamnesis_live_call.clearer_photograph), 'the clearer photograph: our live-call network over AV1; same moment 58.9 %', 'good', 'we win'],
    ].forEach(([n, what, kind, tag], i) => {
      const y = 1.7 + i * 1.72;
      card(s, 8.3, y, 4.45, 1.55);
      s.addText(n, { x: 8.5, y: y + 0.12, w: 2.6, h: 0.72, fontFace: HEAD, fontSize: 34, bold: true, color: C.good, margin: 0, isTextBox: true });
      chip(s, tag, kind, 11.4, y + 0.2, 1.15);
      s.addText(what, { x: 8.5, y: y + 0.87, w: 4.1, h: 0.55, fontFace: BODY, fontSize: 12, color: C.ink, margin: 0, valign: 'top', isTextBox: true });
    });
  }

  // ---------------------------------------------------------------- Version 2 of the file
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'Compression we built', 'The same face and voice in 41 % fewer bytes');
    card(s, 0.6, 1.7, 7.4, 5.05);
    const files = ['First version', 'New motion coder', '+ trained voice coder'];
    const layers = [
      ['Key photo', [13067, 9521, 9521], C.primary], ['Motion', [14396, 5344, 5344], C.good],
      ['Voice', [11272, 11272, 8109], C.warn], ['Words, events, header', [2186, 951, 969], C.grey],
    ];
    s.addChart(pres.charts.BAR, layers.map(([name, v]) => ({ name, labels: files, values: v.map((x) => x / 1000) })), {
      x: 0.8, y: 1.85, w: 7.0, h: 4.4, barDir: 'bar', barGrouping: 'stacked', chartColors: layers.map((l) => l[2]),
      showLegend: true, legendPos: 'b', legendFontFace: BODY, legendFontSize: 12, legendColor: C.ink,
      showValue: true, dataLabelPosition: 'ctr', dataLabelFontFace: BODY, dataLabelFontSize: 11, dataLabelColor: C.on, dataLabelFormatCode: '[>=2]0.0;""',
      catAxisLabelFontFace: BODY, catAxisLabelFontSize: 12, catAxisLabelColor: C.ink, catAxisOrientation: 'maxMin',
      valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 42, valGridLine: { style: 'none' }, catGridLine: { style: 'none' }, barGapWidthPct: 55,
      showTitle: true, title: 'Bytes in the 41 s talking clip, kB', titleFontFace: BODY, titleFontSize: 13, titleColor: C.muted,
    });
    s.addText('Totals: 40.9 kB (8.0 kb/s), 27.1 kB (5.3 kb/s), 23.9 kB (4.7 kb/s). Voice included. Lowest voice rate: open FocalCodec model + our entropy coder, 1,000 public clips.', { x: 0.8, y: 6.2, w: 7.0, h: 0.5, fontFace: BODY, fontSize: 11, italic: true, color: C.muted, margin: 0, isTextBox: true });
    const facts = [
      ['Same picture, checked', '64 frames scored: LPIPS 0.217 (was 0.223), DISTS 0.100 (0.101), identity 0.857 (0.854). The voice tokens are bit-for-bit the same.'],
      ['Motion: 2.5 to 0.9 kb/s', 'Our own arithmetic coder, on people it never saw (RAVDESS). HDTF: 3.3 to 1.1. CelebV-HQ: 3.2 to 1.2.'],
      ['Level with research, 42 % less', 'Voice at 0.29 kb/s scores ViSQOL 3.51; P2PSynCodec needs 0.50 for 3.48. UMelCodec is still better: 3.80 at 0.33.'],
    ];
    facts.forEach(([t, d], i) => {
      const y = 1.7 + i * 1.72;
      card(s, 8.3, y, 4.45, 1.55);
      s.addText(t, { x: 8.5, y: y + 0.12, w: 4.1, h: 0.45, fontFace: HEAD, fontSize: 19, bold: true, color: C.good, margin: 0, isTextBox: true });
      s.addText(d, { x: 8.5, y: y + 0.56, w: 4.1, h: 0.92, fontFace: BODY, fontSize: 12.5, color: C.ink, valign: 'top', margin: 0, isTextBox: true });
    });
  }

  // ---------------------------------------------------------------- Semantic ladder (stacked 3D discs)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'One file, three decoders', 'The semantic ladder: fewer layers, same person');
    const discs = [
      ['Full', '4.68', 'photo + real motion + voice + words', 'Face from the real motion; voice from Mimi tokens.', C.primary, C.primaryDk, 5.6, 4.45],
      ['Voice', '3.63', 'photo + voice + words', 'Face motion generated from the voice (Ditto).', C.good, C.goodDk, 4.4, 3.4],
      ['Words', '0.18', 'photo + words + an 8 s voice sample', 'Cloned voice (own sample only, watermarked) drives the face.', C.warn, C.warnDk, 3.2, 2.35],
    ];
    const cx = 3.75;
    discs.forEach(([name, kb, what, how, col, dk, w, y], i) => {
      const h = w * 0.27, t = 0.3, x = cx - w / 2 + (i - 1) * 0.15;
      s.addShape(pres.shapes.OVAL, { x, y: y + t, w, h, fill: { color: dk }, line: { type: 'none' }, shadow: i === 0 ? sh(0.3, 18, 8) : undefined });
      s.addShape(pres.shapes.RECTANGLE, { x, y: y + h / 2, w, h: t, fill: { color: dk }, line: { type: 'none' } });
      s.addShape(pres.shapes.OVAL, { x, y, w, h, fill: { color: col }, line: { color: dk, width: 0.5 } });
      s.addText(name, { x, y, w, h, fontFace: HEAD, fontSize: 18, bold: true, color: C.on, align: 'center', valign: 'middle', margin: 0, isTextBox: true });
      // leader line to the card
      const ly = y + h / 2;
      s.addShape(pres.shapes.LINE, { x: x + w, y: ly, w: 7.2 - (x + w), h: 0, line: { color: col, width: 1.25, dashType: 'dash' } });
      s.addShape(pres.shapes.OVAL, { x: 7.1, y: ly - 0.07, w: 0.14, h: 0.14, fill: { color: col }, line: { type: 'none' } });
      card(s, 7.35, ly - 0.55, 5.4, 1.1);
      s.addText([{ text: kb, options: { fontSize: 28, bold: true, color: col } }, { text: ' kb/s', options: { fontSize: 13, color: C.muted } }], { x: 7.5, y: ly - 0.5, w: 1.9, h: 1.0, fontFace: HEAD, valign: 'middle', margin: 0, isTextBox: true });
      s.addText([{ text: what, options: { bold: true, color: C.ink, breakLine: true } }, { text: how, options: { color: C.ink } }], { x: 9.4, y: ly - 0.5, w: 3.25, h: 1.0, fontFace: BODY, fontSize: 12, valign: 'middle', margin: 0, isTextBox: true });
    });
    s.addText('Rates measured on our 41 s talking clip; the words rung counts after the one-time photo and voice sample. Each layer stands alone, so any rung can be decoded from the same file.', { x: 0.6, y: 6.45, w: 12.1, h: 0.35, fontFace: BODY, fontSize: 12, italic: true, color: C.muted, margin: 0, isTextBox: true });
  }

  // ---------------------------------------------------------------- What we trained (every run)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'What we trained', '24 training runs, about 187 GPU hours, 7 models in use');
    const cell = (t, o = {}) => ({ text: t, options: { fontFace: BODY, fontSize: 11.5, margin: [0.02, 0.1, 0.02, 0.1], color: C.ink, valign: 'middle', ...o } });
    const top = (t) => cell(t, { bold: true, fontSize: 11, color: C.muted });
    const use = (t) => cell(t, { bold: true, color: C.goodTx, fill: { color: C.goodBg } });
    const no = (t) => cell(t, { color: C.muted });
    const part = (t) => cell(t, { color: C.warnTx, fill: { color: C.warnBg } });
    const rows = [
      ['Motion entropy model', '1', 'motion 2.5–3.3 to 0.9–1.2 kb/s, unseen people', use('in every file')],
      ['Voice priors (4, 8 and 16 codebooks)', '3', 'voice layer 28 % smaller, decoded voice identical', use('two in the file, 8 as option')],
      ['Face tokens v3', '1', 'motion in 0.2 to 0.4 kb/s; expression 0.94 on our clip', use('very thin links')],
      ['Live face network (20 h)', '1', 'error 0.092 on strangers; LivePortrait 0.088, still photo 0.118', use('live call')],
      ['Live motion reader', '1', 'head angle within 0.83°, lip correlation 0.84', use('live call')],
      ['Cartoon network', '1', 'SD-Turbo\'s look in one pass: 9 s to 2.6 s', use('live app')],
      ['FocalCodec priors', '3', '0.29 kb/s voice, level with P2PSynCodec', part('research result')],
      ['Face tokens v3 on 49 held-out people', '1', 'expression 0.87 on strangers: the design holds', part('research result')],
      ['Detail code, 2 bytes per picture', '1', 'beats LivePortrait on public video; softer mouth on our webcam', part('option, off')],
      ['Lighter live face (6 MB, not 15)', '1', 'less sharp on strangers: error 0.103, against 0.093 in use', no('dropped')],
      ['Voice to face', '3', 'lip correlation 0.27 live, 0.36 offline: too weak', no('dropped')],
      ['Face tokens v1, v2 and a bigger v4', '3', 'v1 0.68; v2 memorised its clips; v4 0.82, below v3', no('replaced')],
      ['Voice decoder fine-tuning', '2', 'no gain: ViSQOL 3.51 before and after', no('dropped')],
      ['Picture refiners (U-Net)', '2', 'our clip got slightly worse: LPIPS 0.218 to 0.223', no('dropped')],
    ];
    s.addTable([[top('Model'), top('Runs'), top('What we measured'), top('Used?')],
      ...rows.map(([n, k, r, u]) => [cell(n, { bold: true }), cell(k), cell(r), u])],
    { x: 0.6, y: 1.6, w: 12.15, colW: [3.75, 0.7, 5.2, 2.5], rowH: 0.312, border: { type: 'solid', pt: 0.5, color: C.line }, fill: { color: C.card } });
    s.addText('One more run failed on number overflow and was repeated. Public data only: RAVDESS, HDTF, CelebV-HQ, LibriSpeech, LibriTTS, FFHQ. Ready-made open models we build on: LivePortrait, Mimi, Whisper, Ditto, Chatterbox, SD-Turbo.', { x: 0.6, y: 6.35, w: 12.15, h: 0.45, fontFace: BODY, fontSize: 12, italic: true, color: C.muted, margin: 0, isTextBox: true });
  }

  // ---------------------------------------------------------------- Live demo
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'Live demo', 'Be seen your way, then try to break it');
    card(s, 0.6, 1.65, 7.1, 2.65);
    s.addImage({ path: 'assets/avatars_film.jpg', x: 0.75, y: 1.8, w: 6.8, h: 6.8 * 1 / 4 });
    s.addText([{ text: '3D cartoon avatars  ', options: { bold: true, color: C.good } }, { text: 'picked and coloured from 14 bytes; they copy your mouth, eyes, brows and head, live in the browser', options: { color: C.ink } }], { x: 0.75, y: 3.55, w: 6.8, h: 0.7, fontFace: BODY, fontSize: 13, margin: 0, valign: 'middle', isTextBox: true });
    card(s, 0.6, 4.45, 7.1, 2.35);
    s.addImage({ path: 'assets/toon_pairs.jpg', x: 0.75, y: 4.6, w: 5.7 * 1.05, h: 5.7 * 1.05 * 480 / 1968 });
    s.addText([{ text: 'Film-style cartoon of the caller  ', options: { bold: true, color: C.warn } }, { text: 'same motion, same voice; the real face is never sent', options: { color: C.ink } }], { x: 0.75, y: 6.15, w: 6.8, h: 0.55, fontFace: BODY, fontSize: 13, margin: 0, valign: 'middle', isTextBox: true });
    const tries = [
      ['Scan a video message', 'A QR code holds the whole message: face, mood and words in under 200 bytes. Your phone draws and speaks it.', C.primary, I.image],
      ['Break the network', 'One button takes both calls down to 5 kb/s with 1 packet in 3 lost. Ours keeps moving.', C.crit, I.signal],
      ['Forge the file', 'Flip one bit of the voice, even repair the checksum: the signature rejects it.', C.warn, I.shield],
      ['Search the video', 'Type a word or "looks left" and jump there, without decoding any video.', C.good, I.font],
    ];
    tries.forEach(([t, d, col, ic], i) => {
      const y = 1.65 + i * 1.31;
      card(s, 7.95, y, 4.8, 1.2);
      s.addShape(pres.shapes.OVAL, { x: 8.12, y: y + 0.3, w: 0.6, h: 0.6, fill: { color: col }, line: { type: 'none' } });
      s.addImage({ data: ic, x: 8.27, y: y + 0.45, w: 0.3, h: 0.3 });
      s.addText([{ text: t, options: { bold: true, fontSize: 15, color: C.ink, breakLine: true } }, { text: d, options: { color: C.ink, fontSize: 12 } }], { x: 8.9, y: y + 0.06, w: 3.75, h: 1.08, fontFace: BODY, margin: 0, valign: 'middle', isTextBox: true });
    });
  }

  // ---------------------------------------------------------------- Our own live face
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'Our own live face', 'The browser draws a real face with our network');
    card(s, 0.6, 1.6, 12.15, 5.2);
    const iw = 8.0, ih = iw * 724 / 1820;
    s.addImage({ path: 'assets/live_face.jpg', x: 0.85, y: 1.9, w: iw, h: ih });
    s.addText([{ text: 'Top: the camera.  Bottom: our live face network. ', options: { bold: true, color: C.good } }, { text: 'Five moments spread evenly over our webcam clip, not picked. The network never saw this clip. Drawn offline with the call\'s network.', options: { color: C.ink } }], { x: 0.85, y: 5.2, w: iw, h: 0.6, fontFace: BODY, fontSize: 13, margin: 0, valign: 'top', isTextBox: true });
    s.addText('LPIPS is picture error, lower is better. 600 pictures of people never seen in training. The network learned by copying LivePortrait on public video for 20 hours.', { x: 0.85, y: 5.95, w: iw, h: 0.6, fontFace: BODY, fontSize: 12, italic: true, color: C.muted, margin: 0, valign: 'top', isTextBox: true });
    const facts = [
      ['15 MB', 'drawer, where LivePortrait needs 421 MB', C.good],
      ['0.092', 'picture error on strangers; LivePortrait 0.088, still photo 0.118', C.good],
      ['3 to 6', 'pictures a second in a call, both ends on one laptop', C.warn],
      ['0.8°', 'head-angle error of our own motion reader', C.good],
    ];
    facts.forEach(([n, d, col], i) => {
      const y = 1.85 + i * 1.2;
      s.addText(n, { x: 9.15, y, w: 3.4, h: 0.55, fontFace: HEAD, fontSize: 28, bold: true, color: col, margin: 0, isTextBox: true });
      s.addText(d, { x: 9.15, y: y + 0.55, w: 3.4, h: 0.5, fontFace: BODY, fontSize: 12.5, color: C.ink, margin: 0, valign: 'top', isTextBox: true });
    });
  }

  // ---------------------------------------------------------------- The call between two devices
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'A call that checks itself', 'Send a link, talk, and see if the face is true');
    const col = [
      ['Join by link', C.primary, I.users, ['No account and no video server: straight between the devices, or by encrypted relay if a network blocks that', 'The link carries a 128-bit secret that websites never see', 'A 30-digit safety code shows nobody sits in between', 'About 2 to 3 kb/s in our test calls']],
      ['Truth meter', C.good, I.shield, ['The sender redraws the face from the very bytes it sent', 'It compares 478 face points with the camera, about every 4 s', '84 to 90 % match on our clip; a still photo gets 60 to 75 %', 'Says "not sure yet" when its checks disagree']],
      ['Break it yourself', C.crit, I.bolt, ['Cut the link for 3 s: 85 % match before and after', 'Send random bytes: 6,960 of 6,960 refused', 'Freeze the face: the meter falls from 84 to 64 %', 'Our tests fire about 460,000 hostile messages: no crash']],
    ];
    col.forEach(([t, c, ic, rows], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 1.65, 3.95, 4.2);
      s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: 1.9, w: 0.6, h: 0.6, fill: { color: c }, line: { type: 'none' } });
      s.addImage({ data: ic, x: x + 0.4, y: 2.05, w: 0.3, h: 0.3 });
      s.addText(t, { x: x + 1.0, y: 1.9, w: 2.8, h: 0.6, fontFace: HEAD, fontSize: 20, bold: true, color: c, valign: 'middle', margin: 0, isTextBox: true });
      s.addText(rows.map((r, k) => ({ text: r, options: { bullet: { indent: 12 }, breakLine: k < rows.length - 1 } })), { x: x + 0.25, y: 2.75, w: 3.5, h: 3.0, fontFace: BODY, fontSize: 15, color: C.ink, paraSpaceAfter: 9, valign: 'top', margin: 0, isTextBox: true });
    });
    s.addText('Measured with a recorded clip as the camera, between two pages on one laptop; the relay between this laptop and a cloud computer in another network (82 to 88 % match).', { x: 0.6, y: 6.4, w: 12.1, h: 0.35, fontFace: BODY, fontSize: 12, italic: true, color: C.muted, margin: 0, isTextBox: true });
  }

  // ---------------------------------------------------------------- The lever, shared slides, the shrinker
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'Strong link, weak link', 'Pull the lever: video stops, the call goes on');
    const shots = [
      ['call_strong.jpg', 'Strong link', 'An ordinary video call. Nothing beats real pixels when there is room for them.', C.good],
      ['call_weak.jpg', 'Lever down: 8 kb/s, 20 % lost', 'Our network draws the face within 0.9 s. It also takes over by itself when video stops arriving.', C.warn],
      ['call_slide.jpg', 'Share a slide', 'Sent once, and again only when it changes. At 100 kb/s it appears within 1.3 s and is sharp after 4 to 7 s.', C.primary],
    ];
    shots.forEach(([img, t, d, col], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 1.65, 3.95, 3.95);
      s.addImage({ path: 'assets/' + img, x: x + 0.15, y: 1.8, w: 3.65, h: 2.28 });
      s.addText([{ text: t, options: { bold: true, fontSize: 16, color: col, breakLine: true } }, { text: d, options: { fontSize: 13, color: C.ink } }], { x: x + 0.15, y: 4.3, w: 3.65, h: 1.2, fontFace: BODY, valign: 'top', margin: 0, isTextBox: true });
    });
    card(s, 0.6, 5.75, 12.15, 1.05);
    s.addText([{ text: 'Shrink a talking video  ', options: { bold: true, fontSize: 16, color: C.good } }, { text: 'Our 41 s clip: 9.7 MB becomes 86.7 kB, voice included. 112 times smaller, on the device. One person facing the camera; the page says so when it finds no face.', options: { fontSize: 14, color: C.ink } }], { x: 0.85, y: 5.8, w: 11.65, h: 0.95, fontFace: BODY, valign: 'middle', margin: 0, isTextBox: true });
  }

  // ---------------------------------------------------------------- How models, calls and files are protected
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'Protected by design', 'Our models, calls and files are encrypted or signed');
    const col = [
      ['The models', C.primary, I.shield, ['Our four live-face networks are published only as AES-128-GCM encrypted files', 'The key is never in the repository; our website gets it when it is built', 'It is tied to the website\'s address, so a copied page cannot open them', 'A swapped or changed file does not open']],
      ['The call', C.good, I.users, ['Direct: WebRTC encryption, plus a 30-digit safety code to compare', 'Relay: AES-256-GCM with new keys for every call, one per direction', 'Keys come from the link\'s 128-bit secret and fresh random numbers', 'Recorded or altered messages do nothing']],
      ['The file', C.warn, I.bolt, ['An optional Ed25519 signature covers every byte', 'Any later change is caught by whoever has the sender\'s public key', 'A voice cloned from the words alone carries an inaudible watermark']],
    ];
    col.forEach(([t, c, ic, rows], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 1.65, 3.95, 4.5);
      s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: 1.9, w: 0.6, h: 0.6, fill: { color: c }, line: { type: 'none' } });
      s.addImage({ data: ic, x: x + 0.4, y: 2.05, w: 0.3, h: 0.3 });
      s.addText(t, { x: x + 1.0, y: 1.9, w: 2.8, h: 0.6, fontFace: HEAD, fontSize: 20, bold: true, color: c, valign: 'middle', margin: 0, isTextBox: true });
      s.addText(rows.map((r, k) => ({ text: r, options: { bullet: { indent: 12 }, breakLine: k < rows.length - 1 } })), { x: x + 0.25, y: 2.75, w: 3.5, h: 3.3, fontFace: BODY, fontSize: 15, color: C.ink, paraSpaceAfter: 9, valign: 'top', margin: 0, isTextBox: true });
    });
    s.addText('The limit: what a browser can open, an expert can in the end extract. The encryption prevents easy copying; it is not a perfect lock.', { x: 0.6, y: 6.4, w: 12.1, h: 0.35, fontFace: BODY, fontSize: 12, italic: true, color: C.muted, margin: 0, isTextBox: true });
  }

  // ---------------------------------------------------------------- First version and now
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'What we improved', 'First version and now');
    const cell = (t, o = {}) => ({ text: t, options: { fontFace: BODY, fontSize: 15, color: C.ink, valign: 'middle', ...o } });
    const top = (t) => cell(t, { bold: true, fontSize: 12, color: C.muted });
    const rows = [
      ['41 s clip, voice included', '40.9 kB (8.0 kb/s)', '23.9 kB (4.7 kb/s), same measured picture quality'],
      ['Face motion, unseen people', '2.5 to 3.3 kb/s', '0.9 to 1.2 kb/s'],
      ['Voice layer of the clip', '11.3 kB', '8.1 kB, identical voice'],
      ['Real face in a call', 'photo bent by a mesh, error 0.218', 'our own network, error 0.062'],
      ['A call', 'both ends on one page', 'two devices, by link, encrypted; video or drawn face'],
      ['Is the drawn face true?', 'checked offline', 'checked during the call'],
    ];
    s.addTable([[top('What'), top('First version'), top('Now')], ...rows.map(([a, b, c]) => [cell(a, { bold: true }), cell(b, { color: C.muted }), cell(c, { bold: true, color: C.goodTx, fill: { color: C.goodBg } })])],
      { x: 0.6, y: 1.65, w: 12.15, colW: [3.45, 3.7, 5.0], rowH: 0.62, border: { type: 'solid', pt: 0.5, color: C.line }, fill: { color: C.card } });
    s.addText('Call error is LPIPS on 14 pairs with the same crop, lower is better. 111 automatic tests check the code and the published numbers.', { x: 0.6, y: 6.35, w: 12.15, h: 0.4, fontFace: BODY, fontSize: 12, italic: true, color: C.muted, margin: 0, isTextBox: true });
  }

  // ---------------------------------------------------------------- Generative models, privacy and safety
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'Generative AI, used responsibly', 'What the models create, and what keeps it safe');
    const col = (x, w, title, color, rows, ic) => {
      card(s, x, 1.65, w, 5.15);
      s.addText(title, { x: x + 0.3, y: 1.8, w: w - 0.6, h: 0.45, fontFace: HEAD, fontSize: 19, bold: true, color, margin: 0, isTextBox: true });
      const step = 4.3 / rows.length;
      rows.forEach(([t, d], i) => {
        const y = 2.4 + i * step;
        s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: y + (step - 0.44) / 2, w: 0.44, h: 0.44, fill: { color }, line: { type: 'none' } });
        s.addImage({ data: ic[i], x: x + 0.42, y: y + (step - 0.2) / 2, w: 0.2, h: 0.2 });
        s.addText([{ text: t, options: { bold: true, fontSize: 14.5, color: C.ink, breakLine: true } }, { text: d, options: { fontSize: 13, color: C.ink } }], { x: x + 0.95, y, w: w - 1.2, h: step, fontFace: BODY, valign: 'middle', margin: 0, isTextBox: true });
      });
    };
    col(0.6, 5.95, 'Open models we build on', C.good, [
      ['LivePortrait', 'reads the face motion, then paints every frame from one photo'],
      ['Mimi', 'turns the voice into tokens, and tokens back into the voice'],
      ['Ditto', 'invents the face motion from the voice alone'],
      ['Chatterbox', 'speaks the words in the person\'s own voice'],
      ['SD-Turbo', 'the teacher of our own film-style cartoon network'],
      ['Whisper', 'writes the words and their times, for captions and search'],
    ], [I.video, I.mic, I.smile, I.users, I.image, I.font]);
    col(6.8, 5.95, 'Privacy and safety built in', C.crit, [
      ['Guarded voice clone', 'consent file, own sample only, offline, and watermarked or not written at all'],
      ['Signed files', 'an Ed25519 signature exposes a single changed bit'],
      ['Your face can stay home', 'cartoon calls never send the real face; the 3D character is chosen from 14 bytes'],
      ['Your room can stay home', 'the background is blurred on the sender, before encoding'],
      ['Public training data only', 'no recording of the team was used to train a model'],
    ], [I.lock, I.shield, I.smile, I.image, I.flask]);
  }

  // ---------------------------------------------------------------- Novelty (vertical snake)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'What is new', 'Nine things Anamnesis adds to prior work');
    s.addText('Prior work we cite: MPEG-4 face animation (1999), NVIDIA talking-head calls (CVPR 2021), Stanford Txt2Vid (2021), JVET generative face video.', { x: 0.6, y: 1.4, w: 12.1, h: 0.3, fontFace: BODY, fontSize: 11.5, italic: true, color: C.muted, margin: 0, isTextBox: true });
    const items = [
      'One file, three decoders: 4.7 kb/s video down to words alone',
      'Aletheia: the encoder runs the decoder; key photos 12 → 3',
      'Voice and words counted in the bit rate, not left out',
      'Repair layer: pixels only where the generator fails (hands)',
      'Lossless coders we trained for face motion and voice tokens',
      'Private: cartoon calls never send the face; clones stay offline',
      'A signed, searchable video file: forgery is caught to the bit',
      'A whole video message inside one QR code',
      'A truth meter: the call checks its own drawn face while you talk',
    ];
    const cx = 6.67, y0 = 2.0, st = 0.58, d = 0.4;
    for (let i = 0; i < 8; i++)
      s.addShape(pres.shapes.BLOCK_ARC, { x: cx - st / 2, y: y0 + i * st, w: st, h: st, angleRange: i % 2 ? [90, 270] : [270, 90], arcThicknessRatio: 0.3, fill: { color: STEP[i % 4] }, line: { type: 'none' } });
    items.forEach((t, i) => {
      const y = y0 + i * st;
      circleNum(s, cx, y, d, STEP[i % 4], String(i + 1), 14);
      const left = i % 2 === 1;
      s.addShape(pres.shapes.LINE, { x: left ? cx - 1.0 : cx + 0.45, y, w: 0.55, h: 0, line: { color: STEP[i % 4], width: 1 } });
      s.addText(t, { x: left ? 0.6 : cx + 1.1, y: y - 0.25, w: 4.95, h: 0.5, fontFace: BODY, fontSize: 13.5, color: C.ink, align: left ? 'right' : 'left', valign: 'middle', margin: 0, isTextBox: true });
    });
  }

  // ---------------------------------------------------------------- Where we lose
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'Honest limits', 'Where we lose, and what viewers said');
    const L = [
      ['The picture is recognised', 'Logged answers: 14 of 15 picked the real camera. In an informal test 4 of 10 people could not tell; the others noticed the neck.', 'warn'],
      ['The voice nearly passes', '4 ratings, 1 to 5: original 4.25, ours 3.75, Opus at 6 kb/s 2.0. Informally, 9 of 10 people preferred ours to Opus.', 'good'],
      ['LPIPS 0.149 vs 0.115', 'AV1 at 17 kb/s still scores better on picture error. PSNR too: 18 vs 32 dB, because we redraw instead of copy.', 'crit'],
      ['Speed: no NVIDIA card', 'Live face: 3 to 6 pictures a second, both ends on one laptop. Offline decoder: 2.7 s a picture there, 0.13 s on an NVIDIA T4, 21 times faster.', 'warn'],
      ['Big head turns, hands', 'Offline, large turns smear; in a call they are drawn smaller. Hands are softer than the face, so a repair layer sends them as pixels.', 'warn'],
      ['Guessing lost packets', 'Our learned guesser did worse than holding the last frame, so we do not use it.', 'crit'],
    ];
    L.forEach(([t, d, k], i) => {
      const x = 0.6 + (i % 3) * 4.1, y = 1.75 + Math.floor(i / 3) * 2.5;
      card(s, x, y, 3.85, 2.25);
      chip(s, { crit: 'we lose', warn: 'limit', good: 'close' }[k], k, x + 0.25, y + 0.25, 1.3);
      s.addText(t, { x: x + 0.25, y: y + 0.7, w: 3.4, h: 0.5, fontFace: HEAD, fontSize: 18, bold: true, color: C.ink, margin: 0, isTextBox: true });
      s.addText(d, { x: x + 0.25, y: y + 1.2, w: 3.4, h: 0.9, fontFace: BODY, fontSize: 12.5, color: C.ink, margin: 0, valign: 'top', isTextBox: true });
    });
  }

  // ---------------------------------------------------------------- Impact and next steps (step row)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'Impact and next steps', 'Who it helps, and what we build next');
    const uses = [
      ['2G and patchy links', 'a recognisable face and voice at the rate of a voice call', I.signal, C.primary],
      ['Disaster zones', 'the words rung still works when almost nothing gets through', I.bolt, C.crit],
      ['Calls across languages', 'words travel as text, so the phone or laptop can translate the captions', I.font, C.good],
      ['Lectures and archives', 'the .anam file is captioned and searchable for free', I.book, C.warn],
    ];
    uses.forEach(([t, d, ic, col], i) => {
      const x = 0.6 + i * 3.1;
      s.addShape(pres.shapes.OVAL, { x: x + 1.0, y: 1.75, w: 0.9, h: 0.9, fill: { color: col }, line: { color: C.bg, width: 2 }, shadow: sh(0.2, 6, 2) });
      s.addImage({ data: ic, x: x + 1.225, y: 1.975, w: 0.45, h: 0.45 });
      s.addText(t, { x, y: 2.8, w: 2.9, h: 0.4, fontFace: HEAD, fontSize: 16, bold: true, color: col, align: 'center', margin: 0, isTextBox: true });
      s.addText(d, { x, y: 3.4, w: 2.9, h: 0.8, fontFace: BODY, fontSize: 12, color: C.ink, align: 'center', margin: 0, isTextBox: true });
    });
    card(s, 0.6, 4.6, 12.15, 2.15);
    s.addText('NEXT', { x: 0.85, y: 4.75, w: 2, h: 0.3, fontFace: BODY, fontSize: 11, bold: true, color: C.good, charSpacing: 2, margin: 0, isTextBox: true });
    const next = [
      ['Lecture mode', 'Slides sent once, then only the speaker. Works on recorded talks: AV1 needed about 3 times our bytes for slides as sharp, on the two talks compared so far'],
      ['Flight mode for drones', 'A clear view and motion numbers. First test on a real flood flight: 720p at about 32 kb/s; moving cars and people not yet followed'],
      ['For calls', 'Shoulders that move with the head, a face at 25 pictures a second instead of 5, and a larger logged blind test'],
    ];
    next.forEach(([t, d], i) => {
      const x = 0.85 + i * 4.0;
      circleNum(s, x + 0.25, 5.35, 0.45, STEP[i], String(i + 1), 13);
      s.addText(t, { x: x + 0.6, y: 5.17, w: 3.2, h: 0.36, fontFace: HEAD, fontSize: 15, bold: true, color: STEP_DK[i], valign: 'middle', margin: 0, isTextBox: true });
      s.addText(d, { x: x + 0.6, y: 5.53, w: 3.2, h: 0.78, fontFace: BODY, fontSize: 12, color: C.ink, valign: 'top', margin: 0, isTextBox: true });
    });
    s.addText('Built at zero cost: open models, free Kaggle GPUs, a laptop with no NVIDIA GPU.', { x: 0.85, y: 6.36, w: 11.6, h: 0.32, fontFace: BODY, fontSize: 12, italic: true, color: C.muted, margin: 0, isTextBox: true });
  }

  // ---------------------------------------------------------------- Thank you: the same valley, in the morning
  {
    const s = pres.addSlide({ masterName: 'DARK' });
    s.background = { path: 'assets/closing_dawn.jpg' };
    s.addText('Thank you', { x: 0.7, y: 1.5, w: 6.5, h: 1.15, fontFace: HEAD, fontSize: 64, bold: true, color: C.white, margin: 0, isTextBox: true });
    s.addText('When the link is weak, you should not have to disappear.', { x: 0.7, y: 2.7, w: 5.4, h: 0.95, fontFace: HEAD, fontSize: 23, italic: true, color: 'FFE3B0', margin: 0, valign: 'top', isTextBox: true });
    s.addText('Questions welcome. The live demo is ready to try.', { x: 0.7, y: 3.85, w: 5.4, h: 0.4, fontFace: BODY, fontSize: 17, color: C.white, margin: 0, isTextBox: true });
    s.addText([
      { text: T.team, options: { bold: true, fontSize: 18, breakLine: true } },
      ...T.members.map(([n, id]) => ({ text: `${n}  ·  ${id}`, options: { breakLine: true } })),
      { text: 'github.com/Kartik-ra/anamnesis', options: { color: 'FFE3B0' } },
    ], { x: 0.7, y: 4.9, w: 5.4, h: 1.85, fontFace: BODY, fontSize: 16, color: C.white, margin: 0, paraSpaceAfter: 4, valign: 'top', isTextBox: true });
  }

  await pres.writeFile({ fileName: 'Anamnesis_slides.pptx' });
  console.log('wrote Anamnesis_slides.pptx');
})();
