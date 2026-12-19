// Anamnesis final deck (team Sacred_coders). node build.js  ->  Anamnesis_Sacred_coders.pptx
// Palette = the live app's (each colour has one job); infographic shapes drawn natively.
const pptxgen = require('pptxgenjs');
const React = require('react');
const RDS = require('react-dom/server');
const sharp = require('sharp');
const fa = require('react-icons/fa');
const R = require('./results.json'); // numbers that come from the Kaggle runs (filled after they finish)

const C = {
  bg: 'F4F2EA', primary: '24443D', primaryDk: '18302A', card: 'FFFEFA', good: '3F796B', goodDk: '2E5C51',
  warn: 'C47A32', warnDk: '96591F', crit: 'A5453E', critDk: '7E312C', muted: '6F897D', ink: '1F2D29', line: 'E3DFD3',
  warnBg: 'F5E7D2', warnTx: '8A561E', goodBg: 'E1ECE6', goodTx: '315F53', critBg: 'F2DEDA', critTx: '873A35', white: 'FFFFFF',
};
const HEAD = 'Cambria', BODY = 'Calibri';
const STEP = [C.primary, C.good, C.warn, C.crit];
const STEP_DK = [C.primaryDk, C.goodDk, C.warnDk, C.critDk];

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE'; // 13.333 x 7.5
pres.title = 'Anamnesis: send the story, not the pixels';
pres.author = 'Team Sacred_coders';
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
    { text: { text: 'Anamnesis  ·  Team Sacred_coders  ·  Samsung SIC GenAI Hackathon, PS3', options: { x: 0.6, y: 7.02, w: 8, h: 0.3, fontFace: BODY, fontSize: 10, color: C.muted, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.02, w: 0.6, h: 0.3, fontFace: BODY, fontSize: 10, color: C.muted, align: 'right' },
});
pres.defineSlideMaster({ title: 'DARK', background: { color: C.primary } });

function header(s, kicker, title) {
  s.addText(kicker.toUpperCase(), { x: 0.6, y: 0.38, w: 9, h: 0.3, fontFace: BODY, fontSize: 12, bold: true, color: C.good, charSpacing: 3, margin: 0, isTextBox: true });
  s.addText(title, { x: 0.6, y: 0.68, w: 12.1, h: 0.75, fontFace: HEAD, fontSize: 34, bold: true, color: C.primary, margin: 0, isTextBox: true });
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
  s.addShape(pres.shapes.OVAL, { x: x - d / 2, y: y - d / 2, w: d, h: d, fill: { color }, line: { color: C.white, width: 2 }, shadow: sh(0.2, 4, 1) });
  s.addText(text, { x: x - d / 2, y: y - d / 2, w: d, h: d, fontFace: HEAD, fontSize: fs, bold: true, color: C.white, align: 'center', valign: 'middle', margin: 0, isTextBox: true });
}

(async () => {
  const I = {
    video: await icon(fa.FaVideo, C.white), mic: await icon(fa.FaMicrophone, C.white), font: await icon(fa.FaFont, C.white),
    smile: await icon(fa.FaSmile, C.white), image: await icon(fa.FaImage, C.white), shield: await icon(fa.FaUserShield, C.white),
    bolt: await icon(fa.FaBolt, C.white), signal: await icon(fa.FaSignal, C.white), hands: await icon(fa.FaSignLanguage, C.white),
    book: await icon(fa.FaBookOpen, C.white), users: await icon(fa.FaUsers, C.white), flask: await icon(fa.FaFlask, C.white),
    microchip: await icon(fa.FaMicrochip, C.white), lock: await icon(fa.FaLock, C.white),
    star: await icon(fa.FaStar, C.warn),
  };

  // ---------------------------------------------------------------- 1. Title (orbit motif)
  {
    const s = pres.addSlide({ masterName: 'DARK' });
    const cx = 9.6, cy = 3.75;
    for (const [w, h, rot, dash] of [[6.4, 2.1, -18, 'solid'], [6.0, 1.7, 28, 'dash'], [4.8, 1.4, 74, 'solid']])
      s.addShape(pres.shapes.OVAL, { x: cx - w / 2, y: cy - h / 2, w, h, rotate: rot, fill: { type: 'none' }, line: { color: '6F897D', width: 1, dashType: dash } });
    s.addShape(pres.shapes.OVAL, { x: cx - 1.35, y: cy - 1.35, w: 2.7, h: 2.7, fill: { color: C.warn }, line: { color: C.warn }, shadow: sh(0.35, 18, 6) });
    s.addShape(pres.shapes.OVAL, { x: cx - 0.95, y: cy - 1.1, w: 1.2, h: 0.9, fill: { color: 'E3A867', transparency: 35 }, line: { type: 'none' } });
    s.addText('ἀ', { x: cx - 1.35, y: cy - 1.35, w: 2.7, h: 2.7, fontFace: HEAD, fontSize: 80, color: C.white, align: 'center', valign: 'middle', margin: 0, isTextBox: true });
    for (const [x, y, d, c] of [[6.9, 2.5, 0.22, C.good], [12.4, 2.9, 0.3, 'E1ECE6'], [7.6, 5.3, 0.16, C.warnBg], [11.7, 5.6, 0.24, C.good], [10.8, 1.4, 0.14, 'E1ECE6']])
      s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: c }, line: { type: 'none' } });
    s.addText('SAMSUNG SIC GENAI HACKATHON  ·  PROBLEM STATEMENT 3: SEMANTIC MEDIA CODEC', { x: 0.7, y: 0.7, w: 11.5, h: 0.3, fontFace: BODY, fontSize: 12, bold: true, color: 'B9CCC3', charSpacing: 2, margin: 0, isTextBox: true });
    s.addText('Anamnesis', { x: 0.7, y: 1.9, w: 6.5, h: 1.2, fontFace: HEAD, fontSize: 66, bold: true, color: C.white, margin: 0, isTextBox: true });
    s.addText('send the story, not the pixels', { x: 0.7, y: 3.05, w: 6.5, h: 0.6, fontFace: HEAD, fontSize: 28, italic: true, color: 'F5E7D2', margin: 0, isTextBox: true });
    s.addText('A generative video-call codec: one photo, 69 numbers per frame, the voice and the words. 3.8 kb/s video on a public benchmark, 4.5× below AV1\'s floor.', { x: 0.7, y: 3.85, w: 5.9, h: 0.9, fontFace: BODY, fontSize: 15, color: 'D6E2DC', margin: 0, isTextBox: true });
    s.addText([
      { text: 'Team Sacred_coders', options: { bold: true, color: C.white, breakLine: true } },
      { text: 'Khushi  ·  Inchara Swamy  ·  Kartik Mishra', options: { color: 'D6E2DC', breakLine: true } },
      { text: 'Dayananda Sagar College of Engineering, Bengaluru', options: { color: 'B9CCC3' } },
    ], { x: 0.7, y: 5.55, w: 6.5, h: 1.1, fontFace: BODY, fontSize: 15, margin: 0, paraSpaceAfter: 3, isTextBox: true });
  }

  // ---------------------------------------------------------------- 2. Team (gear-timeline rings on a wave)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'The team', 'Team Sacred_coders');
    const people = [
      ['KH', 'Khushi', '1DS23EI028'],
      ['IS', 'Inchara Swamy', '1DS23EI022'],
      ['KM', 'Kartik Mishra', '1DS24EI026'],
    ];
    const xs = [2.85, 6.67, 10.49], yc = 3.55, D = 2.3;
    // wave connecting the three
    s.addShape(pres.shapes.BLOCK_ARC, { x: 2.85, y: yc - 1.91, w: 3.82, h: 3.82, angleRange: [180, 360], arcThicknessRatio: 0.07, fill: { color: C.good }, line: { type: 'none' } });
    s.addShape(pres.shapes.BLOCK_ARC, { x: 6.67, y: yc - 1.91, w: 3.82, h: 3.82, angleRange: [0, 180], arcThicknessRatio: 0.07, fill: { color: C.warn }, line: { type: 'none' } });
    people.forEach(([ini, name, usn], i) => {
      const x = xs[i];
      s.addShape(pres.shapes.BLOCK_ARC, { x: x - D / 2 - 0.18, y: yc - D / 2 - 0.18, w: D + 0.36, h: D + 0.36, angleRange: [200 + i * 40, 160 + i * 40], arcThicknessRatio: 0.12, fill: { color: STEP[i] }, line: { type: 'none' } });
      s.addShape(pres.shapes.OVAL, { x: x - D / 2, y: yc - D / 2, w: D, h: D, fill: { color: C.card }, line: { color: C.line, width: 1 }, shadow: sh(0.15, 10, 3) });
      s.addText(ini, { x: x - D / 2, y: yc - D / 2, w: D, h: D, fontFace: HEAD, fontSize: 48, bold: true, color: STEP[i], align: 'center', valign: 'middle', margin: 0, isTextBox: true });
      s.addText(name, { x: x - 1.8, y: 5.25, w: 3.6, h: 0.5, fontFace: HEAD, fontSize: 22, bold: true, color: C.ink, align: 'center', margin: 0, isTextBox: true });
      s.addText('USN ' + usn, { x: x - 1.8, y: 5.75, w: 3.6, h: 0.35, fontFace: BODY, fontSize: 15, color: C.muted, align: 'center', margin: 0, isTextBox: true });
    });
    s.addText('Dayananda Sagar College of Engineering, Bengaluru', { x: 0.6, y: 6.35, w: 12.1, h: 0.35, fontFace: BODY, fontSize: 14, color: C.primary, align: 'center', margin: 0, isTextBox: true });
  }

  // ---------------------------------------------------------------- 3. Problem (bubbles on a log scale)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'The problem', 'Calls send pixels. People need the meaning.');
    const items = [
      ['18,100', 'kb/s', 'the camera file of our 41 s talking clip', C.muted],
      ['17.2', 'kb/s', 'the lowest rate AV1 can reach on the public benchmark', C.warn],
      ['3.8', 'kb/s', 'Anamnesis video, same benchmark', C.good],
      ['0.43', 'kb/s', 'Anamnesis words rung, spoken in the person\'s own voice', C.primary],
    ];
    const ds = [2.7, 2.0, 1.6, 1.2];
    let x = 0.7;
    const yc = 3.55;
    items.forEach(([n, u, label, col], i) => {
      const d = ds[i];
      s.addShape(pres.shapes.OVAL, { x, y: yc - d / 2, w: d, h: d, fill: { color: col }, line: { color: C.white, width: 3 }, shadow: sh(0.2, 10, 3) });
      s.addText([{ text: n, options: { fontSize: d > 2 ? 30 : 24, bold: true, breakLine: true } }, { text: u, options: { fontSize: 13 } }], { x, y: yc - d / 2, w: d, h: d, fontFace: HEAD, color: C.white, align: 'center', valign: 'middle', margin: 0, isTextBox: true });
      s.addText(label, { x: x + d / 2 - 1.25, y: 5.2, w: 2.5, h: 0.75, fontFace: BODY, fontSize: 13, color: C.ink, align: 'center', margin: 0, isTextBox: true });
      if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + d + 0.375, y: yc - 0.14, w: 0.45, h: 0.28, fill: { color: C.line }, line: { type: 'none' } });
      x += d + 1.2;
    });
    s.addText('Circle sizes on a log scale.  Who feels it: people on 2G or patchy signal, small data packs, trains, villages, disaster zones.', { x: 0.6, y: 6.4, w: 12.1, h: 0.4, fontFace: BODY, fontSize: 13, italic: true, color: C.muted, margin: 0, isTextBox: true });
  }

  // ---------------------------------------------------------------- 4. What crosses the link (radial wedges)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'The idea', 'Send the story: one .anam file instead of pixels');
    const cx = 4.35, cy = 4.3;
    s.addShape(pres.shapes.OVAL, { x: cx - 2.35, y: cy - 2.35, w: 4.7, h: 4.7, fill: { color: C.card }, line: { color: C.line, width: 1 }, shadow: sh(0.15, 12, 3) });
    const chunks = [
      ['PHOT', '2.55', C.crit, 'Key photos (AV1 still), 1–3 per call, chosen by Aletheia', 2.45],
      ['MOTN', '2.81', C.primary, 'Head pose + 63 expression values per frame, 8-bit, only what changed', 2.75],
      ['VOIC', '2.20', C.good, 'Mimi speech tokens: the voice', 2.6],
      ['WORD', '0.24', C.warn, 'Transcript with word times (captions, search)', 2.3],
      ['EVNT', '0.09', C.muted, '"smiles", "looks left", "says: …"', 2.15],
    ];
    chunks.forEach(([tag, kbps, col, desc, r], i) => {
      const a0 = 270 + i * 36, a1 = a0 + 36;
      s.addShape(pres.shapes.PIE, { x: cx - r, y: cy - r, w: 2 * r, h: 2 * r, angleRange: [a0 % 360, a1 % 360], fill: { color: col }, line: { color: C.bg, width: 2 } });
      const [tx, ty] = polar(cx, cy, (0.8 + r) / 2 + 0.12, (a0 + 18) % 360);
      s.addText([{ text: tag, options: { bold: true, fontSize: 13, breakLine: true } }, { text: kbps + ' kb/s', options: { fontSize: 11 } }], { x: tx - 0.6, y: ty - 0.3, w: 1.2, h: 0.6, fontFace: BODY, color: C.white, align: 'center', valign: 'middle', margin: 0, isTextBox: true });
      // legend row
      const ly = 1.85 + i * 0.95;
      s.addShape(pres.shapes.OVAL, { x: 8.1, y: ly + 0.05, w: 0.34, h: 0.34, fill: { color: col }, line: { type: 'none' } });
      s.addText([{ text: tag + '  ', options: { bold: true, color: col } }, { text: kbps + ' kb/s', options: { color: C.muted } }], { x: 8.6, y: ly, w: 4.2, h: 0.32, fontFace: BODY, fontSize: 14, margin: 0, isTextBox: true });
      s.addText(desc, { x: 8.6, y: ly + 0.32, w: 4.2, h: 0.5, fontFace: BODY, fontSize: 12, color: C.ink, margin: 0, isTextBox: true });
    });
    s.addShape(pres.shapes.OVAL, { x: cx - 0.85, y: cy - 0.85, w: 1.7, h: 1.7, fill: { color: C.card }, line: { color: C.line, width: 1 }, shadow: sh(0.25, 8, 2) });
    s.addText([{ text: '8.0', options: { fontSize: 28, bold: true, color: C.primary, breakLine: true } }, { text: 'kb/s, voice incl.', options: { fontSize: 10, color: C.muted } }], { x: cx - 0.85, y: cy - 0.85, w: 1.7, h: 1.7, fontFace: HEAD, align: 'center', valign: 'middle', margin: 0, isTextBox: true });
    s.addText([{ text: '.anam', options: { fontFace: HEAD, fontSize: 26, bold: true, color: C.primary, breakLine: true } }, { text: '41 s talking clip: 92.9 MB camera file → 40.9 kB', options: { fontSize: 12, color: C.ink, breakLine: true } }, { text: '2,271× smaller', options: { fontSize: 14, bold: true, color: C.good } }], { x: cx - 2.15, y: cy - 1.05, w: 1.25, h: 2.1, fontFace: BODY, margin: 0, valign: 'middle', isTextBox: true });
  }

  // ---------------------------------------------------------------- 5. Architecture (winding step path)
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
      ['.anam bitstream', 'the link', 'One file of chunks: photo once, 69 numbers per frame, voice tokens, words, events. 8 kb/s with voice.', I.signal],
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

  // ---------------------------------------------------------------- 6. Semantic ladder (stacked 3D discs)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'One file, three decoders', 'The semantic ladder: lose a layer, keep the call');
    const discs = [
      ['Full', '7.99', 'photo + real motion + voice + words', 'Face from the real motion; voice from Mimi tokens.', C.primary, C.primaryDk, 5.6, 4.45],
      ['Voice', '5.18', 'photo + voice + words', 'Face motion generated from the voice (Ditto).', C.good, C.goodDk, 4.4, 3.4],
      ['Words', '0.43', 'photo + words + an 8 s voice sample', 'Cloned voice (own sample only, watermarked) drives the face.', C.warn, C.warnDk, 3.2, 2.35],
    ];
    const cx = 3.75;
    discs.forEach(([name, kb, what, how, col, dk, w, y], i) => {
      const h = w * 0.27, t = 0.3, x = cx - w / 2 + (i - 1) * 0.15;
      s.addShape(pres.shapes.OVAL, { x, y: y + t, w, h, fill: { color: dk }, line: { type: 'none' }, shadow: i === 0 ? sh(0.3, 18, 8) : undefined });
      s.addShape(pres.shapes.RECTANGLE, { x, y: y + h / 2, w, h: t, fill: { color: dk }, line: { type: 'none' } });
      s.addShape(pres.shapes.OVAL, { x, y, w, h, fill: { color: col }, line: { color: dk, width: 0.5 } });
      s.addText(name, { x, y, w, h, fontFace: HEAD, fontSize: 18, bold: true, color: C.white, align: 'center', valign: 'middle', margin: 0, isTextBox: true });
      // leader line to the card
      const ly = y + h / 2;
      s.addShape(pres.shapes.LINE, { x: x + w, y: ly, w: 7.2 - (x + w), h: 0, line: { color: col, width: 1.25, dashType: 'dash' } });
      s.addShape(pres.shapes.OVAL, { x: 7.1, y: ly - 0.07, w: 0.14, h: 0.14, fill: { color: col }, line: { type: 'none' } });
      card(s, 7.35, ly - 0.55, 5.4, 1.1);
      s.addText([{ text: kb, options: { fontSize: 28, bold: true, color: col } }, { text: ' kb/s', options: { fontSize: 13, color: C.muted } }], { x: 7.5, y: ly - 0.5, w: 1.9, h: 1.0, fontFace: HEAD, valign: 'middle', margin: 0, isTextBox: true });
      s.addText([{ text: what, options: { bold: true, color: C.ink, breakLine: true } }, { text: how, options: { color: C.ink } }], { x: 9.4, y: ly - 0.5, w: 3.25, h: 1.0, fontFace: BODY, fontSize: 12, valign: 'middle', margin: 0, isTextBox: true });
    });
    s.addText('Rates measured on our 41 s talking clip. The receiver falls back a rung automatically when a layer is lost.', { x: 0.6, y: 6.45, w: 12.1, h: 0.35, fontFace: BODY, fontSize: 12, italic: true, color: C.muted, margin: 0, isTextBox: true });
  }

  // ---------------------------------------------------------------- 7. GenAI inside (orbit)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'Where the generative AI is', 'Six open models, two of our own');
    const cx = 3.55, cy = 4.15;
    for (const [w, h, rot, dash] of [[5.6, 1.9, -20, 'solid'], [5.2, 1.5, 32, 'dash'], [4.4, 1.3, 78, 'solid']])
      s.addShape(pres.shapes.OVAL, { x: cx - w / 2, y: cy - h / 2, w, h, rotate: rot, fill: { type: 'none' }, line: { color: C.muted, width: 1, dashType: dash } });
    s.addShape(pres.shapes.OVAL, { x: cx - 1.15, y: cy - 1.15, w: 2.3, h: 2.3, fill: { color: C.warn }, line: { color: C.warn }, shadow: sh(0.3, 16, 6) });
    s.addShape(pres.shapes.OVAL, { x: cx - 0.8, y: cy - 0.95, w: 1.0, h: 0.75, fill: { color: 'E3A867', transparency: 35 }, line: { type: 'none' } });
    s.addText([{ text: '.anam', options: { fontSize: 22, bold: true, breakLine: true } }, { text: 'one meaning', options: { fontSize: 12 } }], { x: cx - 1.15, y: cy - 1.15, w: 2.3, h: 2.3, fontFace: HEAD, color: C.white, align: 'center', valign: 'middle', margin: 0, isTextBox: true });
    for (const [a, r, d] of [[200, 2.75, 0.2], [20, 2.75, 0.14], [110, 1.6, 0.18], [300, 1.9, 0.12], [250, 2.4, 0.22]]) {
      const [x, y] = polar(cx, cy, r, a);
      s.addShape(pres.shapes.OVAL, { x: x - d / 2, y: y - d / 2, w: d, h: d, fill: { color: C.ink }, line: { type: 'none' } });
    }
    const rows = [
      ['LivePortrait', 'reads face motion; redraws the person from one photo', C.primary, 'open'],
      ['Mimi', 'speech tokens: the whole voice in 2.2 kb/s', C.good, 'open'],
      ['Whisper', 'the words, with times, for captions and events', C.good, 'open'],
      ['Ditto', 'face motion generated from the voice alone', C.primary, 'open'],
      ['Chatterbox', 'the person\'s own voice from words (guarded clone)', C.crit, 'open'],
      ['SD-Turbo', 'film-style cartoon of the caller', C.warn, 'open'],
      ['Face tokens', 'a motion vocabulary we trained (RAVDESS, Kaggle)', C.primary, 'trained'],
      ['Cartoon network', 'SD-Turbo distilled into a fast student we trained', C.warn, 'trained'],
    ];
    rows.forEach(([name, what, col, kind], i) => {
      const y = 1.7 + i * 0.63;
      s.addShape(pres.shapes.OVAL, { x: 7.0, y, w: 0.42, h: 0.42, fill: { color: col }, line: { type: 'none' } });
      s.addText(String(i + 1), { x: 7.0, y, w: 0.42, h: 0.42, fontFace: HEAD, fontSize: 13, bold: true, color: C.white, align: 'center', valign: 'middle', margin: 0, isTextBox: true });
      s.addText([{ text: name + '   ', options: { bold: true, color: C.ink } }, { text: what, options: { color: C.ink } }], { x: 7.55, y: y - 0.02, w: 4.0, h: 0.46, fontFace: BODY, fontSize: 12.5, valign: 'middle', margin: 0, isTextBox: true });
      chip(s, kind === 'trained' ? 'trained by us' : 'open model', kind === 'trained' ? 'good' : 'warn', 11.6, y + 0.06, 1.25);
    });
  }

  // ---------------------------------------------------------------- 8. What we trained
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'What we trained', 'Two models of our own, trained on free Kaggle GPUs');
    const cols = [
      ['Face tokens v1', 'done', 'good', I.smile, C.primary, [
        ['0.12–0.5', 'kb/s motion (was 2.09)'], ['0.88', 'identity on unseen people'], ['0.68', 'expression correlation (v1 codec 0.94)']],
        'A 1-D conv encoder + residual vector quantiser + causal prior, like SoundStream for faces. Actors 1–20 train, 21–24 test.'],
      ['Face tokens v2', R.ft2.status, R.ft2.kind, I.microchip, C.good, R.ft2.stats, R.ft2.note],
      ['Cartoon network', R.toon.status, R.toon.kind, I.flask, C.warn, R.toon.stats, R.toon.note],
    ];
    cols.forEach(([name, status, kind, ic, col, stats, note], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 1.75, 3.85, 5.0);
      s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: 1.95, w: 0.6, h: 0.6, fill: { color: col }, line: { type: 'none' } });
      s.addImage({ data: ic, x: x + 0.4, y: 2.1, w: 0.3, h: 0.3 });
      s.addText(name, { x: x + 1.0, y: 1.95, w: 2.7, h: 0.6, fontFace: HEAD, fontSize: 19, bold: true, color: C.ink, valign: 'middle', margin: 0, isTextBox: true });
      chip(s, status, kind, x + 0.25, 2.75, 1.9);
      stats.forEach(([n, l], k) => {
        const y = 3.25 + k * 0.82;
        s.addText(n, { x: x + 0.25, y, w: 3.4, h: 0.45, fontFace: HEAD, fontSize: 24, bold: true, color: col, margin: 0, isTextBox: true });
        s.addText(l, { x: x + 0.25, y: y + 0.43, w: 3.4, h: 0.3, fontFace: BODY, fontSize: 11.5, color: C.muted, margin: 0, isTextBox: true });
      });
      s.addText(note, { x: x + 0.25, y: 5.75, w: 3.4, h: 0.9, fontFace: BODY, fontSize: 11, color: C.ink, margin: 0, valign: 'top', isTextBox: true });
    });
  }

  // ---------------------------------------------------------------- 9. Benchmark
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'Public benchmark', '4.5× less than the lowest rate AV1 can reach');
    card(s, 0.6, 1.7, 7.4, 5.05);
    s.addChart(pres.charts.BAR, [{ name: 'Video bit rate (kb/s)', labels: ['Anamnesis', 'H.264 (picture breaks)', 'AV1, lowest it reached', 'H.265, lowest it reached'], values: [3.8, 8.5, 17.2, 23.4] }], {
      x: 0.8, y: 1.85, w: 7.0, h: 4.4, barDir: 'bar', chartColors: [C.good, C.muted, C.warn, C.muted], showLegend: false,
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

  // ---------------------------------------------------------------- 10. Same moment, three ways (real frames)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'See it', 'Same moment, three ways: camera, Anamnesis, AV1');
    card(s, 0.6, 1.65, 12.15, 5.1);
    const iw = 11.2, ih = iw * 511 / 1581, ix = 1.075, iy = 1.85, pw = iw * 511 / 1581, gp = iw * 24 / 1581;
    s.addImage({ path: 'assets/compare_3way.jpg', x: ix, y: iy, w: iw, h: ih });
    const labels = [
      ['The camera, at the sender', 'never sent', C.ink],
      ['Anamnesis: 8.0 kb/s', 'all-in, voice included; redrawn from the 40.9 kB .anam file', C.good],
      ['AV1, asked for 5.8 kb/s', 'used 21.4 kb/s, 2.7x our bits, and still breaks into blocks', C.crit],
    ];
    labels.forEach(([t, d, col], i) => {
      s.addText([{ text: t, options: { bold: true, color: col, breakLine: true } }, { text: d, options: { color: C.muted, fontSize: 12 } }],
        { x: ix + i * (pw + gp), y: iy + ih + 0.12, w: pw, h: 0.72, fontFace: BODY, fontSize: 15, margin: 0, valign: 'top', isTextBox: true });
    });
    s.addText('The same frame (14.0 s) of our 41 s talking clip. Anamnesis is redrawn by the GenAI decoder (rendered offline); AV1 runs in its real-time call mode.',
      { x: ix, y: 6.38, w: iw, h: 0.3, fontFace: BODY, fontSize: 11, italic: true, color: C.muted, margin: 0, isTextBox: true });
  }

  // ---------------------------------------------------------------- 11. Four ways to be seen (live demo)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'Live demo', 'Four ways to be seen, chosen by the caller');
    card(s, 0.6, 1.7, 6.0, 2.5);
    s.addImage({ path: 'assets/toon_pairs.jpg', x: 0.75, y: 1.85, w: 5.7, h: 5.7 * 480 / 1968 });
    s.addText([{ text: 'Camera, then film-style cartoon  ', options: { bold: true, color: C.warn } }, { text: 'two moments of our 12 s clip: same motion, same voice; the real face is not sent', options: { color: C.ink } }], { x: 0.75, y: 3.35, w: 5.7, h: 0.75, fontFace: BODY, fontSize: 12.5, margin: 0, valign: 'middle', isTextBox: true });
    card(s, 0.6, 4.35, 6.0, 2.4);
    s.addImage({ path: 'assets/toon_expressions.jpg', x: 0.75, y: 4.5, w: 5.7, h: 5.7 * 480 / 1968 });
    s.addText([{ text: 'The cartoon keeps your expressions  ', options: { bold: true, color: C.good } }, { text: 'brows, mouth and gaze follow the real motion, frame by frame', options: { color: C.ink } }], { x: 0.75, y: 6.0, w: 5.7, h: 0.65, fontFace: BODY, fontSize: 12.5, margin: 0, valign: 'middle', isTextBox: true });
    const ways = [
      ['Your real face', 'one photo, then only motion: about 4 kb/s', C.primary, I.video],
      ['Film-style cartoon', 'the real face never leaves the sender', C.warn, I.smile],
      ['3D cartoon avatar', 'look from 14 bytes; male/female estimate is local and can be changed', C.good, I.users],
      ['3D head', 'for full privacy: only the motion is sent', C.crit, I.lock],
    ];
    ways.forEach(([t, d, col, ic], i) => {
      const y = 1.75 + i * 0.82;
      s.addShape(pres.shapes.OVAL, { x: 7.0, y, w: 0.55, h: 0.55, fill: { color: col }, line: { type: 'none' } });
      s.addImage({ data: ic, x: 7.135, y: y + 0.135, w: 0.28, h: 0.28 });
      s.addText([{ text: t, options: { bold: true, color: C.ink, breakLine: true } }, { text: d, options: { color: C.muted, fontSize: 11.5 } }], { x: 7.7, y: y - 0.05, w: 5.1, h: 0.68, fontFace: BODY, fontSize: 14, margin: 0, valign: 'middle', isTextBox: true });
    });
    s.addText('ALSO IN THE LIVE CALL', { x: 7.0, y: 5.15, w: 5.8, h: 0.3, fontFace: BODY, fontSize: 11, bold: true, color: C.good, charSpacing: 2, margin: 0, isTextBox: true });
    [['Start / End call', 'good'], ['Background blur', 'good'], ['Auto key-photo refresh', 'good'], ['Room refresh', 'good'], ['Side-by-side VP8 call', 'warn'], ['Captions + translation', 'good']].forEach(([t, k], i) => {
      chip(s, t, k, 7.0 + (i % 2) * 2.95, 5.55 + Math.floor(i / 2) * 0.42, 2.8);
    });
  }

  // ---------------------------------------------------------------- 12. Privacy and safety (concentric rings)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'Privacy and safety by design', 'What stays on your device stays on your device');
    const cx = 3.4, cy = 4.2;
    [[4.6, C.goodBg, C.good], [3.3, 'D3E3DA', C.good], [2.0, C.good, C.good]].forEach(([d, f, l]) =>
      s.addShape(pres.shapes.OVAL, { x: cx - d / 2, y: cy - d / 2, w: d, h: d, fill: { color: f }, line: { color: l, width: 1 } }));
    s.addImage({ data: I.shield, x: cx - 0.35, y: cy - 0.55, w: 0.7, h: 0.7 });
    s.addText('your device', { x: cx - 1.0, y: cy + 0.2, w: 2.0, h: 0.4, fontFace: BODY, fontSize: 13, bold: true, color: C.white, align: 'center', margin: 0, isTextBox: true });
    s.addText('only the story crosses', { x: cx - 1.6, y: cy - 1.55, w: 3.2, h: 0.3, fontFace: BODY, fontSize: 11, color: C.goodTx, align: 'center', margin: 0, isTextBox: true });
    s.addText('the receiver redraws it', { x: cx - 1.6, y: cy - 2.2, w: 3.2, h: 0.3, fontFace: BODY, fontSize: 11, color: C.goodTx, align: 'center', margin: 0, isTextBox: true });
    const items = [
      ['Voice clone', 'only from your own consented sample, offline, watermarked or nothing'],
      ['Cartoon calls', 'made on the sender; the real photo and face never leave it'],
      ['Avatar look', '14 bytes, never a picture; the male/female estimate is local, shown, overridable, never stored'],
      ['Background blur', 'the room is blurred before encoding, so it is never sent'],
      ['Training data', 'public datasets only (RAVDESS, FFHQ); no team recording was uploaded'],
    ];
    items.forEach(([t, d], i) => {
      const y = 1.75 + i * 0.98;
      card(s, 7.0, y, 5.75, 0.85);
      s.addShape(pres.shapes.OVAL, { x: 7.18, y: y + 0.2, w: 0.45, h: 0.45, fill: { color: C.good }, line: { type: 'none' } });
      s.addImage({ data: I.lock, x: 7.3, y: y + 0.32, w: 0.21, h: 0.21 });
      s.addText([{ text: t + '   ', options: { bold: true, color: C.ink } }, { text: d, options: { color: C.ink } }], { x: 7.8, y: y + 0.05, w: 4.85, h: 0.75, fontFace: BODY, fontSize: 12.5, valign: 'middle', margin: 0, isTextBox: true });
    });
  }

  // ---------------------------------------------------------------- 13. Novelty (vertical snake)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'What is new', 'Eight things Anamnesis adds to prior work');
    s.addText('Prior work we cite: MPEG-4 face animation (1999), NVIDIA talking-head calls (CVPR 2021), Stanford Txt2Vid (2021), JVET generative face video.', { x: 0.6, y: 1.4, w: 12.1, h: 0.3, fontFace: BODY, fontSize: 11.5, italic: true, color: C.muted, margin: 0, isTextBox: true });
    const items = [
      'One file, three rungs: 8 kb/s video down to 0.43 kb/s words',
      'Aletheia: the encoder runs the decoder; key photos 12 → 3',
      'Voice and words counted in the bit rate, not left out',
      'Repair layer: pixels only where the generator fails (hands)',
      'Face tokens: a motion vocabulary we trained on a free GPU',
      'Safe voice cloning: consent, own sample, offline, watermark',
      'Readable file: "smiles 38.7 s", "says: …", searchable',
      'Borrowed from CELP, DTX, dead reckoning, FACS, Shannon',
    ];
    const cx = 6.67, y0 = 2.05, st = 0.66, d = 0.42;
    for (let i = 0; i < 7; i++)
      s.addShape(pres.shapes.BLOCK_ARC, { x: cx - st / 2, y: y0 + i * st, w: st, h: st, angleRange: i % 2 ? [90, 270] : [270, 90], arcThicknessRatio: 0.3, fill: { color: STEP[i % 4] }, line: { type: 'none' } });
    items.forEach((t, i) => {
      const y = y0 + i * st;
      circleNum(s, cx, y, d, STEP[i % 4], String(i + 1), 14);
      const left = i % 2 === 1;
      s.addShape(pres.shapes.LINE, { x: left ? cx - 1.0 : cx + 0.45, y, w: 0.55, h: 0, line: { color: STEP[i % 4], width: 1 } });
      s.addText(t, { x: left ? 0.6 : cx + 1.1, y: y - 0.25, w: 4.95, h: 0.5, fontFace: BODY, fontSize: 13.5, color: C.ink, align: left ? 'right' : 'left', valign: 'middle', margin: 0, isTextBox: true });
    });
  }

  // ---------------------------------------------------------------- 14. Where we lose
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'Honest limits', 'Where we lose, said before you find it');
    const L = [
      ['LPIPS 0.149 vs 0.115', 'AV1 at 17 kb/s still scores better on picture error.', 'crit'],
      ['PSNR 18 vs 32 dB', 'A generator redraws the face instead of copying pixels; PSNR punishes that.', 'crit'],
      ['Packet-loss guessing', 'Our learned guesser did worse than holding the last frame. Not used.', 'crit'],
      ['Blind test: pilot only', '1 viewer, 10 answers: spotted the reconstruction 10 of 10 times.', 'warn'],
      ['Not real time photoreal', '2.7 s/frame on our laptop; 7.9 frames/s on a free T4. Live mode is real time.', 'warn'],
      ['Big head turns, hands', 'Large turns smear; hands are softer than the face, so a repair layer patches them.', 'warn'],
    ];
    L.forEach(([t, d, k], i) => {
      const x = 0.6 + (i % 3) * 4.1, y = 1.75 + Math.floor(i / 3) * 2.5;
      card(s, x, y, 3.85, 2.25);
      chip(s, k === 'crit' ? 'we lose' : 'limit', k, x + 0.25, y + 0.25, 1.3);
      s.addText(t, { x: x + 0.25, y: y + 0.7, w: 3.4, h: 0.5, fontFace: HEAD, fontSize: 18, bold: true, color: C.ink, margin: 0, isTextBox: true });
      s.addText(d, { x: x + 0.25, y: y + 1.2, w: 3.4, h: 0.9, fontFace: BODY, fontSize: 12.5, color: C.ink, margin: 0, valign: 'top', isTextBox: true });
    });
  }

  // ---------------------------------------------------------------- 15. Impact and next steps (step row)
  {
    const s = pres.addSlide({ masterName: 'CONTENT' });
    header(s, 'Impact and next steps', 'Who it helps, and what we build next');
    const uses = [
      ['2G and patchy links', 'a recognisable face and voice at the rate of a voice call', I.signal, C.primary],
      ['Disaster zones', 'the words rung still works when almost nothing gets through', I.bolt, C.crit],
      ['Lectures and archives', 'the .anam file is captioned and searchable for free', I.book, C.warn],
    ];
    uses.forEach(([t, d, ic, col], i) => {
      const x = 0.6 + i * 3.1;
      s.addShape(pres.shapes.OVAL, { x: x + 1.0, y: 1.75, w: 0.9, h: 0.9, fill: { color: col }, line: { color: C.white, width: 2 }, shadow: sh(0.2, 6, 2) });
      s.addImage({ data: ic, x: x + 1.225, y: 1.975, w: 0.45, h: 0.45 });
      s.addText(t, { x, y: 2.8, w: 2.9, h: 0.4, fontFace: HEAD, fontSize: 16, bold: true, color: col, align: 'center', margin: 0, isTextBox: true });
      s.addShape(pres.shapes.RECTANGLE, { x: x + 0.7, y: 3.25, w: 1.5, h: 0.06, fill: { color: col }, line: { type: 'none' } });
      s.addText(d, { x, y: 3.4, w: 2.9, h: 0.8, fontFace: BODY, fontSize: 12, color: C.ink, align: 'center', margin: 0, isTextBox: true });
    });
    card(s, 0.6, 4.6, 12.15, 2.15);
    s.addText('NEXT', { x: 0.85, y: 4.75, w: 2, h: 0.3, fontFace: BODY, fontSize: 11, bold: true, color: C.good, charSpacing: 2, margin: 0, isTextBox: true });
    const next = ['A blind test with 10+ new viewers', 'Real-time photoreal decoder on an RTX 3060-class GPU', 'Bigger face-token model, more speakers'];
    next.forEach((t, i) => {
      const x = 0.85 + i * 3.0;
      circleNum(s, x + 0.25, 5.55, 0.45, STEP[i], String(i + 1), 13);
      s.addText(t, { x: x + 0.6, y: 5.2, w: 2.3, h: 0.75, fontFace: BODY, fontSize: 12.5, color: C.ink, valign: 'middle', margin: 0, isTextBox: true });
    });
    s.addText('Built at zero cost: open models, free Kaggle GPUs, a laptop with no NVIDIA GPU.', { x: 0.85, y: 6.2, w: 11.6, h: 0.4, fontFace: BODY, fontSize: 12, italic: true, color: C.muted, margin: 0, isTextBox: true });
  }

  // ---------------------------------------------------------------- 16. Thank you
  {
    const s = pres.addSlide({ masterName: 'DARK' });
    const cx = 10.0, cy = 3.75;
    [[5.2, 0.1], [4.0, 0.14], [2.8, 0.2]].forEach(([d, t], i) =>
      s.addShape(pres.shapes.BLOCK_ARC, { x: cx - d / 2, y: cy - d / 2, w: d, h: d, angleRange: [120 * i, 120 * i + 250], arcThicknessRatio: t, fill: { color: [C.good, C.warn, 'E1ECE6'][i] }, line: { type: 'none' } }));
    s.addText('ἀ', { x: cx - 1.0, y: cy - 1.0, w: 2.0, h: 2.0, fontFace: HEAD, fontSize: 60, color: C.white, align: 'center', valign: 'middle', margin: 0, isTextBox: true });
    s.addText('Thank you', { x: 0.7, y: 2.0, w: 6.5, h: 1.1, fontFace: HEAD, fontSize: 60, bold: true, color: C.white, margin: 0, isTextBox: true });
    s.addText('Questions welcome. The live demo is running.', { x: 0.7, y: 3.15, w: 6.5, h: 0.5, fontFace: HEAD, fontSize: 22, italic: true, color: 'F5E7D2', margin: 0, isTextBox: true });
    s.addText([
      { text: 'Team Sacred_coders', options: { bold: true, color: C.white, breakLine: true } },
      { text: 'Khushi  ·  1DS23EI028', options: { color: 'D6E2DC', breakLine: true } },
      { text: 'Inchara Swamy  ·  1DS23EI022', options: { color: 'D6E2DC', breakLine: true } },
      { text: 'Kartik Mishra  ·  1DS24EI026', options: { color: 'D6E2DC' } },
    ], { x: 0.7, y: 4.4, w: 6.5, h: 1.6, fontFace: BODY, fontSize: 16, margin: 0, paraSpaceAfter: 4, isTextBox: true });
  }

  await pres.writeFile({ fileName: 'Anamnesis_Sacred_coders.pptx' });
  console.log('wrote Anamnesis_Sacred_coders.pptx');
})();
