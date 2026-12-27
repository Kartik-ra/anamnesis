// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Receiver-side picture layers, all computed from pictures the receiver already has, using a
// person-segmentation mask it computes itself (so masks cost no bandwidth).
//
//   background : the first picture with the person removed and the hole filled in;
//   body       : the person's shoulders from the first picture (head faded out);
//   head       : each face sample cut out with its own mask (see photoRenderer.js).

const canvasOf = (w, h) => {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c;
};

// The mask as a canvas whose alpha is the person confidence (any size; scaled when drawn).
export function maskCanvas(mask, invert = false) {
  const c = canvasOf(mask.width, mask.height);
  const img = c.getContext('2d').createImageData(mask.width, mask.height);
  for (let i = 0; i < mask.data.length; i++) img.data[i * 4 + 3] = invert ? 255 - mask.data[i] : mask.data[i];
  c.getContext('2d').putImageData(img, 0, 0);
  return c;
}

// Some segmentation models report background confidence; make sure "person" is high at the face.
export function personMask(mask, fx, fy) {
  const x = Math.min(mask.width - 1, Math.max(0, Math.round(fx * mask.width)));
  const y = Math.min(mask.height - 1, Math.max(0, Math.round(fy * mask.height)));
  return mask.data[y * mask.width + x] >= 128 ? mask : { ...mask, data: mask.data.map((v) => 255 - v) };
}

// image with alpha = person mask (optionally times an extra alpha canvas).
export function cutout(image, mask, extra = null) {
  const w = image.width, h = image.height;
  const c = canvasOf(w, h);
  const g = c.getContext('2d');
  g.drawImage(image, 0, 0);
  g.globalCompositeOperation = 'destination-in';
  g.drawImage(maskCanvas(mask), 0, 0, w, h);
  if (extra) g.drawImage(extra, 0, 0, w, h);
  return c;
}

// The background without the person: the hole is filled by normalised blur ("push-pull"
// hole filling at several scales); the rest of the background is kept untouched.
export function cleanPlate(image, mask) {
  const w = image.width, h = image.height;
  // Grow the person region a little so no hair or edge pixels leak into the background.
  const grown = canvasOf(w, h);
  const gg = grown.getContext('2d');
  gg.filter = `blur(${Math.round(w / 40)}px)`;
  gg.drawImage(maskCanvas(mask), 0, 0, w, h);
  gg.filter = 'none';
  const gd = gg.getImageData(0, 0, w, h);
  for (let i = 3; i < gd.data.length; i += 4) gd.data[i] = Math.min(255, gd.data[i] * 5);
  gg.putImageData(gd, 0, 0);

  const bg = canvasOf(w, h);
  const bgg = bg.getContext('2d');
  bgg.drawImage(image, 0, 0);
  bgg.globalCompositeOperation = 'destination-out';
  bgg.drawImage(grown, 0, 0);

  const out = canvasOf(w, h);
  const og = out.getContext('2d');
  // Mean colour as the last resort, then ever finer fills on top.
  const tiny = canvasOf(1, 1);
  tiny.getContext('2d').drawImage(bg, 0, 0, 1, 1);
  const [r, gr, b, a] = tiny.getContext('2d').getImageData(0, 0, 1, 1).data;
  og.fillStyle = a ? `rgb(${r},${gr},${b})` : '#333';
  og.fillRect(0, 0, w, h);
  for (const radius of [w / 4, w / 10, w / 25, w / 60]) {
    const layer = canvasOf(w, h);
    const lg = layer.getContext('2d');
    lg.filter = `blur(${Math.round(radius)}px)`;
    lg.drawImage(bg, 0, 0);
    lg.filter = 'none';
    // Blurring premultiplied colour divides by coverage when read back: a normalised blur.
    const d = lg.getImageData(0, 0, w, h);
    for (let i = 3; i < d.data.length; i += 4) d.data[i] = Math.min(255, d.data[i] * 2.5);
    lg.putImageData(d, 0, 0);
    og.drawImage(layer, 0, 0);
  }
  // Smooth the filled hole a little more, then put the real background back on top: only the
  // area the person covered is invented; everything else stays as sharp as the original.
  const soft = canvasOf(w, h);
  const sg = soft.getContext('2d');
  sg.filter = `blur(${Math.round(w / 80)}px)`;
  sg.drawImage(out, 0, 0);
  sg.filter = 'none';
  sg.drawImage(bg, 0, 0);
  return soft;
}

// Shoulders and chest: the person cut-out with everything above the chin faded away.
export function bodyLayer(image, mask, chinY, faceHeight) {
  const w = image.width, h = image.height;
  const fade = canvasOf(w, h);
  const fg = fade.getContext('2d');
  const grad = fg.createLinearGradient(0, chinY - 0.1 * faceHeight, 0, chinY + 0.25 * faceHeight);
  grad.addColorStop(0, 'rgba(0,0,0,0)');
  grad.addColorStop(1, 'rgba(0,0,0,1)');
  fg.fillStyle = grad;
  fg.fillRect(0, 0, w, h);
  return cutout(image, mask, fade);
}

// Sender-side background blur: the person stays sharp, everything behind is blurred before it is
// encoded. Blurred areas have almost no detail, so a pixel codec spends fewer bits there (and the
// room is private). mask: the person segmentation (person high), reused for a few frames.
const blurTmp = { a: null, b: null };
export function blurBackground(src, mask, g, w, h, px = 10) {
  for (const k of ['a', 'b']) {
    if (!blurTmp[k] || blurTmp[k].width !== w || blurTmp[k].height !== h) blurTmp[k] = canvasOf(w, h);
  }
  const person = blurTmp.a.getContext('2d');
  person.globalCompositeOperation = 'source-over';
  person.clearRect(0, 0, w, h);
  person.drawImage(src, 0, 0, w, h);
  person.globalCompositeOperation = 'destination-in';
  person.filter = `blur(${Math.max(1, Math.round(w / 220))}px)`; // soft edge
  person.drawImage(maskCanvas(mask), 0, 0, w, h);
  person.filter = 'none';
  const back = blurTmp.b.getContext('2d');
  back.filter = `blur(${px}px)`;
  back.drawImage(src, -px, -px, w + 2 * px, h + 2 * px); // oversize so edges do not darken
  back.filter = 'none';
  g.drawImage(blurTmp.b, 0, 0);
  g.drawImage(blurTmp.a, 0, 0);
}
