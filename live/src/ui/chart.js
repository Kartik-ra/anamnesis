// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// A tiny log-scale bitrate chart (no chart library needed).

export class BitrateChart {
  constructor(canvas, series) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.series = series.map((s) => ({ ...s, data: [] }));
    this.min = 100; // 100 bit/s
    this.max = 2e6; // 2 Mbit/s
  }

  push(values) {
    values.forEach((v, k) => {
      const d = this.series[k].data;
      d.push(v);
      if (d.length > 240) d.shift();
    });
  }

  y(v, h) {
    const lv = Math.log10(Math.max(this.min, Math.min(this.max, v)));
    const a = Math.log10(this.min);
    const b = Math.log10(this.max);
    return h - ((lv - a) / (b - a)) * (h - 16) - 8;
  }

  draw(references = []) {
    const { canvas, ctx } = this;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (canvas.width !== w * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.font = '10px ui-monospace, monospace';
    for (const [v, label] of [[1e2, '100 b/s'], [1e3, '1 kb/s'], [1e4, '10 kb/s'], [1e5, '100 kb/s'], [1e6, '1 Mb/s']]) {
      const yy = this.y(v, h);
      ctx.strokeStyle = 'rgba(31,45,41,0.08)';
      ctx.beginPath(); ctx.moveTo(0, yy); ctx.lineTo(w, yy); ctx.stroke();
      ctx.fillStyle = 'rgba(111,137,125,0.9)';
      ctx.fillText(label, 4, yy - 3);
    }
    for (const r of references) {
      const yy = this.y(r.value, h);
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = r.color;
      ctx.beginPath(); ctx.moveTo(0, yy); ctx.lineTo(w, yy); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = r.color;
      ctx.fillText(r.label, w - ctx.measureText(r.label).width - 4, yy - 3);
    }
    for (const s of this.series) {
      if (s.data.length < 2) continue;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      const step = w / 239;
      const off = 240 - s.data.length;
      s.data.forEach((v, k) => {
        const xx = (off + k) * step;
        const yy = this.y(v, h);
        if (k === 0) ctx.moveTo(xx, yy); else ctx.lineTo(xx, yy);
      });
      ctx.stroke();
      ctx.lineWidth = 1;
    }
  }
}
