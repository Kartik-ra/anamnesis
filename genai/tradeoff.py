# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Size vs quality vs compute trade-off for the motion layer (problem statement sections 6 and 21).

The same extracted motion (motion.npy) is coded at several operating points, from "send everything"
to "send very little", and each point is measured:
  bytes     real bitstream size after lzma, in bits per second
  pose      median head-angle error in degrees vs the uncoded motion
  expr      RMS error of the 63 expression values vs the uncoded motion
  packets   how many frames carried a packet (DTX skips the rest)
With --render, a short stretch is also rendered at every point with the clip's first key photo and
compared with the render of the uncoded motion: PSNR and SSIM of the face picture show what the
codec loses on its own (the generator's own loss is the same for every point).

usage (audio venv): python tradeoff.py runs/<name> [--render START_S LEN_S] -> runs/<name>/tradeoff.json"""
import json
import lzma
import os
import sys
import time

import numpy as np

import anam

POINTS = [  # label, dead band (pose, position/scale, expression) in quantisation steps, frame stride
    ('lossless 8-bit', (0, 0, 0), 1),
    ('fine', (1, 1, 1), 1),
    ('default', (1, 1, 2), 1),
    ('coarse', (2, 2, 4), 1),
    ('very coarse', (3, 3, 6), 1),
    ('default @12.5 Hz', (1, 1, 2), 2),
    ('default @6.25 Hz', (1, 1, 2), 4),
]


def code(vals, dead, stride, fps):
    sub = vals[::stride]
    raw = anam.motion_encode(sub, fps=fps / stride, dead=dead)
    lz = lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)
    dec = anam.motion_decode(raw, len(sub))
    if stride > 1:  # the decoder interpolates between the frames it was sent
        t_sub = np.arange(len(sub)) * stride
        t = np.arange(len(vals))
        dec = np.stack([np.interp(t, t_sub, dec[:, c]) for c in range(dec.shape[1])], 1).astype(np.float32)
    return len(lz), dec, len(raw)


def ssim(a, b):
    import cv2
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = cv2.GaussianBlur(a, (11, 11), 1.5), cv2.GaussianBlur(b, (11, 11), 1.5)
    va = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a ** 2
    vb = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b ** 2
    cov = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return float(m.mean())


def main():
    run = sys.argv[1]
    render = '--render' in sys.argv
    vals = np.load(os.path.join(run, 'motion.npy')).astype(np.float32)
    fps = 25
    n = len(vals)
    dur = n / fps
    rows = []
    for label, dead, stride in POINTS:
        t0 = time.time()
        nbytes, dec, raw = code(vals, dead, stride, fps)
        enc_ms = (time.time() - t0) * 1000
        pose = np.abs(dec[:, :3] - vals[:, :3])
        expr = np.sqrt(((dec[:, 6:] - vals[:, 6:]) ** 2).mean())
        rows.append({'point': label, 'dead_band': dead, 'stride': stride, 'bytes': nbytes,
                     'bps': nbytes * 8 / dur, 'pose_err_deg_median': float(np.median(pose)),
                     'pose_err_deg_p95': float(np.percentile(pose, 95)), 'expr_rms': float(expr),
                     'code_ms_total': enc_ms, '_dec': dec})
        print(f"{label:18s} {nbytes * 8 / dur:7.0f} b/s  pose {np.median(pose):.2f} deg (p95 {np.percentile(pose, 95):.2f})"
              f"  expr rms {expr:.4f}", flush=True)

    if render:
        import cv2
        from lp import LivePortrait
        i = sys.argv.index('--render')
        s0, ln = int(float(sys.argv[i + 1]) * fps), int(float(sys.argv[i + 2]) * fps)
        keys = json.load(open(os.path.join(run, 'keys.json')))['keys'] if os.path.exists(os.path.join(run, 'keys.json')) else [0]
        key = max([k for k in keys if k <= s0] or [keys[0]])
        src = cv2.cvtColor(cv2.imread(os.path.join(run, 'orig', f'{key:05d}.png')), cv2.COLOR_BGR2RGB)
        lp = LivePortrait()
        lp.set_source(cv2.resize(src, (256, 256), interpolation=cv2.INTER_AREA))
        t0 = time.time()
        ref = [cv2.cvtColor(lp.render(vals[f]), cv2.COLOR_RGB2GRAY) for f in range(s0, s0 + ln)]
        ms = (time.time() - t0) / ln * 1000
        print(f'reference render: {ms:.0f} ms/frame', flush=True)
        for r in rows:
            if r['point'] == 'lossless 8-bit' or True:
                psnr, ss = [], []
                for k, f in enumerate(range(s0, s0 + ln)):
                    if np.abs(r['_dec'][f] - vals[f]).max() == 0:
                        img = ref[k]
                    else:
                        img = cv2.cvtColor(lp.render(r['_dec'][f]), cv2.COLOR_RGB2GRAY)
                    mse = ((img.astype(np.float64) - ref[k]) ** 2).mean()
                    psnr.append(99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse))
                    ss.append(ssim(img, ref[k]))
                r['render_psnr_db'] = float(np.mean(psnr))
                r['render_ssim'] = float(np.mean(ss))
                print(f"{r['point']:18s} PSNR {np.mean(psnr):.1f} dB  SSIM {np.mean(ss):.4f}", flush=True)
        for r in rows:
            r['render_segment_s'] = [s0 / fps, ln / fps]
            r['render_ms_per_frame'] = ms
    for r in rows:
        r.pop('_dec')
    json.dump(rows, open(os.path.join(run, 'tradeoff.json'), 'w'), indent=1)
    print('wrote', os.path.join(run, 'tradeoff.json'))


if __name__ == '__main__':
    main()
