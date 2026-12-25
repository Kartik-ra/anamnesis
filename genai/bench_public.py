# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Benchmark on public data, scored the way the generative-face-video-coding literature scores (JVET GFVC: LPIPS,
DISTS; plus identity and PSNR), against standard codecs at matched bitrates.

Test set: one ~30 s "call" per held-out RAVDESS actor (public_data.py calls). For each call:
  * Anamnesis v1 : one key photo (AV1 still) + the 8-bit motion stream (dead band, DTX, lzma); LivePortrait decodes.
  * Face tokens  : the same key photo + learned motion tokens (face_tokens.py) at 2 and 4 levels; same decoder.
  * H.264 / H.265 / AV1 : two-pass at target bitrates, 512x512, 25 frames/s, the same frames.
Every rate counts every byte (key photo included). Video only: the published GFVC benchmarks are video only.

usage: python bench_public.py <calls_dir> <out_dir> [--tokens face_tokens.pt] [--frames N] [--ours-only | --standard-only]
"""
import glob
import json
import lzma
import os
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import torch

import anam
import photo
from lp import LivePortrait

FPS = 25
HERE = os.path.dirname(os.path.abspath(__file__))
FF = photo.FF


# ---- metrics ----------------------------------------------------------------------------------------------------
class Metrics:
    def __init__(self):
        import lpips
        import piq
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.lpips = lpips.LPIPS(net='alex', verbose=False).to(self.dev).eval()
        self.dists = piq.DISTS().to(self.dev).eval()
        self.det = cv2.FaceDetectorYN.create(os.path.join(HERE, 'models', 'face_detection_yunet_2023mar.onnx'), '',
                                             (512, 512), 0.6)
        self.rec = cv2.FaceRecognizerSF.create(os.path.join(HERE, 'models', 'face_recognition_sface_2021dec.onnx'), '')

    def emb(self, bgr):
        self.det.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, f = self.det.detect(bgr)
        if f is None or not len(f):
            return None
        return self.rec.feature(self.rec.alignCrop(bgr, f[0]))

    @torch.no_grad()
    def __call__(self, ref, out, every=5):
        """ref, out: (T, 512, 512, 3) uint8 BGR. Perceptual metrics on every `every`-th frame."""
        idx = np.arange(0, len(ref), every)
        lp, ds, ps, ids = [], [], [], []
        for s in range(0, len(idx), 16):
            j = idx[s:s + 16]
            a = torch.tensor(ref[j][..., ::-1].copy(), device=self.dev).permute(0, 3, 1, 2).float() / 255
            b = torch.tensor(out[j][..., ::-1].copy(), device=self.dev).permute(0, 3, 1, 2).float() / 255
            lp += self.lpips(a * 2 - 1, b * 2 - 1).flatten().tolist()
            ds += [float(self.dists(a[k:k + 1], b[k:k + 1])) for k in range(len(j))]
            mse = ((a - b) ** 2).mean((1, 2, 3))
            ps += (10 * torch.log10(1 / mse.clamp_min(1e-10))).tolist()
        for i in idx[::2]:
            e1, e2 = self.emb(ref[i]), self.emb(out[i])
            if e1 is not None and e2 is not None:
                ids.append(self.rec.match(e1, e2, cv2.FaceRecognizerSF_FR_COSINE))
        return {'lpips': float(np.mean(lp)), 'dists': float(np.mean(ds)), 'psnr': float(np.mean(ps)),
                'identity': float(np.mean(ids)) if ids else None}


# ---- standard codecs --------------------------------------------------------------------------------------------
CODECS = {'h264': ['-c:v', 'libx264', '-preset', 'veryslow'],
          'h265': ['-c:v', 'libx265', '-preset', 'slow', '-x265-params', 'log-level=error'],
          'av1': ['-c:v', 'libaom-av1', '-cpu-used', '4', '-row-mt', '1']}


def standard(frames, codec, kbps):
    """Two-pass encode at a target rate; returns (decoded frames, real kb/s)."""
    T, H, W, _ = frames.shape
    raw = np.ascontiguousarray(frames).tobytes()
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, 'v.mkv')
        base = [FF, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS),
                '-i', '-'] + CODECS[codec] + ['-b:v', f'{kbps}k', '-pix_fmt', 'yuv420p', '-g', '250']
        for p in (1, 2):
            subprocess.run(base + ['-pass', str(p), '-passlogfile', os.path.join(d, 'log')] +
                           (['-f', 'null', os.devnull] if p == 1 else [out]), input=raw, check=True, cwd=d)
        size = os.path.getsize(out)
        dec = subprocess.run([FF, '-loglevel', 'error', '-i', out, '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                             capture_output=True, check=True).stdout
    got = np.frombuffer(dec, np.uint8).reshape(-1, H, W, 3)[:T]
    return got, size * 8 / (T / FPS) / 1000


# ---- Anamnesis ----------------------------------------------------------------------------------------------------
def render(lp, key_bytes, motion):
    src = photo.decode_still(key_bytes)
    lp.set_source(cv2.resize(cv2.cvtColor(src, cv2.COLOR_BGR2RGB), (256, 256), interpolation=cv2.INTER_AREA))
    return np.array([cv2.cvtColor(lp.render(v), cv2.COLOR_RGB2BGR) for v in motion], np.uint8)


def main():
    calls_dir, out_dir = sys.argv[1], sys.argv[2]
    a = sys.argv
    tok_path = a[a.index('--tokens') + 1] if '--tokens' in a else None
    nmax = int(a[a.index('--frames') + 1]) if '--frames' in a else None
    os.makedirs(out_dir, exist_ok=True)
    res_path = os.path.join(out_dir, 'bench_public.json')
    rows = json.load(open(res_path)) if os.path.exists(res_path) else []
    done = {(r['call'], r['method']) for r in rows}
    ours, std = '--standard-only' not in a, '--ours-only' not in a
    lp, met = (LivePortrait() if ours else None), Metrics()
    tok = None
    if tok_path:
        import face_tokens
        tok, _ = face_tokens.load(tok_path)
    for path in sorted(glob.glob(os.path.join(calls_dir, '*.npz'))):
        call = os.path.basename(path)[:-4]
        z = np.load(path)
        frames, motion = z['frames'][:nmax], z['motion'][:nmax]
        T = len(frames)
        sec = T / FPS
        key = photo.encode_still(frames[0])
        hdr = 5 + 8 * 3 + 300  # file header, 3 chunk headers, META json (measured ~0.3-0.5 kB)

        def add(method, out, kbps, extra=None):
            t = time.time()
            r = {'call': call, 'method': method, 'kbps': round(kbps, 3), 'seconds': round(sec, 2),
                 **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in met(frames, out).items()}, **(extra or {})}
            rows.append(r)
            json.dump(rows, open(res_path, 'w'), indent=1)
            print(r, f'({time.time() - t:.0f} s to score)', flush=True)

        if ours and (call, 'anamnesis_v1') not in done:
            mot = lzma.compress(anam.motion_encode(motion), preset=9 | lzma.PRESET_EXTREME)
            dec = anam.motion_decode(lzma.decompress(mot), T)
            add('anamnesis_v1', render(lp, key, dec), (len(key) + len(mot) + hdr) * 8 / sec / 1000,
                {'key_bytes': len(key), 'motion_bytes': len(mot)})
        if ours and tok is not None:
            for n_q in (2, 4):
                m = f'face_tokens_q{n_q}'
                if (call, m) in done:
                    continue
                t, _ = tok.encode(motion, n_q)
                dec = tok.decode(t, T)
                bits = len(t) * n_q * 10
                add(m, render(lp, key, dec), (len(key) * 8 + bits + hdr * 8) / sec / 1000,
                    {'key_bytes': len(key), 'motion_bytes': bits // 8, 'note': 'raw 10-bit tokens, no entropy coding'})
        for codec in (CODECS if std else []):
            for kbps in (5, 10, 20, 40, 80):
                m = f'{codec}_{kbps}k'
                if (call, m) in done:
                    continue
                try:
                    out, real = standard(frames, codec, kbps)
                except subprocess.CalledProcessError as e:
                    print('skip', m, e, flush=True)
                    continue
                add(m, out, real, {'target_kbps': kbps})
    # summary: mean over calls per method
    summ = {}
    for r in rows:
        s = summ.setdefault(r['method'], {k: [] for k in ('kbps', 'lpips', 'dists', 'psnr', 'identity')})
        for k in s:
            if r.get(k) is not None:
                s[k].append(r[k])
    summ = {m: {k: round(float(np.mean(v)), 4) for k, v in s.items() if v} for m, s in summ.items()}
    json.dump(summ, open(os.path.join(out_dir, 'bench_summary.json'), 'w'), indent=1)
    for m, s in sorted(summ.items(), key=lambda x: x[1]['kbps']):
        print(f"{m:18s} {s['kbps']:7.2f} kb/s  LPIPS {s['lpips']:.3f}  DISTS {s['dists']:.3f}  PSNR {s['psnr']:.2f}  "
              f"identity {s.get('identity', float('nan')):.3f}")


if __name__ == '__main__':
    main()
