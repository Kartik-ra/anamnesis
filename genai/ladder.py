# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""The semantic ladder: one .anam file, several decoders, depending on which layers the receiver has.

  full   key photo + sent motion + voice tokens    (what decode.py does; ~7-8 kb/s)
  voice  key photo + voice tokens, NO motion       the receiver invents the face motion from the voice (Ditto)
  words  key photo + words only, NO motion, NO voice tokens
         the receiver speaks the words (text-to-speech) and invents the face motion from that speech

The problem statement asks: "Can the same semantic representation support different reconstruction methods?"
This renders the same seconds of the same file at each rung, so they can be compared side by side.

usage (audio venv):
  python ladder.py <run> <rung> <motion.npy> <voice.wav> [--start S] [--len L] [--frames DIR]
    motion.npy  T x 69 motion values (from voice2motion.py for the voice/words rungs)
    voice.wav   the soundtrack the receiver plays for this rung
    --frames DIR  use frames already painted in DIR (numbered from frame 0), e.g. the full rung from decode.py
  writes <run>/ladder_<rung>.mp4 (frames cached in <run>/ladder_<rung>.frames, resumable)
"""
import os
import subprocess
import sys
import time

import cv2
import numpy as np

import anam
import photo
from decode import FF, morph


def arg(name, default):
    return float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def main():
    run, rung, mpath, wav = sys.argv[1:5]
    a = anam.read(os.path.join(run, 'clip.anam'))
    fps = a['META']['fps']
    vals = np.load(mpath).astype(np.float32)
    start = int(arg('--start', 0) * fps)
    n = min(len(vals) - start, int(arg('--len', len(vals) / fps) * fps))

    out = os.path.join(run, f'ladder_{rung}.mp4')
    if '--frames' in sys.argv:  # frames already painted (e.g. the full rung = decode.py's output); numbered from 0
        fdir = sys.argv[sys.argv.index('--frames') + 1]
        mux(fdir, start, start, n, fps, wav, out)
        return
    from lp import LivePortrait
    lp = LivePortrait()
    starts, states = [], []
    for f, data in a['PHOT']:
        img = cv2.cvtColor(photo.decode_still(data), cv2.COLOR_BGR2RGB)
        lp.set_source(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA))
        starts.append(f)
        states.append(lp.source_state())
    XF = fps // 2

    def paint(i):  # same key-photo schedule and optical-flow morph as decode.py
        k = max([j for j, f in enumerate(starts) if f <= i] or [0])
        lp.use_state(states[k])
        img = lp.render(vals[i]).astype(np.float32)
        if k > 0 and i - starts[k] < XF:
            t = (i - starts[k] + 1) / (XF + 1)
            t = t * t * (3 - 2 * t)
            lp.use_state(states[k - 1])
            img = morph(lp.render(vals[i]).astype(np.float32), img, t)
        return np.clip(img + 0.5, 0, 255).astype(np.uint8)

    fdir = os.path.join(run, f'ladder_{rung}.frames')
    os.makedirs(fdir, exist_ok=True)
    t0, done = time.time(), 0
    for j in range(n):
        p = os.path.join(fdir, f'{j:05d}.png')
        if not os.path.exists(p):
            cv2.imwrite(p, cv2.cvtColor(paint(start + j), cv2.COLOR_RGB2BGR))
            done += 1
            if done % 25 == 0:
                print(f'{rung}: {j + 1}/{n} frames, {(time.time() - t0) / done:.2f} s/frame', flush=True)
    mux(fdir, 0, start, n, fps, wav, out)


def mux(fdir, first, start, n, fps, wav, out):
    subprocess.run([FF, '-y', '-hide_banner', '-loglevel', 'error', '-framerate', str(fps), '-start_number', str(first),
                    '-i', os.path.join(fdir, '%05d.png'),
                    '-ss', f'{start / fps:.3f}', '-t', f'{n / fps:.3f}', '-i', wav, '-map', '0:v', '-map', '1:a',
                    '-frames:v', str(n), '-c:v', 'libx264', '-crf', '17', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '128k',
                    '-shortest', out], check=True)
    print('wrote', out)


if __name__ == '__main__':
    main()
