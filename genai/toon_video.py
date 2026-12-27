# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Animate the film-style cartoon of the caller with the caller's own motion (LivePortrait).

The cartoon key picture (toon.py) is the source; every frame is driven by the same motion numbers the .anam
file carries for the real face. Motion is applied *relative* to the real key frame (how far the head turned
and the face moved since then), because a cartoon face has its own rest shape: bigger eyes, smaller chin.

usage (audio venv): python toon_video.py runs/<name> [seconds] [--strength 0.55] [--seed 0] [--hint "..."]
writes runs/<name>/toon_key.png, runs/<name>/toon/ frames and runs/<name>/toon.mp4 (with the original sound)
"""
import json
import os
import subprocess
import sys
import time

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image

from lp import LivePortrait
import toon

args = sys.argv[1:]
opt = {'--strength': 0.62, '--seed': 0, '--hint': ''}
pos = []
i = 0
while i < len(args):
    if args[i] in opt:
        opt[args[i]] = type(opt[args[i]])(args[i + 1])
        i += 2
    else:
        pos.append(args[i])
        i += 1
run = pos[0]
secs = float(pos[1]) if len(pos) > 1 else 10.0

vals = np.load(os.path.join(run, 'motion.npy'))
fps = 25
n = min(len(vals), int(secs * fps))
orig = sorted(os.listdir(os.path.join(run, 'orig')))
keys = json.load(open(os.path.join(run, 'keys.json')))['keys']
k = keys[0]
real = cv2.cvtColor(cv2.imread(os.path.join(run, 'orig', orig[k])), cv2.COLOR_BGR2RGB)

t0 = time.time()
cart = toon.stylise(Image.fromarray(real), strength=opt['--strength'], seed=opt['--seed'], hint=opt['--hint'])
cart.save(os.path.join(run, 'toon_key.png'))
print(f'cartoon key picture in {time.time() - t0:.1f} s', flush=True)

lp = LivePortrait()
lp.set_source(cv2.resize(real, (256, 256), interpolation=cv2.INTER_AREA))
v_real = lp.src_values.copy()
lp.set_source(cv2.resize(np.array(cart), (256, 256), interpolation=cv2.INTER_AREA))
v_toon = lp.src_values.copy()

out = os.path.join(run, 'toon')
os.makedirs(out, exist_ok=True)
t0 = time.time()
for f in range(n):
    v = v_toon + (vals[f] - v_real)
    v[5] = v_toon[5] * vals[f][5] / max(v_real[5], 1e-3)  # scale: relative
    img = lp.render(v.astype(np.float32))
    cv2.imwrite(os.path.join(out, f'{f:05d}.png'), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if (f + 1) % 50 == 0:
        el = time.time() - t0
        print(f'{f + 1}/{n} frames, {el / (f + 1):.2f} s/frame', flush=True)

wav = os.path.join(run, 'audio_orig.wav')
cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', os.path.join(out, '%05d.png')]
if os.path.exists(wav):
    cmd += ['-i', wav, '-t', f'{n / fps:.2f}', '-c:a', 'aac', '-b:a', '96k']
cmd += ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', os.path.join(run, 'toon.mp4')]
subprocess.run(cmd, check=True)
print('wrote', os.path.join(run, 'toon.mp4'))
