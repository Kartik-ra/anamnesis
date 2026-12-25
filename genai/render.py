# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Stage 2: encode the motion into the Anamnesis bitstream, decode it, and let LivePortrait
generate every frame from the single source picture plus the decoded numbers.
usage: python render.py <run_dir> [max_frames] [dead_pose dead_pos dead_exp]"""
import os
import sys
import time
import json
import cv2
import numpy as np
from lp import LivePortrait
import codec

run = sys.argv[1]
maxf = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
dead = tuple(int(x) for x in sys.argv[3:6]) if len(sys.argv) > 5 else (1, 1, 2)
vals = np.load(os.path.join(run, 'motion.npy'))[:maxf]
orig = sorted(os.listdir(os.path.join(run, 'orig')))[: len(vals)]

# Source picture: the most neutral face of the first 3 seconds (smallest expression offsets).
cand = range(min(75, len(vals)))
src = min(cand, key=lambda i: float(np.abs(vals[i, 6:]).sum()) + 0.02 * abs(vals[i, 1]) + 0.02 * abs(vals[i, 0]))
src_img = cv2.cvtColor(cv2.imread(os.path.join(run, 'orig', orig[src])), cv2.COLOR_BGR2RGB)
ok, jpg = cv2.imencode('.jpg', cv2.cvtColor(src_img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
src_img = cv2.cvtColor(cv2.imdecode(jpg, 1), cv2.COLOR_BGR2RGB)  # the receiver only has the JPEG

sizes, dec = codec.encode(vals, dead=dead)
info = {'frames': len(vals), 'source_frame': src, 'source_jpeg_bytes': int(len(jpg)),
        'motion_bps': float(codec.bitrate(sizes)), 'dead_band': dead,
        'packets': int((sizes > 0).sum()), 'mean_packet_bytes': float(sizes[sizes > 0].mean())}
print(json.dumps(info))

lp = LivePortrait()
lp.set_source(cv2.resize(src_img, (256, 256), interpolation=cv2.INTER_AREA))
outdir = os.path.join(run, 'gen')
os.makedirs(outdir, exist_ok=True)
t0 = time.time()
done = 0
for i, v in enumerate(dec):
    p = os.path.join(outdir, f'{i:05d}.png')
    if os.path.exists(p):
        continue
    img = lp.render(v)
    cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    done += 1
    if done % 25 == 0:
        el = time.time() - t0
        print(f'{i + 1}/{len(dec)} frames, {el / done:.2f} s/frame, ~{(len(dec) - i - 1) * el / done / 60:.0f} min left', flush=True)
json.dump(info, open(os.path.join(run, 'info.json'), 'w'))
print('done')
