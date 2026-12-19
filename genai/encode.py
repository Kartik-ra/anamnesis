"""Mneme, the semantic encoder: original clip -> one .anam file.
Needs extract.py's output (orig frames + motion.npy) and audio.py's output (speech.bin, words.json).
usage: python encode.py <run_dir>          writes <run_dir>/clip.anam"""
import json
import lzma
import os
import sys

import cv2
import numpy as np

import anam
import codec

run = sys.argv[1]
vals = np.load(os.path.join(run, 'motion.npy'))
fps = 25

# Key photos: chosen by Aletheia (aletheia.py -> keys.json); otherwise the most neutral face of the first 3 s.
import photo
kp = os.path.join(run, 'keys.json')
if os.path.exists(kp):
    keys = json.load(open(kp))['keys']
else:
    keys = [min(range(min(75, len(vals))), key=lambda i: float(np.abs(vals[i, 6:]).sum()) + 0.02 * abs(vals[i, 1]) + 0.02 * abs(vals[i, 0]))]
photos = [(0 if j == 0 else k, photo.encode_still(cv2.imread(os.path.join(run, 'orig', f'{k:05d}.png')))) for j, k in enumerate(keys)]
src = keys[0]

motion = anam.motion_encode(vals, fps=fps)
motion_lz = lzma.compress(motion, preset=9 | lzma.PRESET_EXTREME)

voice, words, vinfo = b'', None, {}
if os.path.exists(os.path.join(run, 'speech.bin')):
    voice = open(os.path.join(run, 'speech.bin'), 'rb').read()
    vinfo = json.load(open(os.path.join(run, 'audio_info.json')))
    words = json.load(open(os.path.join(run, 'words.json'), encoding='utf-8'))

ep = os.path.join(run, 'expressions.npy')
expr = np.load(ep) if os.path.exists(ep) else None
events = anam.derive_events(codec.dequantize(codec.quantize(vals)), words['words'] if words else [], fps, expr)
meta = {'fps': fps, 'frames': len(vals), 'size': 512, 'key_frames': keys, 'photo_codec': 'av1-still',
        'motion': {'codec': 'anamnesis-lp69', 'entropy': 'lzma', 'raw_bytes': len(motion),
                   'lo': codec.LO.tolist()[:7], 'hi': codec.HI.tolist()[:7]},
        'decoder': {'video': 'LivePortrait (warmshao/FasterLivePortrait onnx)', 'voice': 'kyutai/mimi'}}
if voice:
    meta['voice'] = {'sr': 24000, 'codebooks': vinfo['codebooks'], 'tokens': vinfo['frames'], 'rate_hz': 12.5}
out = os.path.join(run, 'clip.anam')
sizes = anam.write(out, meta, photos, motion_lz, voice, words, events)
dur = len(vals) / fps
print(f'wrote {out}: {os.path.getsize(out):,} B for {dur:.1f} s  ' + '  '.join(f'{k} {v:,}' for k, v in sizes.items()))
