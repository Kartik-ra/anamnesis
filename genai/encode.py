# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Mneme, the semantic encoder: original clip -> one .anam file.
Needs extract.py's output (orig frames + motion.npy) and audio.py's output (speech.bin, words.json).

usage: python encode.py <run_dir> [--voice-prior] [--tokens 4|8] [--out file.anam]
  --voice-prior  code the voice tokens with the trained prior (same tokens, 28 % fewer bytes on our clip). The receiver then
                 needs the voice_prior models too, and both sides take about 0.04 s per token frame on a laptop CPU.
  --tokens N     send expressions as N levels of learned face tokens (0.25 kb/s at 4, 0.5 kb/s at 8) instead of the
                 normal motion layer. Expressions are less exact; meant for very thin links.
Writes <run_dir>/clip.anam unless --out is given."""
import argparse
import json
import os

import cv2
import numpy as np

import anam
import codec
import motion_coder
import photo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--voice-prior', action='store_true')
    ap.add_argument('--tokens', type=int, choices=(4, 8))
    ap.add_argument('--out')
    o = ap.parse_args()
    run, fps = o.run, 25
    vals = np.load(os.path.join(run, 'motion.npy'))
    out_of_range = codec.clipped(vals)
    if out_of_range > 0:
        print(f'note: {out_of_range:.1%} of frames move further than the 8-bit range and are clipped')

    # Key photos: chosen by Aletheia (aletheia.py -> keys.json); otherwise the most neutral face of the first 3 s.
    kp = os.path.join(run, 'keys.json')
    if os.path.exists(kp):
        keys = json.load(open(kp))['keys']
    else:
        keys = [min(range(min(75, len(vals))),
                    key=lambda i: float(np.abs(vals[i, 6:]).sum()) + 0.02 * abs(vals[i, 1]) + 0.02 * abs(vals[i, 0]))]
    photos = [(0 if j == 0 else k, photo.encode_still(cv2.imread(os.path.join(run, 'orig', f'{k:05d}.png'))))
              for j, k in enumerate(keys)]

    if o.tokens:
        import face_tokens_v3
        motion, how = face_tokens_v3.encode(vals, o.tokens), 'tokens'
        decoded = face_tokens_v3.decode(motion)
    else:
        motion, how = motion_coder.encode(vals), 'context'
        decoded = codec.dequantize(motion_coder.quantize_track(vals))

    meta = {'fps': fps, 'frames': len(vals), 'size': 512, 'key_frames': keys, 'photo_codec': 'av1-still',
            'motion': {'codec': 'anamnesis-lp69', 'entropy': how},
            'decoder': {'video': 'LivePortrait (warmshao/FasterLivePortrait onnx)', 'voice': 'kyutai/mimi'}}
    voice, words = b'', None
    if os.path.exists(os.path.join(run, 'speech.bin')):
        voice = open(os.path.join(run, 'speech.bin'), 'rb').read()
        info = json.load(open(os.path.join(run, 'audio_info.json')))
        words = json.load(open(os.path.join(run, 'words.json'), encoding='utf-8'))
        meta['voice'] = {'sr': 24000, 'codebooks': info['codebooks'], 'tokens': info['frames'], 'rate_hz': 12.5}
        if o.voice_prior:
            import voice_prior
            from audio import unpack
            voice = voice_prior.encode(unpack(voice, info['codebooks'], info['frames']))
            meta['voice']['entropy'] = 'prior'

    ep = os.path.join(run, 'expressions.npy')
    expr = np.load(ep) if os.path.exists(ep) else None
    events = anam.derive_events(decoded, words['words'] if words else [], fps, expr)
    out = o.out or os.path.join(run, 'clip.anam')
    sizes = anam.write(out, meta, photos, motion, voice, words, events)
    dur, total = len(vals) / fps, os.path.getsize(out)
    print(f'wrote {out}: {total:,} B for {dur:.1f} s = {total * 8 / dur / 1000:.2f} kb/s  '
          + '  '.join(f'{k} {v:,}' for k, v in sizes.items()))


if __name__ == '__main__':
    main()
