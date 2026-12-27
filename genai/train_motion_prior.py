# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Build motion_prior.npz: how often each motion channel changes by how much, counted on public talking-head clips.
usage: python train_motion_prior.py <folder with motion .npz shards> [max_clips=1500]
Every shard holds clips of (T, 69) LivePortrait motion values (RAVDESS, HDTF, CelebV-HQ). 15 % of the people or
source videos are kept out of the counts and only used for the printed test. Team recordings are never used."""
import glob
import hashlib
import json
import lzma
import os
import random
import sys

import numpy as np

import anam
import codec
import motion_coder as mc


def source(name):
    """The person (RAVDESS) or source video (HDTF, CelebV-HQ) a clip comes from."""
    head, _, rest = name.partition('__')
    if head == 'hdtf':
        return rest.rsplit('_', 3)[0]
    return rest.rsplit('_', 1)[0] if head == 'celebvhq' else head


def main():
    clips = {}
    for p in sorted(glob.glob(os.path.join(sys.argv[1], '**', '*.npz'), recursive=True)):
        with np.load(p) as z:
            clips.update({k: z[k].astype(np.float32) for k in z.files if z[k].ndim == 2 and z[k].shape[1] == codec.N})
    held = {k for k in clips if int(hashlib.md5(source(k).encode()).hexdigest()[:8], 16) % 100 >= 85}
    rng = random.Random(1)
    train = sorted(set(clips) - held)
    train = rng.sample(train, min(len(train), int(sys.argv[2]) if len(sys.argv) > 2 else 1500))
    n = np.zeros((codec.N, mc.CTX, mc.S))
    for k in train:
        d = np.diff(mc.quantize_track(clips[k]), axis=0)
        s = np.where(np.abs(d) <= mc.E, d + mc.E, mc.S - 1)
        np.add.at(n, (np.broadcast_to(np.arange(codec.N), s.shape), mc.contexts(d), s), 1)
    # rare contexts of a channel borrow from all channels together
    shared = n.sum(0) + 0.05
    p = n + 20 * shared / shared.sum(-1, keepdims=True)
    p /= p.sum(-1, keepdims=True)
    np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(mc.__file__)), 'motion_prior.npz'),
                        freq=np.maximum(1, np.round(p * mc.STRENGTH)).astype(np.uint16))
    mc._prior = None
    out = {'clips_total': len(clips), 'clips_counted': len(train), 'people_or_videos_held_out': len({source(k) for k in held})}
    for name in ('rav', 'hdtf', 'celebvhq'):
        ks = sorted(k for k in held if k.startswith(name))
        ks = rng.sample(ks, min(12, len(ks)))
        sec = sum(len(clips[k]) for k in ks) / 25
        rate = lambda f: round(sum(len(f(clips[k])) for k in ks) * 8 / sec / 1000, 3)
        out[name] = {'clips': len(ks), 'seconds': round(sec, 1),
                     'v1_lzma_kbps': rate(lambda v: lzma.compress(anam.motion_encode(v), preset=9 | lzma.PRESET_EXTREME)),
                     'v2_kbps': rate(mc.encode)}
        for k in ks[:3]:
            assert (mc.decode_track(mc.encode(clips[k])) == mc.quantize_track(clips[k])).all()
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
