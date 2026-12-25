# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Motion layer v2: the same 8-bit values as before, coded in about a third of the bytes.

v1 wrote sparse packets (4-byte header, channel index, value) and ran LZMA over them. LZMA looks for repeated byte
strings, and head motion has none. v2 codes the CHANGE of every channel in every frame with an arithmetic coder. What
it expects depends on the channel and on a small context:
  * did this channel move up, down or not at all in the previous frame, and did it move in the frame before that
  * how many of the eight channels coded just before it moved in this frame (faces move in groups of muscles)
The starting tables come from public talking-head clips (train_motion_prior.py -> motion_prior.npz) and then adapt to
the speaker. The contexts use only the past, so the same coder also works on a stream.

The dead band is unchanged: a channel is updated when it moved by at least `dead` steps. One-step blips that return
to the same value in the next frame are extractor noise and are removed first."""
import os
import struct

import numpy as np

import codec
from entropy import Decoder, Encoder

E = 15                # changes up to +-15 steps have their own symbol; larger ones are escaped
S = 2 * E + 2         # symbols: -15..15 and the escape
CTX = 24              # 3 (last direction) x 2 (moved two frames ago) x 4 (neighbours moving)
UNIT = 32             # weight of one observed symbol
STRENGTH = 60 * UNIT  # weight of the public-data table before anything is observed
LIMIT = 1 << 20
_prior = None


def prior():
    global _prior
    if _prior is None:
        with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'motion_prior.npz')) as z:
            _prior = z['freq'].astype(np.int64)
        assert _prior.shape == (codec.N, CTX, S) and _prior.min() >= 1
    return _prior


def quantize_track(values, dead=(1, 1, 2)):
    """(T, 69) values -> the integer track the receiver will rebuild."""
    q = codec.quantize(np.asarray(values, np.float32))
    th = np.array([dead[0]] * 3 + [dead[1]] * 3 + [dead[2]] * (codec.N - 6))
    out = q.copy()
    for i in range(1, len(q)):
        out[i] = np.where(np.abs(q[i] - out[i - 1]) >= th, q[i], out[i - 1])
    if len(out) > 2:
        a, b, c = out[:-2], out[1:-1].copy(), out[2:]
        blip = (a == c) & (np.abs(b - a) == 1)
        out[1:-1] = np.where(blip, a, b)
    return out


def contexts(d):
    """Context of every change in d (T, C), from earlier frames and earlier channels only."""
    moved = d != 0
    last, before = np.zeros_like(d), np.zeros_like(d)
    last[1:] = np.sign(d[:-1])
    before[2:] = moved[:-2]
    c = np.cumsum(np.pad(moved, ((0, 0), (8 + 1, 0))), 1)
    near = c[:, 8:-1] - c[:, :-9]
    return (last + 1) * 8 + before * 4 + np.minimum(near, 6) // 2


class _Tables:
    """Adaptive counts, as plain lists: far faster than NumPy for one symbol at a time."""

    def __init__(self, channels):
        self.f = prior()[channels].tolist()
        self.total = [[sum(row) for row in ch] for ch in self.f]

    def add(self, c, k, s):
        self.f[c][k][s] += UNIT
        self.total[c][k] += UNIT
        if self.total[c][k] > LIMIT:
            self.f[c][k] = [(x + 1) >> 1 for x in self.f[c][k]]
            self.total[c][k] = sum(self.f[c][k])


def encode_track(q, channels=None):
    """Integer track (T, len(channels)) -> bytes."""
    channels = np.arange(codec.N) if channels is None else np.asarray(channels)
    enc, tab = Encoder(), _Tables(channels)
    for x in q[0]:
        enc.uniform(int(x), 256)
    d = np.diff(q.astype(np.int64), axis=0)
    ctx = contexts(d)
    for t in range(len(d)):
        for c in range(len(channels)):
            v, k = int(d[t, c]), int(ctx[t, c])
            s = v + E if -E <= v <= E else S - 1
            row = tab.f[c][k]
            enc.encode(sum(row[:s]), row[s], tab.total[c][k])
            if s == S - 1:
                enc.uniform(int(q[t + 1, c]), 256)
            tab.add(c, k, s)
    return struct.pack('<I', len(q)) + enc.finish()


def decode_track(data, channels=None):
    channels = np.arange(codec.N) if channels is None else np.asarray(channels)
    T, C = struct.unpack('<I', data[:4])[0], len(channels)
    if not 0 < T < 10_000_000:
        raise ValueError('motion layer is damaged')
    dec, tab = Decoder(data[4:]), _Tables(channels)
    cur = [dec.uniform(256) for _ in range(C)]
    q = [list(cur)]
    last, before = [0] * C, [0] * C
    for _ in range(1, T):
        moved, new_last = [0] * 8, [0] * C  # eight zeros stand for the channels before channel 0
        for c in range(C):
            k = (last[c] + 1) * 8 + before[c] * 4 + min(sum(moved[-8:]), 6) // 2
            row, total = tab.f[c][k], tab.total[c][k]
            goal, start = dec.target(total), sum(row[:E])
            if goal >= start:  # "no change" and above
                s = E
            else:
                s = start = 0
            while start + row[s] <= goal:
                start += row[s]
                s += 1
            dec.consume(start, row[s], total)
            old = cur[c]
            cur[c] = dec.uniform(256) if s == S - 1 else old + s - E
            tab.add(c, k, s)
            new_last[c] = (cur[c] > old) - (cur[c] < old)
            moved.append(int(cur[c] != old))
        before = [abs(x) for x in last]
        last = new_last
        q.append(list(cur))
    return np.array(q, np.int32)


def encode(values, dead=(1, 1, 2)):
    return encode_track(quantize_track(values, dead))


def decode(data):
    return codec.dequantize(decode_track(data))
