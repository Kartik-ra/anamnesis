# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Face tokens v3: expressions as learned tokens, for links too thin for the normal motion layer.

A causal-decoder autoencoder with residual finite scalar quantisation (no codebook to collapse), trained on 4.4 h of
public clips (RAVDESS, HDTF, CelebV-HQ). Every 4 frames become `levels` tokens out of 1000, so 4 levels cost
0.25 kb/s and 8 levels 0.5 kb/s for all 63 expression numbers. Head pose stays in the exact coder (motion_coder.py),
which costs about 0.2-0.3 kb/s, because the first two versions showed that a wrong head angle is what people notice.

Needs models/face_tokens_v3.pt. Trained on research-only datasets: not for commercial use."""
import os
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import codec
import motion_coder

POSE, HOP, SIZE = 6, 4, 1000


class CConv(nn.Conv1d):
    def forward(self, x):
        return super().forward(F.pad(x, ((self.kernel_size[0] - 1) * self.dilation[0], 0)))


class Res(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.a, self.b = CConv(c, c, 3, dilation=d), CConv(c, c, 1)

    def forward(self, x):
        return x + self.b(F.gelu(self.a(F.gelu(x))))


class FSQ(nn.Module):
    def __init__(self, levels=(8, 5, 5, 5)):
        super().__init__()
        self.register_buffer('levels', torch.tensor(levels, dtype=torch.float32))
        self.register_buffer('basis', torch.cumprod(torch.tensor([1] + list(levels[:-1])), 0))

    def quantize(self, z):
        half = (self.levels - 1) * 0.5
        off = torch.where(self.levels % 2 == 0, 0.5, 0.0)
        return torch.round(torch.tanh(z + torch.tan(off / half)) * half - off) / (self.levels // 2)

    def to_index(self, q):
        n = torch.round(q * (self.levels // 2) + self.levels // 2).long()
        return (n.clamp(torch.zeros_like(n), (self.levels - 1).long()) * self.basis).sum(-1)

    def from_index(self, i):
        n = (i[..., None] // self.basis) % self.levels.long()
        return (n.float() - self.levels // 2) / (self.levels // 2)


class Tokenizer(nn.Module):
    def __init__(self, c=384, d=128, n_q=8, n=63):
        super().__init__()
        self.fsq = FSQ()
        self.enc = nn.Sequential(CConv(n, c, 3), Res(c, 1), Res(c, 2), nn.Conv1d(c, c, 4, stride=2, padding=1), Res(c, 1),
                                 nn.Conv1d(c, c, 4, stride=2, padding=1), Res(c, 1), CConv(c, d, 1))
        self.projs_in = nn.ModuleList(nn.Linear(d, 4) for _ in range(n_q))
        self.projs_out = nn.ModuleList(nn.Linear(4, d) for _ in range(n_q))
        self.dec = nn.Sequential(CConv(d, c, 3), Res(c, 1), nn.ConvTranspose1d(c, c, 4, stride=2, padding=1), Res(c, 1),
                                 nn.ConvTranspose1d(c, c, 4, stride=2, padding=1), Res(c, 1), nn.GELU(), CConv(c, n, 3))
        self.register_buffer('mean', torch.zeros(n))
        self.register_buffer('std', torch.ones(n))


_model = None


def model():
    global _model
    if _model is None:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'face_tokens_v3.pt')
        _model = Tokenizer()
        _model.load_state_dict(torch.load(p, map_location='cpu', weights_only=True)['model'])
        _model.eval()
    return _model


@torch.no_grad()
def encode(values, levels=4):
    m, v = model(), np.asarray(values, np.float32)
    first = codec.quantize(v[0])[POSE:]
    # Relative to the exact first frame, not the rounded one: some channels move so little that the rounding error
    # alone is 9 standard deviations and throws the network off. The receiver's constant offset is under half a step.
    rel = v[:, POSE:] - v[0, POSE:]
    rel = np.concatenate([rel, np.repeat(rel[-1:], -len(rel) % HOP, 0)])
    r = m.enc(((torch.from_numpy(rel) - m.mean) / m.std).T[None]).transpose(1, 2)
    idx = []
    for l in range(levels):
        q = m.fsq.quantize(m.projs_in[l](r))
        idx.append(m.fsq.to_index(q)[0].numpy())
        r = r - m.projs_out[l](q)
    bits = ((np.stack(idx, 1).reshape(-1, 1) >> np.arange(9, -1, -1)) & 1).astype(np.uint8)  # 10 bits per token
    pose = motion_coder.encode_track(motion_coder.quantize_track(v)[:, :POSE], np.arange(POSE))
    return struct.pack('<IBI', len(v), levels, len(pose)) + first.astype(np.uint8).tobytes() + pose + np.packbits(bits).tobytes()


@torch.no_grad()
def decode(data):
    m = model()
    T, levels, n = struct.unpack('<IBI', data[:9])
    first = np.frombuffer(data[9:72], np.uint8).astype(np.int32)
    q = np.zeros((T, codec.N), np.int32)
    q[:, :POSE] = motion_coder.decode_track(data[72:72 + n], np.arange(POSE))
    q[:, POSE:] = first
    out = codec.dequantize(q)
    count = -(-T // HOP) * levels
    bits = np.unpackbits(np.frombuffer(data[72 + n:], np.uint8))
    if len(bits) < count * 10:
        raise ValueError('face tokens are truncated')
    idx = torch.from_numpy(bits[:count * 10].reshape(count, 10).astype(np.int64) @ (1 << np.arange(9, -1, -1))).reshape(-1, levels)
    z = sum(m.projs_out[l](m.fsq.from_index(idx[:, l])) for l in range(levels))
    out[:, POSE:] += (m.dec(z.T[None])[0].T * m.std + m.mean)[:T].numpy()
    return out
