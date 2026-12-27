# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Voice layer v2: the same Mimi tokens, bit for bit, in fewer bytes.

Small transformers we trained predict the next voice token; an arithmetic coder then spends few bits on tokens they
expected. Codebooks 1-4 use the 4-codebook model (LibriSpeech, 25,000 clips), codebooks 5-16 the 16-codebook model
(LibriTTS). The 16-codebook model could code all of them, but on our own recordings and on five public LibriTTS test
clips the older model was better at the first four. Voices with 8 codebooks or fewer use the 8-codebook model for 5-8.
Nothing about the sound changes, so there is no quality cost.

The decoder must compute the same probabilities as the encoder, so both run the same code one frame at a time in
float64 and round to integers. A checksum of the tokens catches any mismatch instead of playing noise.

Needs models/voice_prior_q4.pt and voice_prior_q16.pt, or voice_prior_q8.pt for 8 codebooks (see README). Everything runs on this computer."""
import os
import struct
import zlib

import numpy as np
import torch
import torch.nn as nn

from entropy import Decoder, Encoder

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {4: 'voice_prior_q4.pt', 8: 'voice_prior_q8.pt', 16: 'voice_prior_q16.pt'}
SHAPE = {4: dict(n_q=4, d=256, layers=4, heads=8, ctx=128), 8: dict(n_q=8, d=192, layers=3, heads=4, ctx=64),
         16: dict(n_q=16, d=256, layers=4, heads=8, ctx=128)}
TEMP = {4: 1.05, 8: 1.0, 16: 1.1}  # chosen on dev-clean, not on our clips
K, SCALE = 2048, 1 << 18


class VoicePrior(nn.Module):
    def __init__(self, n_q, d, layers, heads, ctx):
        super().__init__()
        self.n_q, self.ctx = n_q, ctx
        self.emb = nn.ModuleList(nn.Embedding(K, d) for _ in range(n_q))
        self.start = nn.Parameter(torch.zeros(d))
        self.pos = nn.Parameter(torch.zeros(ctx, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation='gelu')
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.inner = nn.ModuleList(nn.Embedding(K, d) for _ in range(n_q))
        self.head = nn.ModuleList(nn.Linear(d, K) for _ in range(n_q))

    def state(self, past):
        """Hidden state that predicts the frame after `past` (list of token frames, all of them)."""
        half, t = self.ctx // 2, len(past)
        past = past[0 if t < self.ctx else ((t - self.ctx) // half + 1) * half:]
        x = self.start[None]
        if past:
            p = torch.tensor(past)
            x = torch.cat([x, sum(self.emb[q](p[:, q]) for q in range(self.n_q))])
        n = len(x)
        return self.tf((x + self.pos[:n])[None], mask=torch.triu(torch.full((n, n), float('-inf'), dtype=x.dtype), 1))[0, -1]


def needed(nq):
    """Which models code a voice with nq codebooks."""
    return (4,) if nq <= 4 else (4, 8) if nq <= 8 else (4, 16)


def load(n_q):
    m = VoicePrior(**SHAPE[n_q])
    ck = torch.load(os.path.join(HERE, 'models', FILES[n_q]), map_location='cpu', weights_only=True)
    m.load_state_dict(ck.get('model', ck))
    return m.double().eval()


def _table(logits, temp):
    f = torch.floor(torch.softmax(logits / temp, -1) * SCALE).to(torch.int64) + 1
    return f.numpy(), np.cumsum(f.numpy())


@torch.no_grad()
def _run(nq, frames, step):
    """Walk the tokens in coding order; step(table) codes one token and returns its value."""
    models = {q: load(q) for q in needed(nq)}
    top = max(models)
    past = []
    for _ in range(frames):
        acc = {q: m.state(past) for q, m in models.items()}
        frame = []
        for l in range(nq):
            q = 4 if l < 4 else top
            tok = step(_table(models[q].head[l](acc[q]), TEMP[q]))
            frame.append(tok)
            for m, model in models.items():
                if l < m:
                    acc[m] = acc[m] + model.inner[l].weight[tok]
        past.append(frame + [0] * (top - nq))
    return np.array([f[:nq] for f in past], np.int64).T


def _crc(codes):
    return zlib.crc32(np.ascontiguousarray(codes, dtype='<u2').tobytes())


def encode(codes):
    """codes (nq, T) -> bytes"""
    nq, frames = codes.shape
    enc, todo = Encoder(), iter(codes.T.reshape(-1).tolist())

    def step(table):
        tok = next(todo)
        f, cum = table
        enc.encode(int(cum[tok] - f[tok]), int(f[tok]), int(cum[-1]))
        return tok
    _run(nq, frames, step)
    return struct.pack('<I', _crc(codes)) + enc.finish()


def decode(data, nq, frames):
    dec = Decoder(data[4:])

    def step(table):
        f, cum = table
        tok = int(np.searchsorted(cum, dec.target(int(cum[-1])), side='right'))
        dec.consume(int(cum[tok] - f[tok]), int(f[tok]), int(cum[-1]))
        return tok
    codes = _run(nq, frames, step)
    if _crc(codes) != struct.unpack('<I', data[:4])[0]:
        raise ValueError('voice layer did not decode to the tokens that were sent')
    return codes
