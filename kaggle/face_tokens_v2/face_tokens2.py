# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Face tokens v2 (team Sacred_coders): a bigger, better-posed version of face_tokens.py.

What v1 taught us (RAVDESS, 4 unseen actors): more token levels barely helped (expression correlation 0.57 -> 0.69
from 1 to 8 levels) and head angle was off by ~3 degrees. Three changes:
  1. Head pose (6 numbers) is not tokenised: it goes through the classic Anamnesis motion codec (8 bit, dead band, DTX),
     which keeps it within ~0.1 degree for a small part of the bit rate.
  2. Tokens describe the face RELATIVE TO THE KEY PHOTO (expression minus the key photo's expression, which the
     receiver can read from the key photo itself). A new person's resting face is no longer "motion" to be coded.
     In training the reference is a random frame of the same clip, as a key photo would be.
  3. Bigger model (512 channels, 128-dim latent), longer windows (5 s) and longer training.

usage: python face_tokens2.py train <motion.npz> <out_dir> [--test motion_test.npz] [--steps 40000] [--prior-steps 16000]
"""
import json
import lzma
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_ALL, N_POSE = 69, 6
N_CH, HOP, Q, K, D = 63, 4, 8, 1024, 128  # tokens carry the 63 expression numbers only
FPS = 25
STEP_HZ = FPS / HOP  # 6.25 token groups per second


# ---- the tokenizer ------------------------------------------------------------------------------------------------
class CConv(nn.Conv1d):
    """Causal convolution: pads on the left only."""

    def forward(self, x):
        p = (self.kernel_size[0] - 1) * self.dilation[0]
        return super().forward(F.pad(x, (p, 0)))


class Res(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.a, self.b = CConv(c, c, 3, dilation=d), CConv(c, c, 1)

    def forward(self, x):
        return x + self.b(F.gelu(self.a(F.gelu(x))))


class Down(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = nn.Conv1d(c, c, 4, stride=2)

    def forward(self, x):  # output n sees inputs <= 2n+1: causal within its group
        return self.c(F.pad(x, (2, 0)))


class Up(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = nn.ConvTranspose1d(c, c, 4, stride=2)

    def forward(self, x):  # frame j only uses latents <= floor(j/2)
        return self.c(x)[..., : 2 * x.shape[-1]]


class VQ(nn.Module):
    """One codebook with exponential-moving-average updates and dead-code restarts."""

    def __init__(self, k=K, d=D, decay=0.99):
        super().__init__()
        self.decay = decay
        self.register_buffer('embed', torch.randn(k, d) * 0.1)
        self.register_buffer('size', torch.ones(k))
        self.register_buffer('avg', self.embed.clone())
        self.register_buffer('ready', torch.zeros(()))

    def codes(self, x):
        d = x.pow(2).sum(1, keepdim=True) - 2 * x @ self.embed.T + self.embed.pow(2).sum(1)
        return d.argmin(1)

    def forward(self, x):
        if self.training and self.ready.item() == 0:
            self.embed.copy_(x[torch.randint(len(x), (len(self.embed),))])
            self.avg.copy_(self.embed)
            self.ready.fill_(1)
        idx = self.codes(x)
        q = self.embed[idx]
        if self.training:
            with torch.no_grad():
                oh = F.one_hot(idx, len(self.embed)).float()
                self.size.mul_(self.decay).add_(oh.sum(0), alpha=1 - self.decay)
                self.avg.mul_(self.decay).add_(oh.T @ x, alpha=1 - self.decay)
                n = self.size.sum()
                size = (self.size + 1e-5) / (n + len(self.embed) * 1e-5) * n
                self.embed.copy_(self.avg / size[:, None])
                dead = self.size < 1e-2
                if dead.any():
                    new = x[torch.randint(len(x), (int(dead.sum()),))]
                    self.embed[dead] = new
                    self.avg[dead] = new
                    self.size[dead] = 1
        return q, idx


class Tokenizer(nn.Module):
    def __init__(self, c=512):
        super().__init__()
        self.enc = nn.Sequential(CConv(N_CH, c, 3), Res(c, 1), Res(c, 2), Down(c), Res(c, 1), Res(c, 2), Down(c),
                                 Res(c, 1), Res(c, 2), CConv(c, D, 1))
        self.dec = nn.Sequential(CConv(D, c, 3), Res(c, 1), Res(c, 2), Up(c), Res(c, 1), Res(c, 2), Up(c),
                                 Res(c, 1), Res(c, 2), nn.GELU(), CConv(c, N_CH, 3))
        self.vq = nn.ModuleList(VQ() for _ in range(Q))
        self.register_buffer('mean', torch.zeros(N_CH))
        self.register_buffer('std', torch.ones(N_CH))

    def quantise(self, z, n_q):
        """z: (B, D, L) -> quantised (B, D, L), tokens (B, L, n_q), commitment loss."""
        B, _, L = z.shape
        r = z.permute(0, 2, 1).reshape(-1, D)
        out, toks, commit = torch.zeros_like(r), [], 0.0
        for l in range(n_q):
            q, idx = self.vq[l](r)
            commit = commit + F.mse_loss(r, q.detach())
            out = out + q
            r = r - q.detach()
            toks.append(idx)
        qz = z.permute(0, 2, 1).reshape(-1, D)
        qz = qz + (out - qz).detach()  # straight-through
        return qz.reshape(B, L, D).permute(0, 2, 1), torch.stack(toks, -1).reshape(B, L, n_q), commit

    def forward(self, x, n_q):
        """x: normalised motion (B, 69, T), T a multiple of 4."""
        qz, toks, commit = self.quantise(self.enc(x), n_q)
        return self.dec(qz), toks, commit

    # ---- the codec API (numpy in, numpy out) ----
    @torch.no_grad()
    def encode(self, values, n_q=Q):
        """(T, 69) motion -> (ceil(T/4), n_q) int tokens."""
        T = len(values)
        pad = (-T) % HOP
        v = np.concatenate([values, np.repeat(values[-1:], pad, 0)]) if pad else values
        x = ((torch.tensor(v, dtype=torch.float32) - self.mean) / self.std).T[None]
        self.eval()
        return self.quantise(self.enc(x), n_q)[1][0].numpy(), T

    @torch.no_grad()
    def decode(self, toks, T):
        """(L, n_q) tokens -> (T, 69) motion."""
        self.eval()
        t = torch.tensor(toks, dtype=torch.long)
        z = sum(self.vq[l].embed[t[:, l]] for l in range(t.shape[1]))
        y = self.dec(z.T[None])[0].T * self.std + self.mean
        return y[:T].numpy()


# ---- the prior: a small language model of facial motion ----------------------------------------------------------
class Prior(nn.Module):
    def __init__(self, d=256, layers=4, ctx=64):
        super().__init__()
        self.emb = nn.ModuleList(nn.Embedding(K, d) for _ in range(Q))
        self.start = nn.Parameter(torch.zeros(d))
        self.pos = nn.Parameter(torch.randn(ctx, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)
        self.inner = nn.ModuleList(nn.Embedding(K, d) for _ in range(Q))
        self.head = nn.ModuleList(nn.Linear(d, K) for _ in range(Q))
        self.ctx = ctx

    def forward(self, toks, n_q):
        """toks (B, L, n_q) -> logits (B, L, n_q, K) for every token, from the past groups and lower levels."""
        B, L, _ = toks.shape
        e = sum(self.emb[l](toks[..., l]) for l in range(n_q))
        x = torch.cat([self.start.expand(B, 1, -1), e[:, :-1]], 1) + self.pos[:L]
        mask = torch.triu(torch.full((L, L), float('-inf'), device=toks.device), 1)
        h = self.tf(x, mask=mask)
        out, acc = [], h
        for l in range(n_q):
            out.append(self.head[l](acc))
            acc = acc + self.inner[l](toks[..., l])
        return torch.stack(out, 2)

    @torch.no_grad()
    def predict(self, past, n_q):
        """Most likely next group, from up to ctx-1 past groups (L, n_q)."""
        self.eval()
        past = torch.tensor(past[-(self.ctx - 1):], dtype=torch.long)[None]
        cur = torch.zeros(1, 1, n_q, dtype=torch.long)
        for l in range(n_q):
            lg = self.forward(torch.cat([past, cur], 1), n_q)[0, -1, l]
            cur[0, 0, l] = lg.argmax()
        return cur[0, 0].numpy()


# ---- training ---------------------------------------------------------------------------------------------------
def windows(data, n=64):
    seqs = [v for v in data.values() if len(v) >= n]
    print(f'{len(seqs)} of {len(data)} clips are at least {n} frames long', flush=True)
    return seqs


def batch(seqs, mean, std, bs, n=64, dev='cpu'):
    out = []
    for _ in range(bs):
        s = seqs[np.random.randint(len(seqs))]
        i = np.random.randint(len(s) - n + 1)
        key = s[np.random.randint(len(s)), N_POSE:]  # a "key photo" from the same clip
        out.append(s[i:i + n, N_POSE:] - key)
    x = (torch.tensor(np.array(out), dtype=torch.float32, device=dev) - mean) / std
    return x.permute(0, 2, 1)


def relative(v, key):
    return v[:, N_POSE:] - key[N_POSE:]


def train(motion_npz, out, steps=8000, prior_steps=6000):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    data = dict(np.load(motion_npz))
    allv = np.concatenate([relative(v, v[np.random.randint(len(v))]) for v in data.values()])
    model = Tokenizer().to(dev)
    model.mean.copy_(torch.tensor(allv.mean(0)))
    model.std.copy_(torch.tensor(allv.std(0) + 1e-4))
    seqs = windows(data)
    print(f'{len(data)} clips, {len(allv)} frames ({len(allv) / FPS / 60:.0f} min), device {dev}', flush=True)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
    t0 = time.time()
    for it in range(steps):
        model.train()
        x = batch(seqs, model.mean, model.std, 128, dev=dev)
        n_q = int(np.random.randint(1, Q + 1)) if np.random.rand() < 0.7 else Q  # quantiser dropout
        y, _, commit = model(x, n_q)
        rec = F.mse_loss(y, x)
        loss = rec + 0.25 * commit
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 500 == 0 or it == steps - 1:
            print(f'tokenizer {it:5d}  recon {rec.item():.4f}  n_q {n_q}  {time.time() - t0:.0f} s', flush=True)
    model.cpu().eval()
    # token sequences for the prior, one per clip: joining clips would teach it jumps that never happen
    tok = {k: model.encode(relative(v, v[0]), Q)[0] for k, v in data.items()}
    prior = Prior().to(dev)
    opt = torch.optim.AdamW(prior.parameters(), 3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=prior_steps, pct_start=0.05)
    tseq = [t for t in tok.values() if len(t) >= 16]
    for it in range(prior_steps):
        prior.train()
        L = prior.ctx
        b = []
        for _ in range(64):
            s = tseq[np.random.randint(len(tseq))]
            if len(s) < L:
                s = np.concatenate([s, np.repeat(s[-1:], L - len(s), 0)])
            i = np.random.randint(len(s) - L + 1)
            b.append(s[i:i + L])
        tb = torch.tensor(np.array(b), dtype=torch.long, device=dev)
        n_q = int(np.random.randint(1, Q + 1))
        lg = prior(tb[..., :n_q], n_q)
        loss = F.cross_entropy(lg.reshape(-1, K), tb[..., :n_q].reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(prior.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 500 == 0 or it == prior_steps - 1:
            print(f'prior {it:5d}  {loss.item() / math.log(2):.2f} bits/token  n_q {n_q}', flush=True)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, 'face_tokens2.pt')
    torch.save({'tokenizer': model.state_dict(), 'prior': prior.cpu().state_dict(),
                'config': {'N_CH': N_CH, 'HOP': HOP, 'Q': Q, 'K': K, 'D': D, 'fps': FPS},
                'trained_on': f'RAVDESS speech, {len(data)} clips, {len(allv)} frames', 'version': 2}, path)
    print('wrote', path, os.path.getsize(path), 'bytes')
    return path


def load(path):
    ck = torch.load(path, map_location='cpu')
    t, p = Tokenizer(), Prior()
    t.load_state_dict(ck['tokenizer'])
    p.load_state_dict(ck['prior'])
    return t.eval(), p.eval()


# ---- evaluation -------------------------------------------------------------------------------------------------
def scores(ref, out):
    pose = np.abs(ref[:, :3] - out[:, :3]).mean(0)
    e_r, e_o = ref[:, 6:] - ref[:, 6:].mean(0), out[:, 6:] - out[:, 6:].mean(0)
    ok = e_r.std(0) > 1e-3
    corr = [np.corrcoef(e_r[:, j], e_o[:, j])[0, 1] for j in np.nonzero(ok)[0]]
    return {'pose_err_deg': [round(float(x), 3) for x in pose], 'expr_corr': round(float(np.nanmean(corr)), 4),
            'rmse_expr': round(float(np.sqrt(((ref[:, 6:] - out[:, 6:]) ** 2).mean())), 5)}


@torch.no_grad()
def prior_bits(prior, toks, n_q):
    """Mean bits per token group under the prior (what an arithmetic coder spends). Each group is scored with up to
    ctx/2..ctx groups of past context: windows of ctx groups, every ctx/2, counting their second half."""
    t = torch.tensor(toks[:, :n_q], dtype=torch.long)[None]
    n, L, h = t.shape[1], prior.ctx, prior.ctx // 2
    bits = torch.zeros(n)

    def nll(a, b):
        w = t[:, a:b]
        return (-F.log_softmax(prior(w, n_q), -1).gather(-1, w[..., None])[..., 0]).sum(-1)[0] / math.log(2)

    bits[:min(L, n)] = nll(0, min(L, n))
    for s in range(L, n, h):
        b = min(s + h, n)
        bits[s:b] = nll(b - L, b)[-(b - s):]
    return float(bits.mean())


def evaluate(tk_path, test_npz, out_json, loss_rates=(0.1, 0.2)):
    import anam
    tok, prior = load(tk_path)
    clips = dict(np.load(test_npz))
    data = {a: np.concatenate([clips[k] for k in sorted(clips) if k.endswith(a)]) for a in {k[-2:] for k in clips}}
    rows = {}
    base = {'bits': 0, 'sec': 0, 'ref': [], 'out': []}
    for k, v in data.items():  # today's codec: 8-bit, dead band, DTX, lzma
        b = lzma.compress(anam.motion_encode(v), preset=9 | lzma.PRESET_EXTREME)
        base['bits'] += len(b) * 8
        base['sec'] += len(v) / FPS
        base['ref'].append(v)
        base['out'].append(anam.motion_decode(anam.motion_encode(v), len(v)))
    ref = np.concatenate(base['ref'])
    rows['anamnesis_v1_codec'] = {'kbps': round(base['bits'] / base['sec'] / 1000, 3),
                                  **scores(ref, np.concatenate(base['out']))}
    # v2: pose through the classic codec (expression frozen at the key, so only pose packets are sent),
    # expression as tokens relative to the key photo (frame 0 of each call)
    pose_bits, pose_out = 0, {}
    for k, v in data.items():
        frozen = v.copy()
        frozen[:, N_POSE:] = v[0, N_POSE:]
        pk = anam.motion_encode(frozen)
        pose_bits += len(lzma.compress(pk, preset=9 | lzma.PRESET_EXTREME)) * 8
        pose_out[k] = anam.motion_decode(pk, len(v))[:, :N_POSE]
    sec = len(ref) / FPS
    rows['pose_classic_codec'] = {'kbps': round(pose_bits / sec / 1000, 3)}
    for n_q in (1, 2, 4, 6, 8):
        outs, bits = [], 0.0
        for k, v in data.items():
            t, T = tok.encode(relative(v, v[0]), n_q)
            e = tok.decode(t, T) + v[0, N_POSE:]
            outs.append(np.concatenate([pose_out[k], e], 1))
            bits += prior_bits(prior, t, n_q) * len(t)
        rows[f'face_tokens2_q{n_q}'] = {'kbps_tokens_raw': round(STEP_HZ * n_q * 10 / 1000, 3),
                                        'kbps_tokens_with_prior': round(bits / sec / 1000, 3),
                                        'kbps_total_with_pose': round((bits + pose_bits) / sec / 1000, 3),
                                        **scores(ref, np.concatenate(outs))}
    rows['test_set'] = f'{len(clips)} clips as {len(data)} calls (one per actor), {len(ref)} frames ({len(ref) / FPS / 60:.1f} min), actors never seen in training'
    json.dump(rows, open(out_json, 'w'), indent=1)
    for k, r in rows.items():
        print(k, r)
    return rows


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        a = sys.argv
        steps = int(a[a.index('--steps') + 1]) if '--steps' in a else 8000
        p = train(a[2], a[3], steps=steps, prior_steps=int(a[a.index("--prior-steps") + 1]) if "--prior-steps" in a else steps * 3 // 4)
        if '--test' in a:
            evaluate(p, a[a.index('--test') + 1], os.path.join(a[3], 'face_tokens2_eval.json'))
    else:
        evaluate(sys.argv[2], sys.argv[3], sys.argv[4])
