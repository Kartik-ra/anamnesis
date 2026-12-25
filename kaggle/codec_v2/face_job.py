# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Face tokens with people held out. Input: motion tracks (.npz, 69 numbers per frame at 25 fps) of public clips.

  python face_job.py train <v3|v4>    tokenizer, then its entropy model
  python face_job.py score            one final test on people and videos never used for training or choosing
"""
import glob, hashlib, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from voice_job import VoicePrior, coded_bytes, nll_bits, round_trip

SMOKE = os.environ.get('SMOKE') == '1'
MOTION, OUT = os.environ.get('MOTION', '/kaggle/input'), os.environ.get('OUT', '/kaggle/working/face')
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
POSE, HOP, LEVELS, CODES, N_Q = 6, 4, (8, 5, 5, 5), 1000, 8
LIP, EYE = [6, 12, 14, 17, 19, 20], [11, 13, 15, 16, 18]
# v3 is the design already in the codec. v4: wider, longer memory, trained the way it is used (relative to the first
# frame), with speed and size variation, and averaged weights.
CONFIG = {'v3': dict(c=384, dil=(1, 2), mid=(1,), minutes=60), 'v4': dict(c=512, dil=(1, 2, 4), mid=(1, 3), minutes=110)}
os.makedirs(OUT, exist_ok=True)


def source(name):
    """The person (RAVDESS) or source video (HDTF, CelebV-HQ) a clip comes from."""
    head, _, rest = name.partition('__')
    if head == 'hdtf':
        return rest.rsplit('_', 3)[0]
    return rest.rsplit('_', 1)[0] if head == 'celebvhq' else head


def load():
    clips = {}
    for p in sorted(glob.glob(MOTION + '/**/*.npz', recursive=True)):
        with np.load(p) as z:
            for k in z.files:
                if z[k].ndim == 2 and z[k].shape[1] == 69 and len(z[k]) >= 64 and np.isfinite(z[k]).all():
                    clips[k] = z[k].astype(np.float32)
    split = {'train': {}, 'val': {}, 'test': {}}
    for k, v in clips.items():
        h = int(hashlib.md5(source(k).encode()).hexdigest()[:8], 16) % 100
        split['test' if h >= 85 else 'val' if h >= 75 else 'train'][k] = v
    who = {s: {source(k) for k in d} for s, d in split.items()}
    assert not (who['train'] & who['val'] or who['train'] & who['test'] or who['val'] & who['test'])
    info = {s: dict(clips=len(d), people_or_videos=len(who[s]), hours=round(sum(map(len, d.values())) / 90000, 2)) for s, d in split.items()}
    print(json.dumps(info), flush=True)
    return split, info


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
    def __init__(self):
        super().__init__()
        self.register_buffer('levels', torch.tensor(LEVELS, dtype=torch.float32))
        self.register_buffer('basis', torch.cumprod(torch.tensor([1] + list(LEVELS[:-1])), 0))

    def quantize(self, z):
        half = (self.levels - 1) * 0.5
        off = torch.where(self.levels % 2 == 0, 0.5, 0.0)
        z = torch.tanh(z + torch.tan(off / half)) * half - off
        return (z + (torch.round(z) - z).detach()) / (self.levels // 2)

    def to_index(self, q):
        n = torch.round(q * (self.levels // 2) + self.levels // 2).long()
        return (n.clamp(torch.zeros_like(n), (self.levels - 1).long()) * self.basis).sum(-1)


class Tokenizer(nn.Module):
    def __init__(self, c, dil, mid, d=128, n=63, **_):
        super().__init__()
        self.fsq = FSQ()
        res = lambda ds: [Res(c, k) for k in ds]
        self.enc = nn.Sequential(CConv(n, c, 3), *res(dil), nn.Conv1d(c, c, 4, stride=2, padding=1), *res(mid),
                                 nn.Conv1d(c, c, 4, stride=2, padding=1), *res(mid), CConv(c, d, 1))
        self.projs_in = nn.ModuleList(nn.Linear(d, 4) for _ in range(N_Q))
        self.projs_out = nn.ModuleList(nn.Linear(4, d) for _ in range(N_Q))
        self.dec = nn.Sequential(CConv(d, c, 3), *res(mid), nn.ConvTranspose1d(c, c, 4, stride=2, padding=1), *res(mid),
                                 nn.ConvTranspose1d(c, c, 4, stride=2, padding=1), *res(mid), nn.GELU(), CConv(c, n, 3))
        self.register_buffer('mean', torch.zeros(n))
        self.register_buffer('std', torch.ones(n))

    def forward(self, x, levels):
        r = self.enc(x).transpose(1, 2)
        out, idx = torch.zeros_like(r), []
        for l in range(levels):
            q = self.fsq.quantize(self.projs_in[l](r))
            idx.append(self.fsq.to_index(q))
            y = self.projs_out[l](q)
            out, r = out + y, r - y.detach()
        return self.dec(out.transpose(1, 2)), torch.stack(idx, -1)


def relative(v):
    rel = v[:, POSE:] - v[0, POSE:]
    return rel, np.concatenate([rel, np.repeat(rel[-1:], -len(rel) % HOP, 0)])


@torch.no_grad()
def run(model, v, levels):
    rel, x = relative(v)
    y, idx = model(((torch.from_numpy(x).to(DEV) - model.mean) / model.std).T[None], levels)
    return rel, (y[0].T * model.std + model.mean)[:len(rel)].float().cpu().numpy(), idx[0].cpu().numpy().astype(np.int16)


def measure(model, clips, levels):
    """Mean over clips of the within-clip correlation, for all expression channels and for the lip openings."""
    model.eval()
    expr, lip, rms = [], [], []
    for v in clips:
        a, b, _ = run(model, v, levels)
        rms.append(float(np.sqrt(((a - b) ** 2).mean())))
        a, b = a - a.mean(0), b - b.mean(0)
        c = (a * b).sum(0) / np.maximum(np.sqrt((a * a).sum(0) * (b * b).sum(0)), 1e-12)
        moving = a.std(0) > 1e-3
        if moving.any():
            expr.append(float(c[moving].mean()))
        ys = [3 * k + 1 for k in (14, 19, 20) if a[:, 3 * k + 1].std() > 1e-4]
        if ys:
            lip.append(float(c[ys].mean()))
    return dict(expression=round(float(np.mean(expr)), 4), lips=round(float(np.mean(lip)), 4), rms=round(float(np.mean(rms)), 6))


def some(d, n):
    keys = sorted(d, key=lambda k: hashlib.sha1(k.encode()).hexdigest())
    by = {}
    for k in keys:
        by.setdefault(k.split('__')[0] if k.startswith(('hdtf', 'celebvhq')) else 'ravdess', []).append(k)
    return {h: [d[k] for k in ks[:n]] for h, ks in by.items()}


def train(name):
    if os.path.exists(f'{OUT}/face_{name}.json'):
        return
    split, info = load()
    cfg = CONFIG[name]
    budget = (0.3 if SMOKE else cfg['minutes'] * float(os.environ.get('TIME_SCALE', '1'))) * 60
    tr, keys = split['train'], sorted(split['train'])
    p = np.array([len(tr[k]) for k in keys], float)
    if name == 'v4':  # the studio clips are more than half of the hours; let real-world videos count as much
        real = np.array([k.startswith(('hdtf', 'celebvhq')) for k in keys])
        p[real] *= p[~real].sum() / p[real].sum()
    p /= p.sum()
    val = [v for vs in some(split['val'], 5 if SMOKE else 60).values() for v in vs]
    m = Tokenizer(**cfg).to(DEV)
    s = np.concatenate([tr[k][:, POSE:] - tr[k][0, POSE:] for k in keys])
    m.mean.copy_(torch.from_numpy(s.mean(0)))
    m.std.copy_(torch.from_numpy(s.std(0) + 1e-4))
    w = np.ones(63, np.float32)
    for k in EYE:
        w[3 * k:3 * k + 3] = 3
    for k in LIP:
        w[3 * k:3 * k + 3] = 5
    w = torch.from_numpy(w).to(DEV)[None, :, None]
    base = 1e-3 if name == 'v3' else 6e-4
    opt = torch.optim.AdamW(m.parameters(), lr=base, weight_decay=1e-4 if name == 'v3' else 1e-2)
    ema = [q.detach().clone() for q in m.parameters()]
    rng, win, bs = np.random.default_rng(3), (64 if name == 'v3' else 96), 128
    t0, step, frac, best, hist, next_eval = time.time(), 0, 0.0, -1, [], 0.05
    while frac < 1:
        frac = (time.time() - t0) / budget
        for g in opt.param_groups:
            g['lr'] = base * min(1, (step + 1) / 500) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1, frac))))
        x = np.zeros((bs, win, 63), np.float32)
        for b, i in enumerate(rng.choice(len(keys), bs, p=p)):
            v = tr[keys[i]][:, POSE:]
            if name == 'v4' and rng.random() < 0.5:  # play it a little slower or faster
                n = max(win, int(len(v) * rng.uniform(0.8, 1.25)))
                at = np.linspace(0, len(v) - 1, n)
                lo = np.minimum(at.astype(int), len(v) - 2)
                v = v[lo] + (v[lo + 1] - v[lo]) * (at - lo)[:, None].astype(np.float32)
            if len(v) < win:
                v = np.concatenate([v, np.repeat(v[-1:], win - len(v), 0)])
            j = rng.integers(len(v) - win + 1)
            ref = v[0 if name == 'v4' and rng.random() < 0.7 else rng.integers(len(v))]
            x[b] = (v[j:j + win] - ref) * (rng.uniform(0.75, 1.35) if name == 'v4' else 1)
        x = ((torch.from_numpy(x).to(DEV) - m.mean) / m.std).transpose(1, 2)
        m.train()
        y, _ = m(x, int(rng.integers(1, N_Q + 1)) if rng.random() < 0.7 else N_Q)
        d = (y - x) if name == 'v3' else (y - x)[..., 8:]
        loss = (d ** 2 * w).mean() + 0.5 * (d[..., 1:] - d[..., :-1]).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        step += 1
        torch._foreach_lerp_(ema, [q.detach() for q in m.parameters()], 1 - min(0.999, step / (step + 10)))
        if frac >= next_eval or frac >= 1:
            now = [q.detach().clone() for q in m.parameters()]
            if name == 'v4':
                for q, e in zip(m.parameters(), ema):
                    q.data.copy_(e)
            r = {f'q{q}': measure(m, val, q) for q in (4, 8)}
            mean = (r['q4']['expression'] + r['q8']['expression']) / 2
            hist.append(dict(step=step, **r))
            if mean > best:
                best = mean
                torch.save(dict(config=cfg, model=m.state_dict()), f'{OUT}/face_{name}.pt')
            print(f'{name} step {step} loss {loss.item():.4f} {(time.time() - t0) / 60:.0f} min  val q4 {r["q4"]["expression"]:.3f} '
                  f'q8 {r["q8"]["expression"]:.3f} lips {r["q8"]["lips"]:.3f}', flush=True)
            for q, e in zip(m.parameters(), now):
                q.data.copy_(e)
            next_eval = frac + (0.45 if SMOKE else 0.04)
    m.load_state_dict(torch.load(f'{OUT}/face_{name}.pt', map_location=DEV)['model'])
    m.eval()
    prior = train_prior(name, m, tr, val, 0.2 if SMOKE else 20)
    json.dump(dict(design=cfg, steps=step, split=info, history=hist, entropy_model=prior), open(f'{OUT}/face_{name}.json', 'w'), indent=1)


def train_prior(name, tok, tr, val, minutes):
    shape = dict(n_q=N_Q, k=CODES, d=192, layers=3, heads=4, ctx=64)
    seqs, vs = [run(tok, v, N_Q)[2] for v in tr.values()], [run(tok, v, N_Q)[2] for v in val]
    m = VoicePrior(**shape, drop=0.25).to(DEV)
    for e in [*m.emb, *m.inner]:
        nn.init.normal_(e.weight, std=0.05)
    opt = torch.optim.AdamW(m.parameters(), lr=4e-4, weight_decay=0.1)
    rng, t0, step, best, last = np.random.default_rng(4), time.time(), 0, 1e9, time.time()
    p = np.array([len(s) for s in seqs], float)
    p /= p.sum()
    while True:
        frac = (time.time() - t0) / (minutes * 60)
        for g in opt.param_groups:
            g['lr'] = 4e-4 * min(1, (step + 1) / 300) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, frac))))
        x, y = np.zeros((96, 64, N_Q), np.int64), np.full((96, 64, N_Q), -100, np.int64)
        for b, i in enumerate(rng.choice(len(seqs), 96, p=p)):
            s = seqs[i]
            j = 0 if len(s) <= 64 or rng.random() < 0.4 else rng.integers(len(s) - 63)
            c = s[j:j + 64]
            x[b, :len(c)], y[b, :len(c)] = c, c
        m.train()
        lg = m(torch.from_numpy(x).to(DEV))
        loss = F.cross_entropy(lg.reshape(-1, CODES), torch.from_numpy(y).to(DEV).reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        step += 1
        if time.time() - last > (4 if SMOKE else 45) or frac >= 1:
            last, v = time.time(), nll_bits(m, vs)
            print(f'{name} entropy model step {step} val {v.mean():.3f} of {math.log2(CODES):.2f} bits', flush=True)
            if v.mean() < best:
                best = v.mean()
                torch.save(m.state_dict(), f'{OUT}/face_{name}_prior.pt')
        if frac >= 1:
            break
    m.load_state_dict(torch.load(f'{OUT}/face_{name}_prior.pt', map_location=DEV))
    temp = min((1.0, 1.1, 1.2, 1.35), key=lambda t: nll_bits(m, vs, t).mean())
    return dict(shape=shape, temperature=temp, steps=step, val_bits=[round(float(b), 3) for b in nll_bits(m, vs, temp)])


def score():
    split, info = load()
    groups = some(split['test'], 4 if SMOKE else 150)
    out = dict(split=info, clips_scored={h: len(v) for h, v in groups.items()}, smoke=SMOKE,
               note='coded_kbps: real arithmetic-coded bytes of the 63 expression numbers, one packet per clip; head pose is coded separately',
               test={})
    for name in CONFIG:
        if not os.path.exists(f'{OUT}/face_{name}.json'):
            continue
        ck = torch.load(f'{OUT}/face_{name}.pt', map_location=DEV)
        tok = Tokenizer(**ck['config']).to(DEV)
        tok.load_state_dict(ck['model'])
        e = json.load(open(f'{OUT}/face_{name}.json'))['entropy_model']
        prior = VoicePrior(**e['shape']).to(DEV)
        prior.load_state_dict(torch.load(f'{OUT}/face_{name}_prior.pt', map_location=DEV))
        prior.eval()
        res = {}
        for q in (1, 2, 4, 6, 8):
            res[f'q{q}'] = dict(raw_kbps=round(25 / HOP * q * math.log2(CODES) / 1000, 3))
            for h, vs in {**groups, 'all': [v for g in groups.values() for v in g]}.items():
                size = sum(coded_bytes(prior, e['temperature'], run(tok, v, N_Q)[2], q) for v in vs)
                res[f'q{q}'][h] = dict(measure(tok, vs, q), coded_kbps=round(size * 8 / sum(map(len, vs)) * 25 / 1000, 4))
            print(name, f'q{q}', res[f'q{q}']['all'], flush=True)
        few = [run(tok, v, N_Q)[2] for g in groups.values() for v in g[:2]]
        cpu = prior.cpu().double()
        res['exact_round_trips'] = f"{sum(round_trip(cpu, e['temperature'], s) for s in few)} of {len(few)}"
        print(name, 'exact round trips', res['exact_round_trips'], flush=True)
        out['test'][name] = res
        json.dump(out, open(f'{OUT}/face_held_out.json', 'w'), indent=1)


if __name__ == '__main__':
    torch.manual_seed(0)
    train(sys.argv[2]) if sys.argv[1] == 'train' else score()
    print('finished', *sys.argv[1:], flush=True)
