# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Voice layer: train on LibriTTS, then a like-for-like test on LibriTTS test-clean. Public data only.

  python voice_job.py tok <shard> <shards>    speech -> tokens for every codec
  python voice_job.py prior <codec>           learned entropy model for that codec's tokens
  python voice_job.py tune <codec>            receiver-side upgrade: same tokens, better decoder, zero extra bits
  python voice_job.py score                   real coded bytes and quality on test-clean
"""
import glob, hashlib, io, json, math, multiprocessing as mp, os, struct, sys, tarfile, time
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import resample_poly

SMOKE = os.environ.get('SMOKE') == '1'
CHECK = os.environ.get('CHECK') == '1'  # real sizes for a minute: finds memory problems before the long run
DATA = os.environ.get('DATA', '/kaggle/tmp/libritts')
OUT = os.environ.get('OUT', '/kaggle/working/voice')
SCALE = float(os.environ.get('TIME_SCALE', '1'))  # below 1 when there is only one GPU
TOK_MIN, PRIOR_MIN, TUNE_MIN = (0.4, 0.3, 0.5) if SMOKE else (60 * SCALE, 40 * SCALE, 120 * SCALE)
if CHECK:
    PRIOR_MIN, TUNE_MIN = 1, 2
N_TEST = 6 if SMOKE else 1000
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
os.makedirs(OUT, exist_ok=True)

FOCAL = {'focal25': ('lucadellalib/focalcodec_25hz', 25, 8192),
         'focal50': ('lucadellalib/focalcodec_50hz', 50, 8192),
         'focal50s': ('lucadellalib/focalcodec_50hz_2k_causal', 50, 2048)}
CODECS = os.environ.get('CODECS', 'focal25,focal50s,focal50,mimi16').split(',')
SHAPE = {'mimi16': dict(n_q=16, k=2048, d=256, layers=4, heads=8, ctx=128),
         'focal25': dict(n_q=1, k=8192, d=384, layers=6, heads=6, ctx=512, bits=13),
         'focal50': dict(n_q=1, k=8192, d=384, layers=6, heads=6, ctx=512, bits=13),
         'focal50s': dict(n_q=1, k=2048, d=384, layers=6, heads=6, ctx=512, bits=11)}


# ---- data ---------------------------------------------------------------------------------
def clips(split, shard=0, shards=1):
    """(name, 24 kHz mono float32) for every wav in a LibriTTS archive, in archive order."""
    path = f'{DATA}/{split}.tar.gz'
    if not os.path.exists(path):
        return
    i = 0
    try:
        with tarfile.open(path, 'r|gz') as tar:
            for m in tar:
                if not m.name.endswith('.wav'):
                    continue
                i += 1
                if i % shards == shard:
                    x, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype='float32')
                    assert sr == 24000
                    yield os.path.basename(m.name)[:-4], x
    except (EOFError, tarfile.ReadError) as e:
        print('archive ends early:', split, e, flush=True)


def to16(x):
    return resample_poly(x, 2, 3).astype(np.float32)


def test_names(names):
    """The same fixed pseudo-random clips for every codec, chosen by name only."""
    return sorted(names, key=lambda n: hashlib.sha1(n.encode()).hexdigest())[:N_TEST]


def load_tokens(codec, split):
    out = {}
    for p in sorted(glob.glob(f'{OUT}/tok/{split}_{codec}_*.npz')):
        with np.load(p) as z:  # read each array once: z['tok'] loads the whole file again every time
            tok, length, names = z['tok'], z['len'], z['name']
        for n, e, l in zip(names, np.cumsum(length), length):
            out[str(n)] = tok[e - l:e]
    return out


# ---- codecs -------------------------------------------------------------------------------
def load_focal(codec):
    import focalcodec
    return focalcodec.FocalCodec.from_pretrained(FOCAL[codec][0]).to(DEV).eval().requires_grad_(False)


def load_mimi():
    from transformers import MimiModel
    return MimiModel.from_pretrained('kyutai/mimi').to(DEV).eval().requires_grad_(False)


@torch.no_grad()
def tokenise(shard, shards):
    os.makedirs(f'{OUT}/tok', exist_ok=True)
    focal = {c: load_focal(c) for c in CODECS if c in FOCAL}
    mimi = load_mimi() if 'mimi16' in CODECS else None
    for c, m in focal.items():
        if shard == 0:
            np.save(f'{OUT}/tok/codebook_{c}.npy', np.sign(m.codebook.float().cpu().numpy()).astype(np.int8))
    t0 = time.time()
    for split in ('test-clean', 'dev-clean', 'train-clean-100', 'train-clean-360'):
        if all(os.path.exists(f'{OUT}/tok/{split}_{c}_{shard}.npz') for c in CODECS):
            continue
        store = {c: [] for c in CODECS}
        names, sec = [], 0.0
        for name, x in clips(split, shard, shards):
            if len(x) < 24000 or len(x) > 24000 * 30:
                continue
            x16 = torch.from_numpy(to16(x))[None].to(DEV)
            for c, m in focal.items():
                store[c].append(m.sig_to_toks(x16)[0].cpu().numpy().astype(np.int16)[:, None])
            if mimi is not None:
                store['mimi16'].append(mimi.encode(torch.from_numpy(x)[None, None].to(DEV), num_quantizers=16)
                                       .audio_codes[0].T.cpu().numpy().astype(np.int16))
            names.append(name)
            sec += len(x) / 24000
            if len(names) % 2000 == 0:
                print(f'{split} {len(names)} clips, {sec / 3600:.1f} h, {(time.time() - t0) / 60:.0f} min', flush=True)
            if split.startswith('train') and time.time() - t0 > TOK_MIN * 60:
                print('time budget reached in', split, flush=True)
                break
            if SMOKE and len(names) >= 24:
                break
        if not names:
            continue
        for c, v in store.items():
            np.savez(f'{OUT}/tok/{split}_{c}_{shard}.npz', tok=np.concatenate(v), len=[len(a) for a in v], name=names)
        print(f'{split} done: {len(names)} clips, {sec / 3600:.2f} h', flush=True)


# ---- entropy model ------------------------------------------------------------------------
class VoicePrior(nn.Module):
    """Same network as genai/voice_prior.py; `bits` adds the binary code of a single-codebook token as a feature."""

    def __init__(self, n_q, k, d, layers, heads, ctx, bits=0, drop=0.0, codebook=None):
        super().__init__()
        self.n_q, self.k, self.ctx, self.bits = n_q, k, ctx, bits
        self.emb = nn.ModuleList(nn.Embedding(k, d) for _ in range(n_q))
        self.start = nn.Parameter(torch.zeros(d))
        self.pos = nn.Parameter(torch.randn(ctx, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=drop, batch_first=True, norm_first=True, activation='gelu')
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.inner = nn.ModuleList(nn.Embedding(k, d) for _ in range(n_q))
        self.head = nn.ModuleList(nn.Linear(d, k) for _ in range(n_q))
        if bits:
            self.register_buffer('codebook', torch.zeros(k, bits) if codebook is None else torch.tensor(codebook).float())
            self.bit_in, self.bit_out = nn.Linear(bits, d), nn.Linear(d, bits)
            nn.init.normal_(self.emb[0].weight, std=0.02)
            nn.init.normal_(self.head[0].weight, std=0.002)

    def embed(self, toks):
        e = sum(self.emb[q](toks[..., q]) for q in range(self.n_q))
        return e + self.bit_in(self.codebook[toks[..., 0]]) if self.bits else e

    def hidden(self, past):
        """past (B, L-1, n_q) -> hidden states (B, L, d) that predict frames 0..L-1"""
        x = self.start.expand(past.shape[0], 1, -1)
        if past.shape[1]:
            x = torch.cat([x, self.embed(past)], 1)
        n = x.shape[1]
        mask = torch.triu(torch.full((n, n), float('-inf'), device=x.device, dtype=x.dtype), 1)
        return self.tf(x + self.pos[:n], mask=mask)

    def logits(self, h, q):
        out = self.head[q](h)
        return out + self.bit_out(h) @ self.codebook.T if self.bits else out

    def forward(self, toks):
        acc, out = self.hidden(toks[:, :-1]), []
        for q in range(self.n_q):
            out.append(self.logits(acc, q))
            acc = acc + self.inner[q](toks[..., q])
        return torch.stack(out, 2)


def windows(n, ctx):
    """How a clip of n frames is covered: (window start, first frame predicted, end). Matches voice_prior.state()."""
    out, half = [(0, 0, min(n, ctx))], ctx // 2
    t = ctx
    while t < n:
        off = ((t - ctx) // half + 1) * half
        end = min(n, off + ctx)
        out.append((off, t, end))
        t = end
    return out


@torch.no_grad()
def clip_logits(model, toks):
    """Logits for every frame of one clip (n, n_q, k)."""
    t = torch.from_numpy(toks.astype(np.int64)).to(DEV)
    return torch.cat([model(t[None, off:end])[0, first - off:] for off, first, end in windows(len(t), model.ctx)])


def nll_bits(model, seqs, temp=1.0):
    model.eval()
    tot, n = np.zeros(model.n_q), 0
    for s in seqs:
        lg = clip_logits(model, s).float() / temp
        t = torch.from_numpy(s.astype(np.int64)).to(DEV)
        ce = F.cross_entropy(lg.reshape(-1, model.k), t.reshape(-1), reduction='none').view(len(s), -1)
        tot += ce.sum(0).cpu().numpy() / math.log(2)
        n += len(s)
    return tot / n


def rate_of(codec):
    return 12.5 if codec == 'mimi16' else FOCAL[codec][1]


def train_prior(codec):
    done = f'{OUT}/prior_{codec}.json'
    if os.path.exists(done):
        return
    shape = SHAPE[codec]
    book = np.load(f'{OUT}/tok/codebook_{codec}.npy') if shape.get('bits') else None
    train = [v for s in ('train-clean-100', 'train-clean-360') for v in load_tokens(codec, s).values()]
    val = [v for _, v in sorted(load_tokens(codec, 'dev-clean').items())]
    val = [val[i] for i in np.random.default_rng(0).permutation(len(val))[:8 if SMOKE else 300]]
    if SMOKE and not train:
        train = val
    ctx, bs = shape['ctx'], (4 if SMOKE else 48)
    if SMOKE:
        shape = dict(shape, d=48, layers=1, heads=4)
    model = VoicePrior(**shape, drop=0.1, codebook=book).to(DEV)
    frames = sum(len(s) for s in train)
    print(codec, 'train', len(train), 'clips', round(frames / rate_of(codec) / 3600, 1), 'h, parameters',
          round(sum(p.numel() for p in model.parameters()) / 1e6, 2), 'M', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.05, betas=(0.9, 0.98))
    scaler = torch.amp.GradScaler('cuda', enabled=DEV == 'cuda')
    rng, p = np.random.default_rng(1), np.array([len(s) for s in train], float)
    p /= p.sum()
    raw = math.log2(shape['k'])
    best, hist, t0, step, frac = 1e9, [], time.time(), 0, 0.0
    order = rng.choice(len(train), size=200000, p=p)
    while frac < 1:
        frac = (time.time() - t0) / (PRIOR_MIN * 60)
        lr = 4e-4 * min(1, (step + 1) / 1000) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, frac))))
        for g in opt.param_groups:
            g['lr'] = lr
        batch, lab = np.zeros((bs, ctx, shape['n_q']), np.int64), np.full((bs, ctx, shape['n_q']), -100, np.int64)
        for b in range(bs):
            s = train[order[(step * bs + b) % len(order)]]
            i = 0 if len(s) <= ctx or rng.random() < 0.4 else rng.integers(len(s) - ctx + 1)
            c = s[i:i + ctx]
            batch[b, :len(c)] = c
            lab[b, :len(c)] = c
        used = int((lab[:, :, 0] >= 0).sum(1).max())
        x, y = (torch.from_numpy(a[:, :used]).to(DEV) for a in (batch, lab))
        model.train()
        with torch.autocast('cuda', torch.float16, enabled=DEV == 'cuda'):
            lg = model(x)
        loss = F.cross_entropy(lg.float().reshape(-1, model.k), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % (20 if SMOKE else 1000) == 0 or frac >= 1:
            v = nll_bits(model, val)
            hist.append([step, round(float(v.mean()), 4)])
            if v.mean() < best:
                best = v.mean()
                torch.save({k: t.half() if t.is_floating_point() else t for k, t in model.state_dict().items()}, f'{OUT}/prior_{codec}.pt')
            print(f'{codec} step {step} train {loss.item() / math.log(2):.3f} val {v.mean():.3f} of {raw:.0f} bits  '
                  f'{(time.time() - t0) / 60:.0f} min', flush=True)
    model.load_state_dict(torch.load(f'{OUT}/prior_{codec}.pt', map_location=DEV))
    temp = min((1.0, 0.95, 1.05, 1.1), key=lambda t: nll_bits(model, val, t).mean())
    v = nll_bits(model, val, temp)
    json.dump(dict(codec=codec, shape=shape, steps=step, train_hours=frames / rate_of(codec) / 3600, temperature=temp,
                   dev_bits_per_token=[round(float(b), 3) for b in v], raw_bits=raw, history=hist), open(done, 'w'), indent=1)


# ---- receiver-side upgrade ----------------------------------------------------------------
class STFTDisc(nn.Module):
    def __init__(self, n_fft):
        super().__init__()
        self.n_fft = n_fft
        self.register_buffer('win', torch.hann_window(n_fft), persistent=False)
        c = [1, 32, 64, 128, 128]
        self.convs = nn.ModuleList(nn.utils.parametrizations.weight_norm(nn.Conv2d(a, b, (5, 3), (2, 1), (2, 1))) for a, b in zip(c, c[1:]))
        self.out = nn.utils.parametrizations.weight_norm(nn.Conv2d(c[-1], 1, 3, 1, 1))

    def forward(self, x):
        s = torch.stft(x, self.n_fft, self.n_fft // 4, window=self.win, return_complex=True).abs().clamp_min(1e-5)
        h, feats = torch.log(s)[:, None], []
        for c in self.convs:
            h = F.leaky_relu(c(h), 0.1)
            feats.append(h)
        return self.out(h), feats


def mel_matrix(n_fft, bins, sr=16000):
    hz = 700 * (10 ** (np.linspace(0, 2595 * np.log10(1 + sr / 2 / 700), bins + 2) / 2595) - 1)
    f = np.linspace(0, sr / 2, n_fft // 2 + 1)
    up, down = (f[None] - hz[:-2, None]) / np.diff(hz)[:-1, None], (hz[2:, None] - f[None]) / np.diff(hz)[1:, None]
    return torch.from_numpy(np.maximum(0, np.minimum(up, down))).float()


class MelLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.sizes = [(256, 20), (512, 40), (1024, 80), (2048, 120)]
        for n, b in self.sizes:
            self.register_buffer(f'm{n}', mel_matrix(n, b), persistent=False)
            self.register_buffer(f'w{n}', torch.hann_window(n), persistent=False)

    def forward(self, a, b):
        tot = 0
        for n, _ in self.sizes:
            fa, fb = (torch.log((getattr(self, f'm{n}') @ torch.stft(x, n, n // 4, window=getattr(self, f'w{n}'), return_complex=True).abs()).clamp_min(1e-4)) for x in (a, b))
            tot = tot + (fa - fb).abs().mean()
        return tot / len(self.sizes)


def visqol_init():
    global V
    os.environ['OMP_NUM_THREADS'] = '1'
    from visqol import VisqolApi
    V = {}
    for name, lattice in (('lattice', True), ('polynomial', False)):
        V[name] = VisqolApi()
        V[name].create(mode='speech', use_lattice_model=lattice)


def quality(pair):
    """ViSQOL (both speech mappings) and STOI for one clip at 16 kHz."""
    from pystoi import stoi
    ref, deg = pair
    try:
        r = {k: float(v.measure_from_arrays(ref.astype(np.float64), deg.astype(np.float64), sample_rate=16000).moslqo) for k, v in V.items()}
        r['stoi'] = float(stoi(ref, deg, 16000))
        return r
    except Exception as e:
        return {'error': repr(e)}


def fit(x, n):
    return np.pad(x[:n], (0, max(0, n - len(x)))).astype(np.float32)


@torch.no_grad()
def decode_focal(m, toks, n):
    y = m.toks_to_sig(torch.from_numpy(toks[:, 0].astype(np.int64))[None].to(DEV))[0].float().cpu().numpy()
    if m.sample_rate_output == 24000:
        y = to16(y)
    return fit(np.clip(y, -1, 1), n)


def tune(codec):
    done = f'{OUT}/tune_{codec}.json'
    if os.path.exists(done):
        return
    m = load_focal(codec)
    assert m.sample_rate_output == 16000, 'the upgrade is written for the 16 kHz models'
    hop = 16000 // FOCAL[codec][1]
    toks = load_tokens(codec, 'train-clean-100') or load_tokens(codec, 'dev-clean')
    pool, sec = [], 0.0
    for name, x in clips('train-clean-100' if os.path.exists(f'{DATA}/train-clean-100.tar.gz') else 'dev-clean'):
        if name in toks and len(x) >= 24000 * 2.7:
            pool.append(((to16(x) * 32767).astype(np.int16), toks[name][:, 0]))
            sec += len(x) / 24000
            if sec > (3600 if CHECK else 30 * 3600) or (SMOKE and len(pool) >= 6):
                break
    dt = load_tokens(codec, 'dev-clean')
    pick = set(sorted(dt, key=lambda n: hashlib.sha1(n.encode()).hexdigest())[:3 if SMOKE else 64])
    dev = [(to16(x), dt[n]) for n, x in clips('dev-clean') if n in pick]
    print(codec, 'speech for training', round(sec / 3600, 1), 'h', flush=True)
    G = [m.decompressor, m.decoder]
    params = [p.requires_grad_(True) for g in G for p in g.parameters()]
    D = nn.ModuleList(STFTDisc(n) for n in (256, 512, 1024, 2048)).to(DEV)
    mel = MelLoss().to(DEV)
    og = torch.optim.AdamW(params, lr=1e-4, betas=(0.8, 0.99), weight_decay=0.01)
    od = torch.optim.AdamW(D.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.01)
    ctx = mp.get_context('spawn')
    rng, bs, n_tok = np.random.default_rng(2), (2 if SMOKE else 12), int(2.56 * FOCAL[codec][1])
    ema = [p.detach().clone() for p in params]
    hist, best, t0, step, next_eval, budget = [], -1, time.time(), 0, 0.0, TUNE_MIN * 60
    with ctx.Pool(2, visqol_init) as pool_q:
        while True:
            frac = (time.time() - t0) / budget
            if frac >= next_eval or frac >= 1:
                now = [p.detach().clone() for p in params]
                for p, e in zip(params, ema):
                    p.data.copy_(e)
                q = [r for r in pool_q.map(quality, [(x, decode_focal(m, t, len(x))) for x, t in dev]) if 'error' not in r]
                row = {'step': step, **{k: round(float(np.mean([r[k] for r in q])), 4) for k in q[0]}}
                hist.append(row)
                print(codec, f'{(time.time() - t0) / 60:.0f} min dev', row, flush=True)
                if row['lattice'] > best:  # chosen on dev-clean, never on the test clips
                    best = row['lattice']
                    torch.save({k: v.half() if v.is_floating_point() else v for k, v in m.state_dict().items()
                                if k.startswith(('decompressor.', 'decoder.'))}, f'{OUT}/tuned_{codec}.pt')
                for p, w in zip(params, now):
                    p.data.copy_(w)
                next_eval = frac + (0.4 if SMOKE else 1 / 12)
                if frac >= 1:
                    break
            for o, base in ((og, 1e-4), (od, 2e-4)):
                for g in o.param_groups:
                    g['lr'] = base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, frac))))
            xs, ts = [], []
            for _ in range(bs):
                a, t = pool[rng.integers(len(pool))]
                i = rng.integers(min(len(t), len(a) // hop) - n_tok + 1)
                xs.append(a[i * hop:(i + n_tok) * hop].astype(np.float32) / 32767)
                ts.append(t[i:i + n_tok].astype(np.int64))
            x, t = torch.from_numpy(np.stack(xs)).to(DEV), torch.from_numpy(np.stack(ts)).to(DEV)
            y = m.toks_to_sig(t)[:, :x.shape[1]]
            x = x[:, :y.shape[1]]
            e = hop * 4  # the ends of a cut segment have no context, leave them out
            x, y = x[:, e:-e], y[:, e:-e]
            adv = frac > 0.08
            if adv:
                ld = sum(F.relu(1 - d(x)[0]).mean() + F.relu(1 + d(y.detach())[0]).mean() for d in D) / len(D)
                od.zero_grad(set_to_none=True)
                ld.backward()
                nn.utils.clip_grad_norm_(D.parameters(), 5.0)
                od.step()
            lm = mel(y, x)
            loss = 15 * lm
            if frac > 0.12:
                for d in D:
                    o, ff = d(y)
                    with torch.no_grad():
                        _, fr = d(x)
                    loss = loss + (-o.mean() + 2 * sum((a - b).abs().mean() for a, b in zip(ff, fr)) / len(fr)) / len(D)
            og.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(params, 5.0)
            if torch.isfinite(norm):
                og.step()
            step += 1
            k = min(0.999, step / (step + 10))
            torch._foreach_lerp_(ema, [p.detach() for p in params], 1 - k)
            if step % 500 == 0:
                print(f'{codec} step {step} mel {lm.item():.4f}  {(time.time() - t0) / 60:.0f} min', flush=True)
    json.dump(dict(codec=codec, steps=step, train_hours=sec / 3600, dev_history=hist, best_dev_visqol=best), open(done, 'w'), indent=1)


# ---- the test -----------------------------------------------------------------------------
class Coder:
    """The project's integer arithmetic coder, encoder side (genai/entropy.py)."""
    TOP, HALF, Q = (1 << 32) - 1, 1 << 31, 1 << 30

    def __init__(self):
        self.lo, self.hi, self.pending, self.bits = 0, self.TOP, 0, []

    def emit(self, b):
        self.bits.append(b)
        self.bits.extend([1 - b] * self.pending)
        self.pending = 0

    def encode(self, start, freq, total):
        span = self.hi - self.lo + 1
        self.hi = self.lo + span * (start + freq) // total - 1
        self.lo += span * start // total
        while True:
            if self.hi < self.HALF:
                self.emit(0)
            elif self.lo >= self.HALF:
                self.emit(1)
                self.lo -= self.HALF
                self.hi -= self.HALF
            elif self.lo >= self.Q and self.hi < 3 * self.Q:
                self.pending += 1
                self.lo -= self.Q
                self.hi -= self.Q
            else:
                return
            self.lo, self.hi = self.lo * 2, self.hi * 2 + 1

    def finish(self):
        self.pending += 1
        self.emit(0 if self.lo < self.Q else 1)
        b = self.bits + [0] * (-len(self.bits) % 8)
        return np.packbits(np.array(b, np.uint8)).tobytes()


class Uncoder:
    def __init__(self, data):
        self.bits = np.unpackbits(np.frombuffer(data, np.uint8)).tolist() + [0] * 96
        self.p, self.lo, self.hi, self.code = 32, 0, Coder.TOP, int(''.join(map(str, self.bits[:32])), 2)

    def target(self, total):
        return ((self.code - self.lo + 1) * total - 1) // (self.hi - self.lo + 1)

    def consume(self, start, freq, total):
        span = self.hi - self.lo + 1
        self.hi = self.lo + span * (start + freq) // total - 1
        self.lo += span * start // total
        while True:
            if self.hi < Coder.HALF:
                d = 0
            elif self.lo >= Coder.HALF:
                d = Coder.HALF
            elif self.lo >= Coder.Q and self.hi < 3 * Coder.Q:
                d = Coder.Q
            else:
                return
            self.lo, self.hi, self.code = (self.lo - d) * 2, (self.hi - d) * 2 + 1, (self.code - d) * 2 + self.bits[self.p]
            self.p += 1


def tables(lg, temp):
    f = torch.floor(torch.softmax(lg.double() / temp, -1) * (1 << 20)).long() + 1
    return f, torch.cumsum(f, -1)


@torch.no_grad()
def coded_bytes(model, temp, toks, books=None):
    """Size of the real packet for one clip: 2 bytes of length plus the arithmetic-coded tokens."""
    f, cum = tables(clip_logits(model, toks), temp)
    t = torch.from_numpy(toks.astype(np.int64)).to(DEV)[..., None]
    fr, end, tot = f.gather(-1, t)[..., 0], cum.gather(-1, t)[..., 0], cum[..., -1]
    if books:
        fr, end, tot = fr[:, :books], end[:, :books], tot[:, :books]
    c = Coder()
    for a, b, z in zip((end - fr).reshape(-1).tolist(), fr.reshape(-1).tolist(), tot.reshape(-1).tolist()):
        c.encode(a, b, z)
    return len(struct.pack('<H', len(toks)) + c.finish())


@torch.no_grad()
def round_trip(model, temp, toks):
    """Encode, then decode from the bytes alone, one token at a time, in float64 on the CPU."""
    half = model.ctx // 2

    def walk(step):
        past = []
        for t in range(len(toks)):
            off = 0 if t < model.ctx else ((t - model.ctx) // half + 1) * half
            p = torch.tensor(past[off:], dtype=torch.long).view(1, -1, model.n_q)
            h, frame = model.hidden(p)[0, -1], []
            for q in range(model.n_q):
                f, cum = tables(model.logits(h, q), temp)
                frame.append(step(f.numpy(), cum.numpy()))
                h = h + model.inner[q].weight[frame[-1]]
            past.append(frame)
        return np.array(past)
    enc, src = Coder(), iter(toks.reshape(-1).tolist())

    def put(f, cum):
        s = next(src)
        enc.encode(int(cum[s] - f[s]), int(f[s]), int(cum[-1]))
        return s
    walk(put)
    dec = Uncoder(enc.finish())

    def get(f, cum):
        s = int(np.searchsorted(cum, dec.target(int(cum[-1])), side='right'))
        dec.consume(int(cum[s] - f[s]), int(f[s]), int(cum[-1]))
        return s
    return bool((walk(get) == toks).all())


# Published numbers on LibriTTS test-clean at 16 kHz. FocalCodec 25 Hz is in UMelCodec's own table, so our score for
# the same public model shows whether the two test set-ups agree.
PUBLISHED = {'UMelCodec': dict(kbps=0.325, visqol=3.80, stoi=0.86), 'FocalCodec 25 Hz (their measurement)': dict(kbps=0.325, visqol=3.48, stoi=0.83),
             'P2PSynCodec': dict(kbps=0.5, visqol=3.476, stoi=0.823, utmos=3.947)}


def score():
    first = load_tokens(CODECS[0], 'test-clean')
    chosen = set(test_names(first))
    ref24 = {n: x for n, x in clips('test-clean') if n in chosen}
    names = sorted(ref24)
    ref = {n: to16(ref24[n]) for n in names}
    seconds = sum(len(x) for x in ref.values()) / 16000
    print('test clips', len(names), 'minutes', round(seconds / 60, 1), flush=True)
    rows, systems = {}, []
    for c in CODECS:
        if not os.path.exists(f'{OUT}/prior_{c}.json'):
            print('no entropy model for', c, '- skipped', flush=True)
            continue
        toks = load_tokens(c, 'test-clean')
        info = json.load(open(f'{OUT}/prior_{c}.json'))
        model = VoicePrior(**info['shape'])
        model.load_state_dict(torch.load(f'{OUT}/prior_{c}.pt', map_location='cpu'))
        model = model.float().to(DEV).eval()
        for b in ((4, 8, 16) if c == 'mimi16' else (1,)):
            raw = rate_of(c) * b * math.log2(info['shape']['k']) / 1000
            size = sum(coded_bytes(model, info['temperature'], toks[n], b) for n in names)
            key = f'mimi{b}' if c == 'mimi16' else c
            rows[key] = dict(raw_kbps=round(raw, 4), coded_kbps=round(size * 8 / seconds / 1000, 4), coded_bytes=size)
            systems.append((key, c, b, False))
            if os.path.exists(f'{OUT}/tuned_{c}.pt'):
                rows[key + '+upgrade'] = dict(rows[key])
                systems.append((key + '+upgrade', c, b, True))
            print(key, rows[key], flush=True)
        cpu = model.cpu().double()
        few = sorted(names, key=lambda n: len(toks[n]))[:2 if SMOKE else 10]
        ok = [round_trip(cpu, info['temperature'], toks[n]) for n in few]
        rows[key]['exact_round_trips'] = f'{sum(ok)} of {len(ok)}'
        print(c, 'decoded from the bytes alone, exact:', rows[key]['exact_round_trips'], flush=True)
    try:
        mos = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True).to(DEV).eval()
    except Exception as e:
        mos = None
        print('UTMOS not available:', repr(e), flush=True)
    os.makedirs(f'{OUT}/samples', exist_ok=True)
    with mp.get_context('spawn').Pool(max(2, os.cpu_count() or 2), visqol_init) as pool:
        for key, c, b, tuned in [('original', None, 0, False)] + systems:
            if c is None:
                deg = {n: ref[n] for n in names}
                rows[key] = {}
            elif c == 'mimi16':
                m = load_mimi()
                toks = load_tokens(c, 'test-clean')
                with torch.no_grad():
                    deg = {n: fit(to16(m.decode(torch.from_numpy(toks[n][:, :b].T.astype(np.int64))[None].to(DEV)).audio_values[0, 0].cpu().numpy()), len(ref[n])) for n in names}
            else:
                m = load_focal(c)
                if tuned:
                    sd = {k: v.float() if v.is_floating_point() else v for k, v in torch.load(f'{OUT}/tuned_{c}.pt', map_location='cpu').items()}
                    assert not m.load_state_dict(sd, strict=False).unexpected_keys
                toks = load_tokens(c, 'test-clean')
                deg = {n: decode_focal(m, toks[n], len(ref[n])) for n in names}
            for n in names[:5]:
                sf.write(f'{OUT}/samples/{n}__{key}.wav', deg[n], 16000)
            q = pool.map(quality, [(ref[n], deg[n]) for n in names], chunksize=4)
            good = [r for r in q if 'error' not in r]
            for r in q:
                if 'error' in r:
                    print(key, r['error'], flush=True)
                    break
            rows[key].update({('visqol_' + k if k != 'stoi' else k): round(float(np.mean([r[k] for r in good])), 4) for k in ('lattice', 'polynomial', 'stoi')})
            rows[key]['clips_scored'] = len(good)
            if mos is not None:
                with torch.no_grad():
                    u = [float(mos(torch.from_numpy(deg[n])[None].to(DEV), 16000)[0]) for n in names]
                rows[key]['utmos'] = round(float(np.mean(u)), 4)
            print(key, rows[key], flush=True)
            json.dump(dict(test='LibriTTS test-clean, 16 kHz', clips=len(names), minutes=round(seconds / 60, 1), smoke=SMOKE,
                           note='coded_kbps is real arithmetic-coded bytes with a 2-byte header per clip; clips picked by a hash of their name',
                           published=PUBLISHED, measured=rows), open(f'{OUT}/voice_test_clean.json', 'w'), indent=1)


if __name__ == '__main__':
    torch.manual_seed(0)
    cmd = sys.argv[1]
    if cmd == 'tok':
        tokenise(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == 'prior':
        train_prior(sys.argv[2])
    elif cmd == 'tune':
        tune(sys.argv[2])
    else:
        score()
    print('finished', *sys.argv[1:], flush=True)
