# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Second stage of the face drawer: it learns from real camera frames, and from a few bytes of detail per picture.

The first stage (fastface.py) copied LivePortrait's pictures. Here the target is the camera itself. The 69 motion numbers
cannot say how the teeth, creases or light look, so a small network at the sender writes that down in 0, 2, 4 or 6 bytes
per picture, and the drawer reads them. With 0 bytes the drawer still works: that is what happens when they are lost.

Two sizes: "detail" goes on from the first stage; "light" is a third of the size, starts from nothing, and draws a picture
in about 60 instead of 100 ms on a laptop's built-in graphics (WebGPU, Intel Iris Xe).

  python realface.py prepare <detail|light> [minutes]     python realface.py train <detail|light> [hours]
  python realface.py test <detail|light>
"""
import copy
import glob
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import fastface as ff
from fastface import DEV, LIP, OUT, RANK, S, SMOKE, WORLD, Res, say, to_img

JOB = sys.argv[2] if len(sys.argv) > 2 else 'detail'
SIZE = ((12, 24, 64), 32) if JOB == 'light' else ((24, 48, 96), 64)  # channels of the photo's features, of the movement
DATA = os.environ.get('DATA', '/tmp/data')  # pictures stay off the notebook's output
FIRST = os.environ.get('FIRST', '')  # weights of the first stage
HOURS = float(os.environ.get('TOTAL_H', 8.0))
LEVELS = (8, 8, 8, 8, 16)  # 3+3+3+3+4 = 16 bits: one group is two bytes
GROUPS = 3
BROKEN = 25  # so many broken steps in a row mean that the network is broken, not the batch
os.makedirs(DATA, exist_ok=True)


# ---- examples --------------------------------------------------------------------------------------------------------
def make(names, clips, crop, T, rng, state):
    """Pairs of real frames of one clip. Test clips also get LivePortrait's picture, to compare with."""
    J, rows, KS, KD, V = ff.Jpegs(), [], [], [], []
    n_real = 3 if SMOKE else 9
    for n in names:
        fr = ff.frames_of(clips.path(n))
        box = crop.box(fr) if len(fr) >= 40 else None
        if box is None:
            continue
        sp = ff.split_of(n)
        big = [ff.cut(fr[i], box, S) for i in rng.choice(len(fr), n_real + 1, replace=False)]
        v, kp = T.read([cv2.resize(b, (256, 256), interpolation=cv2.INTER_AREA) for b in big])
        at = [J.add(b, 93) for b in big]
        for s in ([0] if sp else [0, 1]):  # in training two frames take the part of the key photo
            ks = ff.keypoints(v[s:s + 1], kp[s])[0]
            to = [i for i in range(len(big)) if i != s]
            kd = T.stitch(ks, ff.keypoints(v[to], kp[s]))
            drawn = [-1] * len(to)
            if sp == 2:
                drawn = [J.add(p) for p in T.draw(cv2.resize(big[s], (256, 256), interpolation=cv2.INTER_AREA), ks, kd)]
            for i, k, t in zip(to, kd, drawn):
                rows.append((at[s], at[i], t, sp))
                KS.append(ks)
                KD.append(k)
                V.append(v[i])
            if not sp and state:  # another person's movement: no real picture exists, the first stage shows the way
                o = state[rng.integers(len(state))]
                d = v[s:s + 1] + o[rng.integers(1, len(o), 1)] - o[0]
                d[:, 5] = v[s, 5]
                rows.append((at[s], -1, -1, sp))
                KS.append(ks)
                KD.append(T.stitch(ks, ff.keypoints(d, kp[s]))[0])
                V.append(d[0])
        state.append(v)
        del state[:-200]
    return dict(J.arrays(), rows=np.array(rows, np.int64), ks=np.array(KS), kd=np.array(KD), v=np.array(V)) if rows else None


def prepare(minutes):
    t0, per, done, size = time.time(), 3 if SMOKE else 20, 0, 0
    limit = float(os.environ.get('MAX_GB', 9)) * 2**30 / WORLD
    clips, crop, T, rng, state = ff.Clips(), ff.Crop(), ff.Teacher(True), np.random.default_rng(2000 + RANK), []
    for k in range(RANK, math.ceil(len(clips.names) / per), WORLD):
        if time.time() - t0 > minutes * 60 or size > limit:
            break
        r = make(clips.names[k * per:(k + 1) * per], clips, crop, T, rng, state)
        if r:
            f = f'{DATA}/detail_{k:05d}.npz'
            np.savez(f + '.part.npz', **r)
            os.replace(f + '.part.npz', f)
            done, size = done + len(r['rows']), size + os.path.getsize(f)
        if k < 6 or (k // WORLD) % 20 == 0:
            say(f'worker {RANK}: {done} pairs, {size / 2**30:.2f} GB, {(time.time() - t0) / 60:.0f} of {minutes:.0f} min')
    if os.path.exists(clips.tmp):
        os.remove(clips.tmp)
    say(f'worker {RANK}: finished with {done} pairs from {len(clips.names)} clips, {size / 2**30:.2f} GB, {(time.time() - t0) / 60:.1f} min')


def load(split):
    """Training: each GPU holds its own half of the files. Checking and testing: every file, only the wanted rows."""
    files = sorted(glob.glob(f'{DATA}/detail_[0-9]*.npz'))
    files = [f for f in files if not f.endswith('.part.npz')]
    if split == 0 and len(files) >= 2 * WORLD:
        files = files[RANK::WORLD]
    pics, out = [], dict(rows=[], ks=[], kd=[], v=[])
    for p in files:
        with np.load(p) as z:
            rows, jpg, end = z['rows'], z['jpg'], z['end']
            want = rows[:, 3] == split
            if not want.any():
                continue
            new = {-1: -1}
            for i in np.unique(rows[want, :3]):
                if i >= 0:
                    new[int(i)] = len(pics)
                    pics.append(jpg[end[i - 1] if i else 0:end[i]].copy())
            out['rows'].append(np.array([[new[int(j)] for j in r[:3]] for r in rows[want]]))
            for k in ('ks', 'kd', 'v'):
                out[k].append(z[k][want])
    assert pics, f'no examples for part {split}'
    d = {k: np.concatenate(x) for k, x in out.items()}
    d['pic'] = lambda i: ff.unpack(pics[i])
    return d


# ---- the networks ----------------------------------------------------------------------------------------------------
def face_square(k):
    """Centre and half-size (n,2),(n,1) of a square around the key points: the detail code moves with the face."""
    lo, hi = k[:, :, :2].amin(1), k[:, :, :2].amax(1)
    return (lo + hi) / 2, ((hi - lo).amax(1, keepdim=True) / 2 * 1.15).clamp(min=0.1)


class DetailWriter(nn.Module):
    """Sender: the camera's face and the key photo's face, both 128x128, plus the movement -> three groups of 16 bits."""

    def __init__(self, c=32):
        super().__init__()
        self.register_buffer('g', ff.grid(128), persistent=False)
        self.register_buffer('top', torch.tensor(LEVELS * GROUPS, dtype=torch.float32) - 1, persistent=False)
        d = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), Res(b), nn.ReLU())
        self.f = nn.Sequential(d(6, c), d(c, 2 * c), d(2 * c, 3 * c), d(3 * c, 4 * c))  # 8x8
        self.h = nn.Sequential(nn.Linear(4 * c * 64 + 126, 256), nn.ReLU(), nn.Linear(256, len(LEVELS) * GROUPS),
                               nn.BatchNorm1d(len(LEVELS) * GROUPS, momentum=0.1))  # keeps the numbers spread out: otherwise every picture gets the same code

    def look(self, img, k):
        c, r = face_square(k)
        return F.grid_sample(img, self.g * r[:, None, None] + c[:, None, None], padding_mode='border', align_corners=True)

    def raw(self, camera, photo, ks, kd):
        x = self.f(torch.cat([self.look(camera, kd), self.look(photo, ks)], 1) * 2 - 1).flatten(1)
        return (torch.tanh(self.h(torch.cat([x, kd.flatten(1), (kd - ks).flatten(1) * 5], 1)).float()) + 1) / 2 * self.top

    def forward(self, *a):
        return torch.round(self.raw(*a))  # whole numbers from 0 to level-1: exactly what is sent

    def train_code(self, *a):
        z = self.raw(*a)
        return z + (torch.round(z) - z).detach()  # the same numbers; the gradient passes through the rounding


class DetailDrawer(ff.FaceDrawer):
    """The first stage's drawer with one more input. New layers start at zero, so it starts as the old drawer."""

    def __init__(self, c=(24, 48, 96), m=64, w=16):
        super().__init__(c, m)
        self.register_buffer('top', torch.tensor(LEVELS * GROUPS, dtype=torch.float32) - 1, persistent=False)
        n = len(LEVELS) * GROUPS + GROUPS
        self.w = w
        self.say = nn.Sequential(nn.Linear(n, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.tone, self.map = nn.Linear(256, 2 * c[2]), nn.Linear(256, w * 64)
        self.sharp = nn.Sequential(nn.ConvTranspose2d(w, 2 * w, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(2 * w, 2 * w, 4, 2, 1), nn.ReLU())
        self.put, self.put2 = nn.Conv2d(2 * w, c[2], 1), nn.Conv2d(2 * w, c[1], 1)
        for l in (self.tone, self.put, self.put2):
            nn.init.zeros_(l.weight)
            nn.init.zeros_(l.bias)

    def forward(self, img, f1, f2, f3, ks, kd, code, have):
        n = ks.shape[0]
        # Same steps as the first stage up to the shared features.
        g = self.g64.expand(n, -1, -1, -1)
        heat = lambda k: torch.exp(-((g[:, None] - k[:, :, None, None, :2]) ** 2).sum(-1) / 0.02)
        move = (ks - kd)[:, :, None, None, :2] + g[:, None]
        flows = torch.cat([g[:, None], move], 1)
        small = F.interpolate(img, size=(64, 64), mode='bilinear', align_corners=False)
        bent = F.grid_sample(small, flows.reshape(n, 22 * 64, 64, 2), padding_mode='border', align_corners=True).reshape(n, 3, 22, 64, 64)
        h = self.mi(torch.cat([heat(kd) - heat(ks), bent.reshape(n, 66, 64, 64) - 0.5, self.red(f3)], 1))
        h = self.mu(self.md(h)) + h
        w = torch.softmax(self.mask(h), 1)
        flow = (w[..., None] * flows).sum(1) + 0.1 * self.fine(h).permute(0, 2, 3, 1)
        keep = torch.sigmoid(self.keep(h) + 2)
        fl = flow.permute(0, 3, 1, 2)
        at = lambda x, s: F.interpolate(x, size=(s, s), mode='bilinear', align_corners=True)
        warp = lambda x, s: F.grid_sample(x, at(fl, s).permute(0, 2, 3, 1), padding_mode='border', align_corners=True)
        x = self.join(torch.cat([F.grid_sample(f3, flow, padding_mode='border', align_corners=True) * keep[:, :1], h], 1))
        # The detail code: missing groups are zero and marked as missing.
        on = have[:, :, None].expand(-1, -1, len(LEVELS)).reshape(n, -1)
        q = self.say(torch.cat([(code / self.top * 2 - 1) * on, have], 1))
        c, r = face_square(kd)
        spot = (g - c[:, None, None]) / r[:, None, None]
        near = torch.exp(-(spot ** 2).sum(-1) ** 2 / 2)[:, None]  # fades out beyond the face
        d = F.grid_sample(self.sharp(self.map(q).reshape(n, self.w, 8, 8)), spot, padding_mode='border', align_corners=True) * near
        a, b = (self.vec(torch.cat([kd.reshape(n, 63), (kd - ks).reshape(n, 63) * 5], 1)) + self.tone(q))[:, :, None, None].chunk(2, 1)
        x = x * (1 + a) + b + self.put(d)
        for l in self.body:
            x = l(x)
        x = self.r1(self.j1(torch.cat([self.u1(x), warp(f2, 128) * at(keep[:, 1:2], 128)], 1)) + at(self.put2(d), 128))
        x = self.r2(self.j2(torch.cat([self.u2(x), warp(f1, 256) * at(keep[:, 2:3], 256)], 1)))
        photo = warp(img, 512)
        o = self.out(F.relu(torch.cat([self.u3(x), photo], 1)))
        m = torch.sigmoid(o[:, 3:] + 3)
        return photo * m + torch.sigmoid(o[:, :3]) * (1 - m)


class Detail(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc, self.dec, self.wr = ff.PhotoEncoder(SIZE[0]), DetailDrawer(*SIZE), DetailWriter()

    def forward(self, a, real, ks, kd, have):
        return self.dec(a, *self.enc(a), ks, kd, self.wr.train_code(real, a, ks, kd), have)

    @torch.no_grad()
    def draw(self, a, real, ks, kd, groups, code=None):
        have = (torch.arange(GROUPS, device=a.device)[None] < groups).float().expand(len(a), -1)
        code = self.wr(real, a, ks, kd) if code is None else code
        return self.dec(a, *self.enc(a), ks, kd, code, have).clamp(0, 1)


def first_stage():
    assert os.path.exists(FIRST), 'the weights of the first stage are missing'
    G = ff.Face()
    G.load_state_dict(torch.load(FIRST, map_location='cpu', weights_only=True))
    return G.to(DEV).eval().requires_grad_(False)


# ---- training --------------------------------------------------------------------------------------------------------
def train(session_h):
    if WORLD > 1:
        torch.distributed.init_process_group('nccl' if DEV == 'cuda' else 'gloo')
        if DEV == 'cuda':
            torch.cuda.set_device(RANK)
    d, val = load(0), load(1) if RANK == 0 else None
    real_rows, other = np.where(d['rows'][:, 1] >= 0)[0], np.where(d['rows'][:, 1] < 0)[0]
    say(f'GPU {RANK}: {len(real_rows)} real pairs, {len(other)} with another person\'s movement')
    torch.manual_seed(0)
    old = first_stage()
    N, D, vgg = Detail().to(DEV), ff.Critic().to(DEV), ff.Vgg().to(DEV)
    if JOB == 'detail':
        gone = N.load_state_dict(old.state_dict(), strict=False)
        assert not gone.unexpected_keys and all(k.startswith(('wr.', 'dec.say', 'dec.tone', 'dec.map', 'dec.sharp', 'dec.put')) for k in gone.missing_keys)
        new = [p for k, p in N.named_parameters() if k in gone.missing_keys]
    else:
        new = list(N.parameters())
    ids = {id(p) for p in new}
    groups = [([p for p in N.parameters() if id(p) not in ids], 1.5e-4), (new, 4e-4)]
    og = torch.optim.AdamW([dict(params=p, base=b) for p, b in groups if p], 1e-4, betas=(0.5, 0.99), weight_decay=1e-4)
    od = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.99))
    ff.TOTAL_H[JOB] = HOURS
    ema, it, before, ck = ff.Ema(N), 0, 0.0, ff.checkpoint(JOB)
    if ck:
        c = torch.load(ck, map_location=DEV, weights_only=True)
        N.load_state_dict(c['net'])
        D.load_state_dict(c['critic'])
        og.load_state_dict(c['og'])
        od.load_state_dict(c['od'])
        ema.s, it, before = c['ema'], c['it'], c['hours']
        say(f'going on from step {it}, {before:.2f} h')
    ddp = (lambda n: nn.parallel.DistributedDataParallel(n, device_ids=[RANK] if DEV == 'cuda' else None, broadcast_buffers=False)) if WORLD > 1 else (lambda n: n)
    g, dd, clock = ddp(N), ddp(D), ff.Clock(JOB, session_h, before)
    sc, sd = torch.amp.GradScaler(DEV, enabled=DEV == 'cuda'), torch.amp.GradScaler(DEV, enabled=DEV == 'cuda')
    bs = 2 if SMOKE else 8
    n_old = 1 if len(other) else 0  # one in eight keeps what the first stage knew about large, foreign movement

    def batch(rng):
        i = np.concatenate([rng.choice(real_rows, bs - n_old), rng.choice(other, n_old)]) if n_old else rng.choice(real_rows, bs)
        r = d['rows'][i]
        a = np.stack([d['pic'](k) for k in r[:, 0]])
        b = np.stack([d['pic'](k if k >= 0 else s) for s, k in zip(r[:, 0], r[:, 1])])
        light = rng.uniform(0.8, 1.15, (bs, 1)) * rng.uniform(0.95, 1.05, (bs, 3))
        have = (np.arange(GROUPS)[None] < rng.integers(0, GROUPS + 1, (bs, 1))).astype(np.float32)
        if n_old:
            have[-1] = 0
        return a, b, d['ks'][i], d['kd'][i], light.astype(np.float32), rng.integers(-40, 41, (bs, 2)), have

    def pieces(xs, kd, jit):
        c = ((kd[:, LIP, :2].mean(1) + 1) * 256).long() + jit
        c[::3, 1] -= 90  # one third eyes, two thirds mouth
        c = c.clamp(128, S - 128)
        return [torch.stack([x[k, :, c[k, 1] - 128:c[k, 1] + 128, c[k, 0] - 128:c[k, 0] + 128] for k in range(len(x))]) for x in xs]

    t_save = t_log = time.time()
    step0, warm = it, 0.3 if JOB == 'light' else 0.12
    amp = lambda: torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda')
    keep = lambda: (it, *(copy.deepcopy(x.state_dict()) for x in (N, D, og, od)), copy.deepcopy(ema.s))
    good, bad, back = keep(), 0, 0
    if RANK == 0 and not ck:
        check(ema.s, val, 'at the start')
    for a, b, ks, kd, light, jit, have in ff.feed(batch):
        if clock.over() or (SMOKE and it - step0 >= 6):
            break
        a, b = ((to_img(x) * light[:, :, None, None]).clamp(0, 1) for x in (a, b))
        for q in og.param_groups:
            q['lr'] = clock.lr(q['base'], it)
        od.param_groups[0]['lr'] = clock.lr(2e-4, it)
        # The light one begins by copying the first stage in half of the pictures: that shows it the movement fastest.
        k = bs // 2 if JOB == 'light' and clock.part < 0.3 else n_old
        if k:
            b, have = b.clone(), have.clone()
            have[-k:] = 0
            with torch.no_grad(), amp():
                b[-k:] = old(a[-k:], ks[-k:], kd[-k:]).float().clamp(0, 1)
        # The light one starts from nothing: in 16 bits its numbers grew too large after 1,800 steps and the run was lost.
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda' and JOB != 'light'):
            y = g(a, b, ks, kd, have)
        y = y.float()
        with amp():
            pa, pb = pieces([y, b], kd, jit)
            half = lambda x: F.interpolate(x, size=(256, 256), mode='area')
            pix, look = F.l1_loss(y, b) + F.l1_loss(pa, pb), vgg(half(y), half(b)) + 1.5 * vgg(pa, pb)
            loss = 3 * pix + look
            on = clock.part > warm or SMOKE
            if on:
                D.requires_grad_(False)
                s, fa = D(pa)
                with torch.no_grad():
                    _, fb = D(pb)
                loss = loss + 0.06 * -s.mean() + 0.8 * sum(F.l1_loss(p, q) for p, q in zip(fa, fb))
                D.requires_grad_(True)
        og.zero_grad(set_to_none=True)
        sc.scale(loss).backward()
        sc.unscale_(og)
        # The gradients are the same on both GPUs here, so both take the same decision.
        ok = bool(torch.isfinite(nn.utils.clip_grad_norm_(N.parameters(), 5.0)))
        if ok:
            sc.step(og)
        sc.update()
        if sc.is_enabled() and sc.get_scale() < 1:
            sc.update(1.0)  # at zero the scaler no longer notices broken gradients
        bad = 0 if ok else bad + 1
        if bad >= BROKEN:  # not a single unlucky batch: go back to the last healthy state, with smaller steps
            back += 1
            assert back <= 4, 'the training broke five times'
            say(f'step {it}: broken numbers, back to step {good[0]}')
            for x, y0 in zip((N, D, og, od), good[1:5]):
                x.load_state_dict(copy.deepcopy(y0))
            ema.s, bad = copy.deepcopy(good[5]), 0
            for q in og.param_groups:
                q['base'] *= 0.6
            sc = torch.amp.GradScaler(DEV, init_scale=1024.0, enabled=DEV == 'cuda')
            continue
        if not ok:
            continue
        if on:
            with amp():
                s, _ = dd(torch.cat([pa.detach(), pb]))
                f, r = s.chunk(2)
                ld = F.relu(1 + f).mean() + F.relu(1 - r).mean()
            od.zero_grad(set_to_none=True)
            sd.scale(ld).backward()
            sd.step(od)
            sd.update()
        ema.update(N, it)
        it += 1
        if it % 500 == 0 and all(torch.isfinite(p).all() for p in N.state_dict().values()):
            good = keep()
        if RANK == 0 and (it % 200 == 0 or it - step0 in (1, 5)):
            say(f'step {it}  pixels {pix.item():.4f}  look {look.item():.3f}  {clock.hours:.2f} of {clock.total:.1f} h  {(time.time() - t_log) / (it - step0):.2f} s/step')
        if RANK == 0 and (time.time() - t_save > 1500 or it - step0 == 1500):
            t_save = time.time()
            ff.save(JOB, net=N.state_dict(), critic=D.state_dict(), og=og.state_dict(), od=od.state_dict(), ema=ema.s, it=it, hours=clock.hours)
            check(ema.s, val, f'{clock.hours:.2f} h')
    if RANK == 0:
        ff.save(JOB, net=N.state_dict(), critic=D.state_dict(), og=og.state_dict(), od=od.state_dict(), ema=ema.s, it=it, hours=clock.hours)
        check(ema.s, val, f'{clock.hours:.2f} h')
        say(f'stopped at step {it}, {clock.hours:.2f} of {clock.total:.1f} h.', 'FINISHED' if clock.part >= 0.995 else 'NOT FINISHED')
    if WORLD > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def mouth(x, kd):
    c = ((kd[0, LIP, :2].mean(0) + 1) * 256).long().clamp(64, S - 64).tolist()
    return x[:, :, c[1] - 64:c[1] + 64, c[0] - 64:c[0] + 64]


def one(d, i):
    put = lambda k: to_img(torch.from_numpy(d['pic'](k))[None].to(DEV))
    return put(d['rows'][i, 0]), put(d['rows'][i, 1]), *(torch.from_numpy(d[n][i:i + 1]).to(DEV) for n in ('ks', 'kd'))


@torch.no_grad()
def check(weights, d, when):
    """On people it has not seen: distance to the camera with 0, 2, 4 and 6 bytes, and the first stage's."""
    global _LP, _OLD
    if '_LP' not in globals():
        import lpips
        _LP, _OLD = lpips.LPIPS(net='alex', verbose=False).to(DEV), first_stage()
    N = Detail().to(DEV).eval()
    N.load_state_dict(weights)
    idx = np.linspace(0, len(d['rows']) - 1, min(3 if SMOKE else 100, len(d['rows']))).astype(int)
    e = []
    for i in idx:
        a, r, ks, kd = one(d, i)
        ys = [_OLD(a, ks, kd).clamp(0, 1)] + [N.draw(a, r, ks, kd, k) for k in range(GROUPS + 1)]
        e.append([[_LP(y * 2 - 1, r * 2 - 1).item(), F.l1_loss(mouth(y, kd), mouth(r, kd)).item()] for y in ys])
    e = np.mean(e, 0)
    say(f'CHECK {when} | picture: first stage {e[0, 0]:.4f}, now ' + ' / '.join(f'{x:.4f}' for x in e[1:, 0]) +
        f' | mouth: first stage {e[0, 1]:.4f}, now ' + ' / '.join(f'{x:.4f}' for x in e[1:, 1]) + '  (0 / 2 / 4 / 6 bytes, lower is better)')


# ---- the final test --------------------------------------------------------------------------------------------------
@torch.no_grad()
def test():
    import lpips
    d = load(2)
    idx = np.linspace(0, len(d['rows']) - 1, min(4 if SMOKE else 600, len(d['rows']))).astype(int)
    c = torch.load(ff.checkpoint(JOB), map_location='cpu', weights_only=True)
    N, old = Detail(), first_stage()
    N.load_state_dict(c['ema'])
    torch.save(c['ema'], f'{OUT}/{JOB}_fast.pt')
    N.to(DEV).eval()
    lp, T = lpips.LPIPS(net='alex', verbose=False).to(DEV), ff.Teacher(False)
    names = ['still_photo', 'livePortrait', 'first_stage'] + [f'new_{2 * k}_bytes' for k in range(GROUPS + 1)] + ['new_6_bytes_of_another_picture']
    E, read, used = {n: [] for n in names}, {n: [] for n in names[1:-1]}, []
    codes = [N.wr(*(lambda a, r, ks, kd: (r, a, ks, kd))(*one(d, i))) for i in idx]
    strip = []
    for j, i in enumerate(idx):
        a, r, ks, kd = one(d, i)
        lpic = to_img(torch.from_numpy(d['pic'](d['rows'][i, 2]))[None].to(DEV))
        ys = [a, lpic, old(a, ks, kd).clamp(0, 1)] + [N.draw(a, r, ks, kd, k) for k in range(GROUPS + 1)]
        ys.append(N.draw(a, r, ks, kd, GROUPS, codes[(j + len(idx) // 2) % len(idx)]))
        used.append(codes[j][0].cpu().numpy())
        for n, y in zip(names, ys):
            m, q = mouth(y, kd), mouth(r, kd)
            E[n].append((lp(y * 2 - 1, r * 2 - 1).item(), 10 * math.log10(1 / max(1e-9, F.mse_loss(y, r).item())),
                         lp(m * 2 - 1, q * 2 - 1).item(), 10 * math.log10(1 / max(1e-9, F.mse_loss(m, q).item()))))
            if n in read:
                read[n].append(cv2.resize((y[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), (256, 256), interpolation=cv2.INTER_AREA))
        if j % max(1, len(idx) // 6) == 0 and len(strip) < 6:
            strip.append(np.concatenate([(x[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8) for x in (a, r, lpic, ys[2], ys[3], ys[4], ys[6])], 1))
    cv2.imwrite(f'{OUT}/{JOB}_test_examples.jpg', cv2.cvtColor(np.concatenate(strip), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    out = {n: dict(zip(('lpips', 'psnr', 'mouth_lpips', 'mouth_psnr'), (round(float(x), 4) for x in np.mean(e, 0)))) for n, e in E.items()}
    # In how many pictures is each one closer to the camera than LivePortrait, and than the first stage?
    A = {n: np.array(e)[:, 0] for n, e in E.items()}
    for n in names[3:]:
        out[n].update(closer_than_livePortrait=round(float((A[n] < A['livePortrait']).mean()), 3), closer_than_first_stage=round(float((A[n] < A['first_stage']).mean()), 3))
    want = d['v'][idx]
    for n, im in read.items():
        v, _ = T.read(im)
        cc = [np.corrcoef(v[:, 6 + e], want[:, 6 + e])[0, 1] for e in ff.LIPS if want[:, 6 + e].std() > 1e-3]
        out[n].update(head_angle_error_deg=round(float(np.abs(v[:, :3] - want[:, :3]).mean()), 2), lip_correlation=round(float(np.nanmean(cc)), 3))
    used = np.array(used)
    ent = lambda x: float(-(np.bincount(x.astype(int)) / len(x) * np.log2(np.maximum(1e-12, np.bincount(x.astype(int)) / len(x)))).sum())
    out['bits_used_of_16_per_group'] = [round(sum(ent(used[:, k]) for k in range(g * len(LEVELS), (g + 1) * len(LEVELS))), 2) for g in range(GROUPS)]
    N.cpu()
    a, k, code, have = torch.rand(1, 3, S, S), torch.rand(1, 21, 3) - 0.5, torch.full((1, len(LEVELS) * GROUPS), 3.0), torch.ones(1, GROUPS)
    f = N.enc(a)
    out['photo_encoder_MB'] = ff.export(N.enc, (a,), f'{OUT}/{JOB}_photo.onnx', ['photo'], ['f1', 'f2', 'f3'])
    out['drawer_MB'] = ff.export(N.dec, (a, *f, k, k + 0.02, code, have), f'{OUT}/{JOB}_draw.onnx', ['photo', 'f1', 'f2', 'f3', 'ks', 'kd', 'code', 'have'], ['frame'])
    out['writer_MB'] = ff.export(N.wr, (a, a.flip(3), k, k + 0.02), f'{OUT}/{JOB}_write.onnx', ['camera', 'photo', 'ks', 'kd'], ['code'])
    out['parameters_M'] = {k: round(sum(p.numel() for p in getattr(N, k).parameters()) / 1e6, 2) for k in ('enc', 'dec', 'wr')}
    out.update(test_pictures=len(idx), test_videos_never_trained_on=True, hours=round(c['hours'], 2), steps=c['it'])
    json.dump(out, open(f'{OUT}/{JOB}_results.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    what, n = sys.argv[1], float(sys.argv[3]) if len(sys.argv) > 3 else 0
    prepare(n or 60) if what == 'prepare' else train(n or 8) if what == 'train' else test()
