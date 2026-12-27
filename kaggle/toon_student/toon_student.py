# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Fast cartoon: a small network that copies SD-Turbo's film-style cartoon in one pass (knowledge distillation).

SD-Turbo needs ~9 s per picture on a laptop CPU, so it can only make the key picture. A small U-Net trained to
reproduce its output can restyle every frame at the receiver: the photoreal frame the codec already draws (with the
caller's real mouth, teeth and eyes from the learned samples) becomes a cartoon frame with the same expression.

  pairs : public faces (FFHQ 256 px, CC BY-NC-SA 4.0) -> SD-Turbo img2img cartoon (fixed prompt and seed)
  train : U-Net student, L1 + LPIPS to the teacher, inputs degraded like a webcam (noise, blur, JPEG, light)
  export: ONNX (opset 17), speed and quality on held-out faces

usage: python toon_student.py pairs <image_root> <out_dir> [N]
       python toon_student.py train <out_dir> [minutes]
"""
import glob
import io
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter

STYLE = ('pixar 3d cartoon character, disney animated movie still, cute stylized cartoon face, big round expressive '
         'eyes, small nose, smooth soft clay skin, stylized glossy hair, soft studio lighting, render, high detail')
S = 256


def images(root):
    out = []
    for ext in ('png', 'jpg', 'jpeg', 'webp'):
        out += glob.glob(os.path.join(root, '**', f'*.{ext}'), recursive=True)
    return sorted(out)


# ---- 1. teacher pairs ------------------------------------------------------------------------------------------
@torch.no_grad()
def pairs(root, out, n=10000, bs=8):
    from diffusers import AutoencoderTiny, AutoPipelineForImage2Image
    files = images(root)
    random.Random(0).shuffle(files)
    files = files[:n]
    print(len(files), 'faces', flush=True)
    pipe = AutoPipelineForImage2Image.from_pretrained('stabilityai/sd-turbo', variant='fp16', torch_dtype=torch.float16)
    pipe.vae = AutoencoderTiny.from_pretrained('madebyollin/taesd', torch_dtype=torch.float16)
    pipe = pipe.to('cuda')
    pipe.set_progress_bar_config(disable=True)
    os.makedirs(out, exist_ok=True)
    X = np.zeros((len(files), S, S, 3), np.uint8)
    Y = np.zeros((len(files), S, S, 3), np.uint8)
    t0 = time.time()
    for s in range(0, len(files), bs):
        imgs = [Image.open(f).convert('RGB').resize((512, 512), Image.LANCZOS) for f in files[s:s + bs]]
        res = pipe(prompt=[STYLE] * len(imgs), image=imgs, strength=0.62, num_inference_steps=2, guidance_scale=0.0,
                   generator=[torch.Generator('cuda').manual_seed(1) for _ in imgs]).images
        for k, (a, b) in enumerate(zip(imgs, res)):
            X[s + k] = np.array(a.resize((S, S), Image.LANCZOS))
            Y[s + k] = np.array(b.resize((S, S), Image.LANCZOS))
        if s % (bs * 100) == 0:
            print(f'{s + len(imgs)}/{len(files)} pairs, {(time.time() - t0) / (s + len(imgs)):.3f} s each', flush=True)
    np.savez(os.path.join(out, 'pairs.npz'), x=X, y=Y)
    grid = np.concatenate([np.concatenate([X[i], Y[i]], 1) for i in range(8)], 0)
    Image.fromarray(grid).save(os.path.join(out, 'teacher_examples.jpg'), quality=90)
    print('pairs done in', round(time.time() - t0), 's', flush=True)


# ---- 2. the student --------------------------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(a, b, 3, padding=1), nn.Conv2d(b, b, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(8, b), nn.GroupNorm(8, b)
        self.skip = nn.Conv2d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return F.silu(h + self.skip(x))


class Student(nn.Module):
    """A U-Net: 256x256 RGB in [0,1] -> 256x256 RGB. About 4.4 M parameters."""

    def __init__(self, ch=(32, 64, 128, 256)):
        super().__init__()
        self.inp = nn.Conv2d(3, ch[0], 3, padding=1)
        self.down = nn.ModuleList()
        c = ch[0]
        for k in ch:
            self.down.append(Block(c, k))
            c = k
        self.mid = nn.Sequential(Block(c, c), Block(c, c))
        self.up = nn.ModuleList()
        for k in reversed(ch[:-1]):
            self.up.append(Block(c + k, k))
            c = k
        self.out = nn.Conv2d(c, 3, 3, padding=1)

    def forward(self, x):
        h = self.inp(x * 2 - 1)
        skips = []
        for i, b in enumerate(self.down):
            h = b(h)
            if i < len(self.down) - 1:
                skips.append(h)
                h = F.avg_pool2d(h, 2)
        h = self.mid(h)
        for b in self.up:
            h = F.interpolate(h, scale_factor=2, mode='bilinear', align_corners=False)
            h = b(torch.cat([h, skips.pop()], 1))
        return torch.sigmoid(self.out(h) + torch.logit(x.clamp(0.02, 0.98)))  # learns the change from the input


def degrade(x):
    """Make clean faces look like webcam frames / codec output: light, colour cast, blur, noise, JPEG."""
    out = []
    for img in x:
        im = Image.fromarray(img)
        if random.random() < 0.5:
            im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.5)))
        a = np.asarray(im).astype(np.float32)
        a = a * random.uniform(0.6, 1.25) + random.uniform(-20, 20)
        a = a * np.random.uniform(0.85, 1.15, 3)
        if random.random() < 0.5:
            a = a + np.random.normal(0, random.uniform(2, 8), a.shape)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        if random.random() < 0.5:
            b = io.BytesIO()
            im.save(b, 'JPEG', quality=random.randint(30, 85))
            im = Image.open(b)
        out.append(np.asarray(im))
    return np.stack(out)


def train(out, minutes=110):
    import lpips
    d = np.load(os.path.join(out, 'pairs.npz'))
    X, Y = d['x'], d['y']
    n = len(X)
    test = np.arange(n - 300, n)
    trn = np.arange(n - 300)
    dev = 'cuda'
    net = Student().to(dev)
    print('student parameters', sum(p.numel() for p in net.parameters()) / 1e6, 'M', flush=True)
    lp = lpips.LPIPS(net='vgg', verbose=False).to(dev).eval()
    opt = torch.optim.AdamW(net.parameters(), 2e-4, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    t0 = time.time()
    it = 0
    T = lambda a: torch.tensor(a, device=dev).permute(0, 3, 1, 2).float() / 255
    while time.time() - t0 < minutes * 60:
        idx = np.random.choice(trn, 16)
        x, y = X[idx], Y[idx]
        if random.random() < 0.5:
            x, y = x[:, :, ::-1], y[:, :, ::-1]
        x = degrade(np.ascontiguousarray(x))
        xt, yt = T(x), T(np.ascontiguousarray(y))
        frac = (time.time() - t0) / (minutes * 60)
        for g in opt.param_groups:
            g['lr'] = 2e-4 * min(1, it / 500) * (0.5 * (1 + np.cos(np.pi * min(frac, 1))))
        with torch.autocast('cuda', dtype=torch.float16):
            p = net(xt)
            loss = F.l1_loss(p, yt) + 0.6 * lp(p * 2 - 1, yt * 2 - 1).mean()
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if it % 500 == 0:
            print(f'step {it}  loss {loss.item():.4f}  {(time.time() - t0) / 60:.1f} min', flush=True)
        it += 1
    net.eval()
    torch.save(net.state_dict(), os.path.join(out, 'toon_student.pt'))
    # held-out quality against the teacher, and against "no change"
    with torch.no_grad():
        l1, lpv, base = [], [], []
        for s in range(0, len(test), 30):
            xt, yt = T(X[test[s:s + 30]]), T(Y[test[s:s + 30]])
            p = net(xt)
            l1.append(F.l1_loss(p, yt).item())
            lpv.append(lp(p * 2 - 1, yt * 2 - 1).mean().item())
            base.append(lp(xt * 2 - 1, yt * 2 - 1).mean().item())
        xt = T(X[test[:8]])
        p = (net(xt).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
    grid = np.concatenate([np.concatenate([X[test[i]], p[i], Y[test[i]]], 1) for i in range(8)], 0)
    Image.fromarray(grid).save(os.path.join(out, 'student_vs_teacher.jpg'), quality=90)
    # ONNX for the browser and for Python
    net_cpu = Student()
    net_cpu.load_state_dict(net.state_dict())
    net_cpu.eval()
    torch.onnx.export(net_cpu, torch.rand(1, 3, S, S), os.path.join(out, 'toon_student.onnx'), opset_version=17,
                      input_names=['image'], output_names=['cartoon'], dynamic_axes={'image': {0: 'n'}, 'cartoon': {0: 'n'}})
    # speed on this GPU and on CPU
    with torch.no_grad():
        xt = torch.rand(1, 3, S, S, device=dev)
        for _ in range(5):
            net(xt)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(50):
            net(xt)
        torch.cuda.synchronize()
        gpu_ms = (time.time() - t) / 50 * 1000
        xc = torch.rand(1, 3, S, S)
        net_cpu(xc)
        t = time.time()
        for _ in range(5):
            net_cpu(xc)
        cpu_ms = (time.time() - t) / 5 * 1000
    res = {'steps': it, 'minutes': round((time.time() - t0) / 60, 1), 'train_pairs': int(len(trn)), 'test_pairs': int(len(test)),
           'params_M': round(sum(p.numel() for p in net.parameters()) / 1e6, 2),
           'test_l1_to_teacher': round(float(np.mean(l1)), 4), 'test_lpips_to_teacher': round(float(np.mean(lpv)), 4),
           'test_lpips_input_to_teacher': round(float(np.mean(base)), 4),
           'ms_per_frame_t4': round(gpu_ms, 2), 'ms_per_frame_kaggle_cpu': round(cpu_ms, 1)}
    json.dump(res, open(os.path.join(out, 'toon_student.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'pairs':
        pairs(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 10000)
    else:
        train(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 110)
