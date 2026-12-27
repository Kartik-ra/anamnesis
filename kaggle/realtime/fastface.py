# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Three small networks that make the realistic call fast enough for a laptop. Public talking-head clips only (HDTF).

  face    draws the frame: key photo + 21 key points -> 512x512 picture. Copies LivePortrait's generator (421 MB).
  motion  reads the camera: 256x256 face -> 69 motion numbers + 63 key-photo points. Copies its motion extractor (113 MB).
  voice   moves the face from the sound when motion does not arrive. Copies nothing: it learns from the clips themselves.

  python fastface.py prepare <job> [minutes]        make the training examples (one process per GPU)
  python fastface.py train   <job> [session hours]  train; goes on from a checkpoint if there is one
  python fastface.py test    <job>                  score on videos never used for training, export ONNX
"""
import glob
import hashlib
import io
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SMOKE = os.environ.get('SMOKE') == '1'
IN, OUT = os.environ.get('IN', '/kaggle/input'), os.environ.get('OUT', '/kaggle/working/out')
CLIPS, MODELS = os.environ.get('CLIPS', '/tmp/clips.zip'), os.environ.get('MODELS', '/tmp/models')
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
RANK, WORLD = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
TOTAL_H = {'face': 20.0, 'motion': 6.0, 'voice': 4.5}  # planned training time, over all sessions
LIP = [6, 12, 14, 17, 19, 20]  # LivePortrait's lip key points
S = 512
os.makedirs(OUT, exist_ok=True)


def say(*a):
    print(time.strftime('%H:%M'), *a, flush=True)


# ---- clips ---------------------------------------------------------------------------------------------------------
def video_of(name):
    """The source video: all clips of one video fall on the same side of the split."""
    return os.path.basename(name).rsplit('.', 1)[0].rsplit('_', 3)[0]


def split_of(name):
    h = int(hashlib.md5(video_of(name).encode()).hexdigest()[:8], 16) % 100
    return 2 if h >= 90 else 1 if h >= 85 else 0  # test, validation, training


class Clips:
    def __init__(self):
        self.zip = zipfile.ZipFile(CLIPS) if CLIPS.endswith('.zip') else None
        names = self.zip.namelist() if self.zip else glob.glob(CLIPS + '/*.mp4')
        names = [n for n in names if n.endswith('.mp4')]
        # A fixed shuffled order, so that stopping early still leaves a mix of all videos.
        self.names = sorted(names, key=lambda n: hashlib.sha1(os.path.basename(n).encode()).hexdigest())
        if SMOKE:  # a rehearsal: a few clips of each side of the split
            self.names = [n for s, k in ((0, 6), (1, 3), (2, 3)) for n in [m for m in self.names if split_of(m) == s][:k]]
        self.tmp = os.path.join(OUT, f'_clip{RANK}.mp4')

    def path(self, name):
        if not self.zip:
            return name
        with open(self.tmp, 'wb') as f:
            f.write(self.zip.read(name))
        return self.tmp


def frames_of(path):
    cap, out = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def sound_of(path):
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ff = 'ffmpeg'
    r = subprocess.run([ff, '-v', 'error', '-i', path, '-vn', '-ac', '1', '-ar', '16000', '-f', 's16le', '-'], capture_output=True)
    return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768


class Crop:
    """The codec's own face square: 2.4 times the face, moved up a little, fixed for the clip."""

    def __init__(self):
        self.det = cv2.FaceDetectorYN.create(os.path.join(MODELS, 'face_detection_yunet_2023mar.onnx'), '', (320, 320), 0.75)

    def box(self, frames):
        H, W = frames[0].shape[:2]
        k = 320 / max(H, W)
        found = []
        for f in frames[::8]:
            s = cv2.resize(f, None, fx=k, fy=k)
            self.det.setInputSize((s.shape[1], s.shape[0]))
            _, r = self.det.detect(cv2.cvtColor(s, cv2.COLOR_RGB2BGR))
            if r is not None and len(r):
                x, y, w, h = max(r[:, :4], key=lambda b: b[2] * b[3]) / k
                found.append((x + w / 2, y + h / 2, w))
        if len(found) < 3:
            return None
        cx, cy, w = np.median(np.array(found), axis=0)
        side = min(w * 2.4, W, H)
        return (cx, cy - 0.06 * side, side) if side >= 200 else None


def cut(frame, box, size):
    H, W = frame.shape[:2]
    cx, cy, side = box
    side = int(min(side, W, H))
    x, y = int(np.clip(cx - side / 2, 0, W - side)), int(np.clip(cy - side / 2, 0, H - side))
    c = frame[y:y + side, x:x + side]
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_CUBIC)


# ---- the teacher: LivePortrait (MIT) ---------------------------------------------------------------------------------
def rotation(deg):
    """(n,3) degrees -> (n,3,3), the same convention as genai/lp.py."""
    x, y, z = np.radians(np.asarray(deg, np.float64)).T
    o, i = np.zeros_like(x), np.ones_like(x)
    m = lambda *r: np.stack(r, -1).reshape(-1, 3, 3)
    rx = m(i, o, o, o, np.cos(x), -np.sin(x), o, np.sin(x), np.cos(x))
    ry = m(np.cos(y), o, np.sin(y), o, i, o, -np.sin(y), o, np.cos(y))
    rz = m(np.cos(z), -np.sin(z), o, np.sin(z), np.cos(z), o, o, o, i)
    return (rz @ ry @ rx).transpose(0, 2, 1).astype(np.float32)


def keypoints(v, kp):
    """Motion numbers (n,69) and the key photo's points (21,3) -> (n,21,3)."""
    k = (np.asarray(kp).reshape(21, 3) @ rotation(v[:, :3]) + v[:, 6:].reshape(-1, 21, 3)) * v[:, 5, None, None]
    k[:, :, :2] += v[:, None, 3:5]
    return k.astype(np.float32)


class Teacher:
    """PyTorch on a GPU (fast, fp16), ONNX Runtime otherwise. Both are the official weights."""

    def __init__(self, draw):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.log_severity_level = 3
        s = lambda n, p='CPUExecutionProvider': ort.InferenceSession(os.path.join(MODELS, n), o, providers=[p])
        self.stitcher = s('stitching.onnx')
        self.torch = DEV == 'cuda'
        if not self.torch:
            self.m = s('motion_extractor.onnx')
            if draw:
                self.a, self.w = s('appearance_feature_extractor.onnx'), s('warping_spade-std.onnx', ort.get_available_providers()[0])
            return
        import yaml
        lp = os.path.join(MODELS, 'LivePortrait')
        sys.path.insert(0, lp)
        from src.modules.appearance_feature_extractor import AppearanceFeatureExtractor
        from src.modules.motion_extractor import MotionExtractor
        from src.modules.spade_generator import SPADEDecoder
        from src.modules.warping_network import WarpingNetwork
        cfg = yaml.safe_load(open(lp + '/src/config/models.yaml'))['model_params']

        def load(cls, key, file):
            net = cls(**cfg[key])
            net.load_state_dict(torch.load(f'{MODELS}/liveportrait/base_models/{file}.pth', map_location='cpu'))
            return net.to(DEV).eval()
        self.m = load(MotionExtractor, 'motion_extractor_params', 'motion_extractor')
        if draw:
            self.a = load(AppearanceFeatureExtractor, 'appearance_feature_extractor_params', 'appearance_feature_extractor')
            self.w = load(WarpingNetwork, 'warping_module_params', 'warping_module')
            self.g = load(SPADEDecoder, 'spade_generator_params', 'spade_generator')

    @torch.no_grad()
    def read(self, imgs):
        """256x256 pictures -> motion (n,69), key-photo points (n,63)."""
        x = np.stack(imgs).astype(np.float32).transpose(0, 3, 1, 2) / 255
        names = ['pitch', 'yaw', 'roll', 't', 'exp', 'scale', 'kp']
        parts = []
        if self.torch:
            for i in range(0, len(x), 48):
                r = self.m(torch.from_numpy(x[i:i + 48]).to(DEV))
                parts.append([r[k].float().cpu().numpy() for k in names])
        else:
            parts = [self.m.run(names, {'img': x[i:i + 1]}) for i in range(len(x))]
        p, y, r, t, e, s, kp = [np.concatenate(c) for c in zip(*parts)]

        def deg(z):
            z = np.exp(z - z.max(1, keepdims=True))
            return (z / z.sum(1, keepdims=True)) @ np.arange(66) * 3 - 97.5
        v = np.concatenate([np.stack([deg(p), deg(y), deg(r)], 1), t[:, :2], s.reshape(-1, 1), e.reshape(-1, 63)], 1)
        return v.astype(np.float32), kp.reshape(-1, 63).astype(np.float32)

    def stitch(self, ks, kd):
        """Moves the driven points so that the neck and shoulders still fit the photo."""
        out = kd.copy()
        for i in range(len(kd)):
            d = self.stitcher.run(None, {'input': np.concatenate([ks.reshape(1, 63), kd[i].reshape(1, 63)], 1)})[0].reshape(-1)
            out[i] += d[:63].reshape(21, 3)
            out[i, :, :2] += d[63:]
        return out

    @torch.no_grad()
    def draw(self, img256, ks, kd):
        x = img256.astype(np.float32).transpose(2, 0, 1)[None] / 255
        out = []
        if self.torch:
            with torch.autocast('cuda', dtype=torch.float16):
                f = self.a(torch.from_numpy(x).to(DEV))
                k = torch.from_numpy(ks)[None].to(DEV)
                for d in kd:
                    r = self.w(f, kp_driving=torch.from_numpy(d)[None].to(DEV), kp_source=k)
                    out.append(self.g(feature=r['out'])[0].float().cpu().numpy())
        else:
            f = self.a.run(None, {'img': x})[0]
            out = [self.w.run(None, {'feature_3d': f, 'kp_driving': d[None], 'kp_source': ks[None]})[0][0] for d in kd]
        return [(np.clip(o.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8) for o in out]


# ---- examples --------------------------------------------------------------------------------------------------------
def pack(img, q=95):
    return cv2.imencode('.jpg', cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])[1].reshape(-1)


def unpack(b):
    return cv2.cvtColor(cv2.imdecode(b, 1), cv2.COLOR_BGR2RGB)


class Jpegs:
    def __init__(self):
        self.b = []

    def add(self, img, q=95):
        self.b.append(pack(img, q))
        return len(self.b) - 1

    def arrays(self):
        return dict(jpg=np.concatenate(self.b), end=np.cumsum([len(x) for x in self.b]))


def make_face(names, clips, crop, T, rng, state):
    J, rows, KS, KD, V = Jpegs(), [], [], [], []
    k_own, k_other = (2, 1) if SMOKE else (7, 3)
    for n in names:
        fr = frames_of(clips.path(n))
        box = crop.box(fr) if len(fr) >= 40 else None
        if box is None:
            continue
        sp = split_of(n)
        pick = rng.choice(len(fr), k_own + 1, replace=False)
        big = [cut(fr[i], box, S) for i in pick]
        small = [cv2.resize(b, (256, 256), interpolation=cv2.INTER_AREA) for b in big]
        v, kp = T.read(small)
        ks = keypoints(v[:1], kp[0])[0]
        drive = v[1:]
        # Another person's movement on this face: poses and expressions the clip itself does not have.
        if len(state):
            o = state[rng.integers(len(state))]
            d = v[:1] + (o[rng.integers(1, len(o), k_other)] - o[0])
            d[:, 5] = v[0, 5]
            drive = np.concatenate([drive, d])
        state.append(v)
        del state[:-200]
        kd = T.stitch(ks, keypoints(drive, kp[0]))
        s = J.add(big[0])
        for i, img in enumerate(T.draw(small[0], ks, kd)):
            real = J.add(big[i + 1]) if sp and i < k_own else -1
            rows.append((s, J.add(img), real, sp))
            KS.append(ks)
            KD.append(kd[i])
            V.append(drive[i])
    return dict(J.arrays(), rows=np.array(rows, np.int64), ks=np.array(KS), kd=np.array(KD), v=np.array(V)) if rows else None


def make_motion(names, clips, crop, T, rng, state):
    J, Y, sp_, clip = Jpegs(), [], [], []
    for c, n in enumerate(names):
        fr = frames_of(clips.path(n))
        box = crop.box(fr) if len(fr) >= 40 else None
        if box is None:
            continue
        sp, imgs = split_of(n), []
        if sp:  # a steady run of frames, exactly as the codec would cut them
            imgs = [cut(f, box, 256) for f in fr[:25]]
        else:  # other framings of the same face: the label is read from each one, so it stays true
            for i in rng.choice(len(fr), 4 if SMOKE else 10, replace=False):
                b = (box[0] + rng.normal(0, .05) * box[2], box[1] + rng.normal(0, .05) * box[2], box[2] * rng.uniform(.75, 1.15))
                imgs.append(cut(fr[i], b, 256))
        v, kp = T.read(imgs)
        for i, im in enumerate(imgs):
            J.add(im, 92)
            Y.append(np.concatenate([v[i], kp[i]]))
            sp_.append(sp)
            clip.append(c)
    return dict(J.arrays(), y=np.array(Y, np.float32), split=np.array(sp_), clip=np.array(clip)) if Y else None


def mel_of(a):
    """80 log-mel bands every 10 ms, written out here so the app can compute exactly the same."""
    n = 400
    a = torch.from_numpy(np.pad(a, (512 - 160, 0)))
    p = torch.stft(a, 512, 160, n, torch.hann_window(n), center=False, return_complex=True).abs() ** 2
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    e = hz(np.linspace(2595 * np.log10(1 + 50 / 700), 2595 * np.log10(1 + 7600 / 700), 82))
    f = np.arange(257) * 16000 / 512
    B = np.maximum(0, np.minimum((f - e[:-2, None]) / (e[1:-1] - e[:-2])[:, None], (e[2:, None] - f) / (e[2:] - e[1:-1])[:, None]))
    return torch.log10(torch.clamp(torch.from_numpy(B.astype(np.float32)) @ p, min=1e-8)).numpy().T


def make_voice(names, clips, crop, T, rng, state):
    if not state:
        from transformers import WhisperFeatureExtractor, WhisperModel
        state += [WhisperFeatureExtractor.from_pretrained('openai/whisper-base.en'), WhisperModel.from_pretrained('openai/whisper-base.en').encoder.to(DEV).eval()]
    fe, enc = state
    M, A, W, sp_, waves = [], [], [], [], []
    for n in names:
        p = clips.path(n)
        a, fr = sound_of(p), frames_of(p)
        box = crop.box(fr) if len(fr) >= 80 and len(a) >= 80 * 640 and np.abs(a).max() > 0.01 else None
        if box is None:
            continue
        v, _ = T.read([cut(f, box, 256) for f in fr[:80]])
        if np.abs(np.diff(v[:, :3], axis=0)).max() > 25:  # a cut in the video
            continue
        a = a[:80 * 640]
        M.append(v)
        A.append(mel_of(a)[:320])
        waves.append(a)
        sp_.append(split_of(n))
    if not M:
        return None
    with torch.no_grad():
        for i in range(0, len(waves), 16):
            x = fe(waves[i:i + 16], sampling_rate=16000, return_tensors='pt').input_features.to(DEV)
            W.append(enc(x).last_hidden_state[:, :160].cpu().numpy().astype(np.float16))
    return dict(motion=np.array(M), mel=np.array(A, np.float16), whisper=np.concatenate(W), split=np.array(sp_))


def shards(job):
    """Made in this session, or in an earlier one whose output was added as an input."""
    found = {os.path.basename(p): p for root in (IN, OUT) for p in glob.glob(f'{root}/**/{job}_[0-9]*.npz', recursive=True)}
    return [found[k] for k in sorted(found)]


def prepare(job, minutes):
    t0 = time.time()
    have = {os.path.basename(p) for p in shards(job)}
    if have and os.environ.get('MORE') != '1' and checkpoint(job):
        return say('examples from the earlier session are used:', len(have), 'files')
    clips, crop, T, rng, state = Clips(), Crop(), Teacher(job == 'face'), np.random.default_rng(1000 + RANK), []
    per = 4 if SMOKE else {'face': 20, 'motion': 60, 'voice': 60}[job]
    make, done = {'face': make_face, 'motion': make_motion, 'voice': make_voice}[job], 0
    for k in range(RANK, math.ceil(len(clips.names) / per), WORLD):
        if time.time() - t0 > minutes * 60:
            break
        f = f'{job}_{k:05d}.npz'
        if f in have:
            continue
        r = make(clips.names[k * per:(k + 1) * per], clips, crop, T, rng, state)
        if r:
            np.savez(f'{OUT}/{f}.part.npz', **r)
            os.replace(f'{OUT}/{f}.part.npz', f'{OUT}/{f}')
            done += len(r.get('rows', r.get('split')))
        if k < 6 or (k // WORLD) % 20 == 0:
            say(f'worker {RANK}: {done} examples, {(time.time() - t0) / 60:.0f} of {minutes:.0f} min')
    if os.path.exists(clips.tmp):
        os.remove(clips.tmp)
    say(f'worker {RANK}: finished with {done} examples in {(time.time() - t0) / 60:.1f} min')


def load(job):
    out = {}
    for p in shards(job):
        with np.load(p) as z:
            for k in z.files:
                out.setdefault(k, []).append(z[k])
    assert out, 'no examples found: run "prepare" first'
    if 'jpg' in out:  # one long array of pictures: move each file's positions along
        b = np.cumsum([0] + [len(j) for j in out['jpg']])
        n = np.cumsum([0] + [len(e) for e in out['end']])
        out['end'] = [e + b[i] for i, e in enumerate(out['end'])]
        if 'rows' in out:
            for i, r in enumerate(out['rows']):
                r[:, :2] += n[i]
                r[:, 2] = np.where(r[:, 2] >= 0, r[:, 2] + n[i], -1)
        if 'clip' in out:
            out['clip'] = [c + 100000 * i for i, c in enumerate(out['clip'])]
    d = {k: np.concatenate(out.pop(k)) for k in list(out)}  # frees each list as it goes
    if 'jpg' in d:
        d['pic'] = lambda i: unpack(d['jpg'][d['end'][i - 1] if i else 0:d['end'][i]])
    return d


# ---- the networks ----------------------------------------------------------------------------------------------------
class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)
        nn.init.zeros_(self.b.weight)
        nn.init.zeros_(self.b.bias)

    def forward(self, x):
        return x + self.b(F.relu(self.a(F.relu(x))))


def grid(n):
    y, x = torch.meshgrid(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing='ij')
    return torch.stack([x, y], -1)[None]


class PhotoEncoder(nn.Module):
    """Runs once per key photo. The receiver keeps its result."""

    def __init__(self, c=(24, 48, 96)):
        super().__init__()
        self.c1 = nn.Sequential(nn.Conv2d(3, 32, 5, 2, 2), Res(32), nn.ReLU())
        self.o1 = nn.Conv2d(32, c[0], 1)
        self.c2 = nn.Sequential(nn.Conv2d(32, 64, 3, 2, 1), Res(64), Res(64), nn.ReLU())
        self.o2 = nn.Conv2d(64, c[1], 1)
        self.c3 = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1), Res(128), Res(128), Res(128), nn.ReLU())
        self.o3 = nn.Conv2d(128, c[2], 1)

    def forward(self, img):
        a = self.c1(img * 2 - 1)
        b = self.c2(a)
        return self.o1(a), self.o2(b), self.o3(self.c3(b))


class FaceDrawer(nn.Module):
    """Runs for every frame: bends the photo to the new key points, then repaints what bending cannot show."""

    def __init__(self, c=(24, 48, 96), m=64):
        super().__init__()
        self.register_buffer('g64', grid(64), persistent=False)
        self.vec = nn.Linear(126, 2 * c[2])
        self.mi = nn.Conv2d(21 + 22 * 3 + 32, m, 3, padding=1)
        self.red = nn.Conv2d(c[2], 32, 1)
        self.md = nn.Sequential(nn.ReLU(), nn.Conv2d(m, 2 * m, 3, 2, 1), Res(2 * m), nn.ReLU(), nn.Conv2d(2 * m, 2 * m, 3, 2, 1), Res(2 * m), Res(2 * m), nn.ReLU(),
                                nn.Conv2d(2 * m, 8 * m, 3, padding=1), nn.PixelShuffle(2))
        self.mu = nn.Sequential(Res(2 * m), nn.ReLU(), nn.Conv2d(2 * m, 4 * m, 3, padding=1), nn.PixelShuffle(2), Res(m), nn.ReLU())
        self.mask, self.fine, self.keep = nn.Conv2d(m, 22, 3, padding=1), nn.Conv2d(m, 2, 3, padding=1), nn.Conv2d(m, 3, 3, padding=1)
        nn.init.zeros_(self.fine.weight)
        nn.init.zeros_(self.fine.bias)
        self.join = nn.Conv2d(c[2] + m, c[2], 3, padding=1)
        self.body = nn.ModuleList(Res(c[2]) for _ in range(5))
        up = lambda a, b: nn.Sequential(nn.ReLU(), nn.Conv2d(a, 4 * b, 3, padding=1), nn.PixelShuffle(2))
        self.u1, self.j1, self.r1 = up(c[2], c[1]), nn.Conv2d(2 * c[1], c[1], 3, padding=1), nn.Sequential(Res(c[1]), Res(c[1]))
        self.u2, self.j2, self.r2 = up(c[1], c[0]), nn.Conv2d(2 * c[0], c[0], 3, padding=1), Res(c[0])
        self.u3, self.out = up(c[0], 12), nn.Conv2d(12 + 3, 4, 3, padding=1)

    def forward(self, img, f1, f2, f3, ks, kd):
        n = ks.shape[0]
        g = self.g64.expand(n, -1, -1, -1)
        heat = lambda k: torch.exp(-((g[:, None] - k[:, :, None, None, :2]) ** 2).sum(-1) / 0.02)
        move = (ks - kd)[:, :, None, None, :2] + g[:, None]  # where each point's neighbourhood comes from
        flows = torch.cat([g[:, None], move], 1)  # (n,22,64,64,2): stay, or follow one of the 21 points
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
        a, b = self.vec(torch.cat([kd.reshape(n, 63), (kd - ks).reshape(n, 63) * 5], 1))[:, :, None, None].chunk(2, 1)
        x = x * (1 + a) + b
        for r in self.body:
            x = r(x)
        x = self.r1(self.j1(torch.cat([self.u1(x), warp(f2, 128) * at(keep[:, 1:2], 128)], 1)))
        x = self.r2(self.j2(torch.cat([self.u2(x), warp(f1, 256) * at(keep[:, 2:3], 256)], 1)))
        photo = warp(img, 512)
        o = self.out(F.relu(torch.cat([self.u3(x), photo], 1)))
        m = torch.sigmoid(o[:, 3:] + 3)  # starts as the bent photo
        return photo * m + torch.sigmoid(o[:, :3]) * (1 - m)


class Face(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc, self.dec = PhotoEncoder(), FaceDrawer()

    def forward(self, img, ks, kd):
        return self.dec(img, *self.enc(img), ks, kd)


class Critic(nn.Module):
    """Judges 256x256 pieces of the face as drawn by the teacher or by the student, for sharper detail."""

    def __init__(self, c=48):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.l = nn.ModuleList([sn(nn.Conv2d(3, c, 4, 2, 1)), sn(nn.Conv2d(c, 2 * c, 4, 2, 1)), sn(nn.Conv2d(2 * c, 4 * c, 4, 2, 1)), sn(nn.Conv2d(4 * c, 4 * c, 4, 1, 1))])
        self.o = sn(nn.Conv2d(4 * c, 1, 4, 1, 1))

    def forward(self, x):
        f = []
        x = x * 2 - 1
        for l in self.l:
            x = F.leaky_relu(l(x), 0.2)
            f.append(x)
        return self.o(x), f


class Vgg(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16
        self.f = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:23].eval().requires_grad_(False)
        self.register_buffer('m', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('s', torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, a, b):
        x, loss = (torch.cat([a, b]) - self.m) / self.s, 0
        for i, l in enumerate(self.f):
            x = l(x)
            if i in (3, 8, 15, 22):
                p, q = x.chunk(2)
                loss = loss + F.l1_loss(p, q.detach())
        return loss


class Motion(nn.Module):
    """MobileNetV3 (ImageNet start) -> 69 motion numbers and 63 key-photo points, in units of their usual spread."""

    def __init__(self, pretrained=False):
        super().__init__()
        from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large
        net = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        self.f = net.features
        self.h = nn.Sequential(nn.Linear(960 * 4 + 960, 512), nn.Hardswish(), nn.Linear(512, 132))
        self.register_buffer('mean', torch.zeros(132))
        self.register_buffer('std', torch.ones(132))
        self.register_buffer('m', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('s', torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, img):
        x = self.f((img - self.m) / self.s)  # (n,960,8,8)
        return self.h(torch.cat([F.avg_pool2d(x, 4).flatten(1), x.mean((2, 3))], 1))

    def values(self, img):
        return self(img) * self.std + self.mean


class Att(nn.Module):
    def __init__(self, d, heads=6):
        super().__init__()
        self.n1, self.n2, self.q, self.o = nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.f = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Dropout(.1), nn.Linear(3 * d, d))
        self.h = heads

    def forward(self, x, bias):
        n, t, d = x.shape
        q, k, v = self.q(self.n1(x)).reshape(n, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // self.h) + bias, -1)
        x = x + self.o((a @ v).transpose(1, 2).reshape(n, t, d))
        return x + self.f(self.n2(x))


class Voice(nn.Module):
    """Sound at 25 steps a second and the face at the start -> how the 63 expression numbers move from there.
    'live' hears 80 ms ahead and needs nothing but the sound; 'offline' hears everything, through Whisper's encoder."""

    def __init__(self, kind, d=384, layers=6, heads=6):
        super().__init__()
        self.kind = kind
        self.i = nn.Linear(320 if kind == 'live' else 1024, d)
        self.c = nn.Conv1d(d, d, 3)
        self.r = nn.Linear(63, d)
        self.b = nn.ModuleList(Att(d, heads) for _ in range(layers))
        self.o = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 63))
        self.register_buffer('slope', 2.0 ** -torch.arange(1, heads + 1).float()[:, None, None])
        for k, n in (('am', self.i.in_features), ('fm', 63), ('ym', 63)):
            self.register_buffer(k, torch.zeros(n))
            self.register_buffer(k[0] + 's', torch.ones(n))

    def forward(self, a, face):
        x = self.i((a - self.am) / self.as_())
        x = x + F.gelu(self.c(F.pad(x.transpose(1, 2), (2, 0)))).transpose(1, 2)
        x = x + self.r((face - self.fm) / self.fs)[:, None]
        t = torch.arange(x.shape[1], device=x.device)
        gap = t[None] - t[:, None]  # position heard minus position drawn
        bias = -gap.abs().float() * self.slope
        for i, b in enumerate(self.b):  # live: only the first layer looks ahead, or the layers would add up
            x = b(x, bias.masked_fill(gap > (0 if i else 2), -1e4) if self.kind == 'live' else bias)
        return self.o(x)

    def as_(self):
        return getattr(self, 'as')

    def values(self, a, face):
        return self(a, face) * self.ys + self.ym


# ---- training --------------------------------------------------------------------------------------------------------
class Simple(Voice):
    """The plain comparison for 'live': the same sound and the same 80 ms, a small recurrent network instead of attention."""

    def __init__(self, d=256):
        super().__init__('live', d=48, layers=0)
        self.i, self.r = nn.Linear(320, d), nn.Linear(63, d)
        self.c = self.b = None
        self.g, self.o = nn.GRU(d, d, 2, batch_first=True), nn.Linear(d, 63)

    def forward(self, a, face):
        x = F.gelu(self.i((a - self.am) / self.as_())) + self.r((face - self.fm) / self.fs)[:, None]
        x = torch.cat([x[:, 2:], x[:, -1:], x[:, -1:]], 1)  # hears two steps ahead, as 'live' does
        return self.o(self.g(x)[0])


VOICES = {'live': lambda: Voice('live'), 'offline': lambda: Voice('offline'), 'simple': Simple}


def checkpoint(job):
    c = [p for root in (OUT, IN) for p in glob.glob(f'{root}/**/{job}_checkpoint.pt', recursive=True)]
    return max(c, key=lambda p: torch.load(p, map_location='cpu', weights_only=True)['hours']) if c else None


class Ema:
    def __init__(self, net, k=0.999):
        self.k, self.s = k, {n: p.detach().clone() for n, p in net.state_dict().items()}

    def update(self, net, it):
        k = min(self.k, (1 + it) / (10 + it))
        for n, p in net.state_dict().items():
            if p.dtype.is_floating_point:
                self.s[n].lerp_(p.detach(), 1 - k)
            else:
                self.s[n].copy_(p)


class Clock:
    """Training time over all sessions decides the learning rate, so a job can be cut into sessions anywhere."""

    def __init__(self, job, session_h, before=0.0):
        scale = float(os.environ.get('TOTAL_H', TOTAL_H[job]))
        self.t0, self.before, self.total, self.session = time.time(), before, scale, session_h

    hours = property(lambda s: s.before + (time.time() - s.t0) / 3600)
    part = property(lambda s: min(1.0, s.hours / s.total))

    def over(self):
        stop = self.part >= 1 or (time.time() - self.t0) / 3600 > self.session
        if WORLD > 1:  # both GPUs must stop at the same step
            t = torch.tensor([float(stop)], device=DEV)
            torch.distributed.broadcast(t, 0)
            stop = t.item() > 0
        return stop

    def lr(self, base, it):
        return base * min(1, (it + 1) / 500) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * self.part)))


def feed(make, workers=4, ahead=6):
    """Batches prepared by threads while the GPU works."""
    q = queue.Queue(ahead)

    def go(seed):
        rng = np.random.default_rng(seed)
        while True:
            q.put(make(rng))
    for w in range(workers):
        threading.Thread(target=go, args=(int(time.time()) * 100 + RANK * 10 + w,), daemon=True).start()
    while True:
        b = q.get()
        yield [torch.from_numpy(np.ascontiguousarray(x)).to(DEV, non_blocking=True) for x in b]


def save(job, **state):
    p = f'{OUT}/{job}_checkpoint.pt'
    torch.save(state, p + '.part')
    os.replace(p + '.part', p)


def to_img(x):
    return x.permute(0, 3, 1, 2).float() / 255


def train_face(session_h):
    if WORLD > 1:
        torch.distributed.init_process_group('nccl' if DEV == 'cuda' else 'gloo')
        if DEV == 'cuda':
            torch.cuda.set_device(RANK)
    d = load('face')
    trn, val = np.where(d['rows'][:, 3] == 0)[0], np.where(d['rows'][:, 3] == 1)[0]
    assert len(trn) and len(val)
    say(f'{len(trn)} training pictures, {len(val)} for checking on other videos')
    torch.manual_seed(0)
    G, D, vgg = Face().to(DEV), Critic().to(DEV), Vgg().to(DEV)
    og, od = torch.optim.AdamW(G.parameters(), 3e-4, betas=(0.5, 0.99), weight_decay=1e-4), torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.99))
    ema, it, before, ck = Ema(G), 0, 0.0, checkpoint('face')
    if ck:
        c = torch.load(ck, map_location=DEV, weights_only=True)
        G.load_state_dict(c['net'])
        D.load_state_dict(c['critic'])
        og.load_state_dict(c['og'])
        od.load_state_dict(c['od'])
        ema.s, it, before = c['ema'], c['it'], c['hours']
        say(f'going on from step {it}, {before:.2f} h')
    ddp = (lambda n: nn.parallel.DistributedDataParallel(n, device_ids=[RANK] if DEV == 'cuda' else None, broadcast_buffers=False)) if WORLD > 1 else (lambda n: n)
    g, dd, clock = ddp(G), ddp(D), Clock('face', session_h, before)
    sc, sd = torch.amp.GradScaler(DEV, enabled=DEV == 'cuda'), torch.amp.GradScaler(DEV, enabled=DEV == 'cuda')
    bs = 2 if SMOKE else 8

    def batch(rng):
        i = rng.choice(trn, bs)
        r = d['rows'][i]
        a, b = np.stack([d['pic'](k) for k in r[:, 0]]), np.stack([d['pic'](k) for k in r[:, 1]])
        light = rng.uniform(0.75, 1.2, (bs, 1)) * rng.uniform(0.93, 1.07, (bs, 3))
        return a, b, d['ks'][i], d['kd'][i], light.astype(np.float32), rng.integers(-40, 41, (bs, 2))

    def pieces(xs, kd, jit):
        """The same 256x256 piece around the mouth or the eyes from every picture."""
        c = ((kd[:, LIP, :2].mean(1) + 1) * 256).long() + jit
        c[::2, 1] -= 90
        c = c.clamp(128, S - 128)
        return [torch.stack([x[k, :, c[k, 1] - 128:c[k, 1] + 128, c[k, 0] - 128:c[k, 0] + 128] for k in range(len(x))]) for x in xs]

    t_save = t_log = time.time()
    step0, warm = it, 0.35  # the critic joins after a third of the time, once shapes are right
    amp = lambda: torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda')
    for a, b, ks, kd, light, jit in feed(batch):
        if clock.over() or (SMOKE and it - step0 >= 6):
            break
        a, b = (to_img(a) * light[:, :, None, None]).clamp(0, 1), (to_img(b) * light[:, :, None, None]).clamp(0, 1)
        for o in (og, od):
            for q in o.param_groups:
                q['lr'] = clock.lr(3e-4 if o is og else 2e-4, it)
        with amp():
            y = g(a, ks, kd)
            pa, pb = pieces([y, b], kd, jit)
            half = lambda x: F.interpolate(x, size=(256, 256), mode='area')
            pix, look = F.l1_loss(y, b) + F.l1_loss(pa, pb), vgg(half(y), half(b)) + 1.5 * vgg(pa, pb)
            loss = 4 * pix + look
            if clock.part > warm or SMOKE:
                D.requires_grad_(False)
                s, fa = D(pa)
                with torch.no_grad():
                    _, fb = D(pb)
                loss = loss + 0.08 * -s.mean() + 1.0 * sum(F.l1_loss(p, q) for p, q in zip(fa, fb))
                D.requires_grad_(True)
        og.zero_grad(set_to_none=True)
        sc.scale(loss).backward()
        sc.unscale_(og)
        nn.utils.clip_grad_norm_(G.parameters(), 5.0)
        sc.step(og)
        sc.update()
        if clock.part > warm or SMOKE:
            with amp():
                s, _ = dd(torch.cat([pa.detach(), pb]))
                f, r = s.chunk(2)
                ld = F.relu(1 + f).mean() + F.relu(1 - r).mean()
            od.zero_grad(set_to_none=True)
            sd.scale(ld).backward()
            sd.step(od)
            sd.update()
        ema.update(G, it)
        it += 1
        if RANK == 0 and (it % 200 == 0 or it - step0 in (1, 5)):
            say(f'step {it}  pixels {pix.item():.4f}  look {look.item():.3f}  {clock.hours:.2f} of {clock.total:.0f} h  {(time.time() - t_log) / (it - step0):.2f} s/step')
        if RANK == 0 and (time.time() - t_save > 1500 or (it - step0 == 1500)):
            t_save = time.time()
            save('face', net=G.state_dict(), critic=D.state_dict(), og=og.state_dict(), od=od.state_dict(), ema=ema.s, it=it, hours=clock.hours)
            look_at(ema.s, d, val, f'{OUT}/face_preview_{clock.hours:05.2f}h.jpg')
    if RANK == 0:
        save('face', net=G.state_dict(), critic=D.state_dict(), og=og.state_dict(), od=od.state_dict(), ema=ema.s, it=it, hours=clock.hours)
        look_at(ema.s, d, val, f'{OUT}/face_preview_{clock.hours:05.2f}h.jpg')
        say(f'stopped at step {it}, {clock.hours:.2f} of {clock.total:.1f} h.', 'FINISHED' if clock.part >= 0.995 else 'NOT FINISHED: run again with this output added as input')


@torch.no_grad()
def look_at(weights, d, idx, path):
    """key photo | teacher | student, for people the network has not seen."""
    G = Face().to(DEV).eval()
    G.load_state_dict(weights)
    rows = []
    for i in idx[np.linspace(0, len(idx) - 1, min(6, len(idx))).astype(int)]:
        a, b = d['pic'](d['rows'][i, 0]), d['pic'](d['rows'][i, 1])
        y = G(to_img(torch.from_numpy(a)[None].to(DEV)), torch.from_numpy(d['ks'][i:i + 1]).to(DEV), torch.from_numpy(d['kd'][i:i + 1]).to(DEV))
        rows.append(np.concatenate([a, b, (y[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)], 1))
    cv2.imwrite(path, cv2.cvtColor(np.concatenate(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    e = []
    for i in idx[np.linspace(0, len(idx) - 1, min(4 if SMOKE else 80, len(idx))).astype(int)]:
        a, b = (to_img(torch.from_numpy(d['pic'](d['rows'][i, k]))[None].to(DEV)) for k in (0, 1))
        k = [torch.from_numpy(d[n][i:i + 1]).to(DEV) for n in ('ks', 'kd')]
        c = ((k[1][0, LIP, :2].mean(0) + 1) * 256).long().clamp(64, S - 64).tolist()
        m = lambda x: x[:, :, c[1] - 64:c[1] + 64, c[0] - 64:c[0] + 64]  # the mouth
        e.append((F.l1_loss(m(G(a, *k)), m(b)).item(), F.l1_loss(m(a), m(b)).item()))
    e = np.mean(e, 0)
    say(f'CHECK on unseen people, mouth error: ours {e[0]:.4f}, still photo {e[1]:.4f} (ours must be clearly lower). Picture: {os.path.basename(path)}')


def simple_loop(job, net, opt, base_lr, batches, loss_of, check, session_h):
    """Shared by the two smaller jobs, one GPU: train, check on other videos, keep the best."""
    ema, it, before, best, ck = Ema(net), 0, 0.0, -1e9, checkpoint(job)
    if ck:
        c = torch.load(ck, map_location=DEV, weights_only=True)
        net.load_state_dict(c['net'])
        opt.load_state_dict(c['opt'])
        ema.s, it, before, best = c['ema'], c['it'], c['hours'], c['best']
        old = os.path.join(os.path.dirname(ck), f'{job}_best.pt')
        if os.path.exists(old) and not os.path.exists(f'{OUT}/{job}_best.pt'):
            torch.save(torch.load(old, map_location='cpu', weights_only=True), f'{OUT}/{job}_best.pt')
        say(f'going on from step {it}, {before:.2f} h')
    clock = Clock(job.split('_')[0], session_h, before)
    if job.startswith('voice'):
        clock.total /= len(VOICES)  # the versions share the time
    sc, step0, t_check = torch.amp.GradScaler(DEV, enabled=DEV == 'cuda'), it, time.time()

    def checked():
        nonlocal best
        now = {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(ema.s)
        net.eval()
        score, text = check(net)
        if score > best:
            best = score
            torch.save(ema.s, f'{OUT}/{job}_best.pt')
        net.load_state_dict(now)
        net.train()
        say(f'step {it}  {clock.hours:.2f} of {clock.total:.1f} h  other videos: {text}', '(best so far)' if score == best else '')
        save(job, net=net.state_dict(), opt=opt.state_dict(), ema=ema.s, it=it, hours=clock.hours, best=best)
    net.train()
    for b in batches:
        if clock.over() or (SMOKE and it - step0 >= 8):
            break
        for q in opt.param_groups:
            q['lr'] = clock.lr(base_lr, it)
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
            loss = loss_of(net, *b)
        opt.zero_grad(set_to_none=True)
        sc.scale(loss).backward()
        sc.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        sc.step(opt)
        sc.update()
        ema.update(net, it)
        it += 1
        if it % 500 == 0:
            say(f'step {it}  loss {loss.item():.4f}  {clock.hours:.2f} h')
        if time.time() - t_check > 600:
            t_check = time.time()
            checked()
    checked()
    say(job, 'FINISHED' if clock.part >= 0.995 else 'NOT FINISHED: run again with this output added as input')


def within(a, b, clip):
    """Mean over clips of the correlation of each number with itself over time; still numbers are left out."""
    out = []
    for c in np.unique(clip):
        x, y = a[clip == c], b[clip == c]
        x, y = x - x.mean(0), y - y.mean(0)
        r = (x * y).sum(0) / np.maximum(np.sqrt((x * x).sum(0) * (y * y).sum(0)), 1e-12)
        out.append(np.where(y.std(0) > 1e-3, r, np.nan))
    return np.nanmean(np.array(out), 0)


LIPS = [3 * k + a for k in LIP for a in range(3)]


@torch.no_grad()
def motion_scores(net, d, idx):
    P = np.concatenate([net.values(to_img(torch.from_numpy(np.stack([d['pic'](i) for i in idx[s:s + 50]])).to(DEV))).float().cpu().numpy() for s in range(0, len(idx), 50)])
    Y, clip = d['y'][idx], d['clip'][idx]
    same = np.diff(clip) == 0
    shake = lambda z: np.abs(np.diff(z[:, 6:69], axis=0)[same]).mean()
    r = within(P[:, 6:69], Y[:, 6:69], clip)
    return dict(head_angle_error_deg=round(float(np.abs(P[:, :3] - Y[:, :3]).mean()), 3), expression_correlation=round(float(np.nanmean(r)), 4),
                lip_correlation=round(float(np.nanmean(r[LIPS])), 4), frame_to_frame_change_vs_teacher=round(float(shake(P) / shake(Y)), 3), pictures=len(idx))


def train_motion(session_h):
    d = load('motion')
    trn, val = np.where(d['split'] == 0)[0], np.where(d['split'] == 1)[0][:3000]
    say(f'{len(trn)} training pictures, {len(val)} for checking on other videos')
    net = Motion(pretrained=not (SMOKE and DEV == 'cpu')).to(DEV)
    net.mean.copy_(torch.from_numpy(d['y'][trn].mean(0)))
    net.std.copy_(torch.from_numpy(d['y'][trn].std(0) + 1e-4))
    Y = ((torch.from_numpy(d['y']) - net.mean.cpu()) / net.std.cpu()).numpy()
    bs = 8 if SMOKE else 64

    def batch(rng):
        i = rng.choice(trn, bs)
        x = np.stack([d['pic'](k) for k in i]).astype(np.float32)
        x = x * rng.uniform(0.6, 1.25, (bs, 1, 1, 1)) * rng.uniform(0.88, 1.12, (bs, 1, 1, 3)) + rng.uniform(-15, 15, (bs, 1, 1, 1))
        for k in range(bs):
            if rng.random() < 0.3:
                x[k] = cv2.GaussianBlur(x[k], (0, 0), rng.uniform(0.4, 1.4))
            if rng.random() < 0.3:
                x[k] += rng.normal(0, rng.uniform(1, 7), x[k].shape)
        return np.clip(x, 0, 255).astype(np.uint8), Y[i]
    w = torch.ones(132, device=DEV)
    w[:6], w[[6 + c for c in LIPS]], w[69:] = 4, 2, 0.5
    simple_loop('motion', net, torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.02), 1e-3, feed(batch),
                lambda n, x, y: (F.smooth_l1_loss(n(to_img(x)), y, beta=0.2, reduction='none') * w).mean(),
                lambda n: (lambda s: (s['expression_correlation'] - 0.02 * s['head_angle_error_deg'], json.dumps(s)))(motion_scores(n, d, val)), session_h)


def sound_input(d, kind):
    x = d['whisper'] if kind == 'offline' else d['mel']  # 4 mel steps or 2 Whisper steps per picture
    return x.reshape(len(x), 80, -1)


@torch.no_grad()
def voice_scores(net, d, idx, kind, swap=False):
    X, E = sound_input(d, kind), d['motion'][:, :, 6:]
    j = np.roll(idx, 1) if swap else idx  # control: somebody else's voice
    P = np.concatenate([net.values(torch.from_numpy(X[j[s:s + 64]].astype(np.float32)).to(DEV), torch.from_numpy(E[idx[s:s + 64], 0]).to(DEV)).float().cpu().numpy() for s in range(0, len(idx), 64)])
    Y = E[idx] - E[idx][:, :1]
    clip = np.repeat(np.arange(len(idx)), 80)
    r = within(P.reshape(-1, 63), Y.reshape(-1, 63), clip)
    opening = [3 * k + 1 for k in (14, 19, 20)]
    return dict(lip_correlation=round(float(np.nanmean(r[LIPS])), 4), lip_opening_correlation=round(float(np.nanmean(r[opening])), 4),
                lip_error_vs_still_face=round(float(np.sqrt(((P - Y)[..., LIPS] ** 2).mean() / (Y[..., LIPS] ** 2).mean())), 4), clips=len(idx))


def train_voice(session_h):
    d = load('voice')
    trn, val = np.where(d['split'] == 0)[0], np.where(d['split'] == 1)[0]
    say(f'{len(trn)} training clips, {len(val)} for checking on other videos')
    E = d['motion'][:, :, 6:].astype(np.float32)
    rel = E - E[:, :1]
    for kind in VOICES:
        X = sound_input(d, kind)
        net = VOICES[kind]().to(DEV)
        some = X[trn[:2000]].astype(np.float32).reshape(-1, X.shape[-1])
        for k, m, s in (('a', some.mean(0), some.std(0)), ('f', E[trn, 0].mean(0), E[trn, 0].std(0)), ('y', rel[trn].mean((0, 1)), rel[trn].std((0, 1)))):
            getattr(net, k + 'm').copy_(torch.from_numpy(m))
            getattr(net, k + 's').copy_(torch.from_numpy(s + 1e-4))
        bs = 4 if SMOKE else 64

        def batch(rng):
            i = rng.choice(trn, bs)
            a = X[i].astype(np.float32)
            if kind != 'offline':
                a = a + rng.normal(0, 0.25, (bs, 1, 1)).astype(np.float32)  # louder or quieter microphones
            return a, E[i, 0], rel[i]
        w = torch.ones(63, device=DEV)
        w[LIPS] = 3

        def loss_of(n, a, f, y):
            p, t = n(a, f).float(), (y - n.ym) / n.ys
            c = lambda z: z - z.mean(1, keepdim=True)
            u, v = c(p)[..., LIPS], c(t)[..., LIPS]
            corr = (u * v).sum(1) / torch.sqrt((u * u).sum(1) * (v * v).sum(1) + 1e-3)
            return ((p - t) ** 2 * w).mean() + 2 * ((p.diff(dim=1) - t.diff(dim=1)) ** 2 * w).mean() + 0.5 * (1 - corr).mean()
        simple_loop(f'voice_{kind}', net, torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05), 3e-4, feed(batch), loss_of,
                    lambda n: (lambda s: (s['lip_correlation'], json.dumps(s)))(voice_scores(n, d, val, kind)), session_h / len(VOICES))


# ---- the final test ----------------------------------------------------------------------------------------------------
def export(net, args, path, names, outs, **k):
    net = net.cpu().eval()
    torch.onnx.export(net, args, path, opset_version=17, input_names=names, output_names=outs, dynamo=False, **k)
    import onnxruntime as ort
    s = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    r = s.run(None, {n: a.numpy() for n, a in zip(names, args)})
    with torch.no_grad():
        w = net(*args)
    gap = max(float(np.abs(x - y.numpy()).max()) for x, y in zip(r, w if isinstance(w, tuple) else [w]))
    say(f'{os.path.basename(path)}: {os.path.getsize(path) / 1e6:.1f} MB, largest difference from PyTorch {gap:.5f}')
    return round(os.path.getsize(path) / 1e6, 1)


@torch.no_grad()
def test_face():
    import lpips
    d = load('face')
    idx = np.where((d['rows'][:, 3] == 2) & (d['rows'][:, 2] >= 0))[0]
    idx = idx[np.linspace(0, len(idx) - 1, min(4 if SMOKE else 600, len(idx))).astype(int)]
    c = torch.load(checkpoint('face'), map_location='cpu', weights_only=True)
    G = Face()
    G.load_state_dict(c['ema'])
    torch.save(c['ema'], f'{OUT}/face_fast.pt')
    G.to(DEV).eval()
    lp, T = lpips.LPIPS(net='alex', verbose=False).to(DEV), Teacher(False)
    put = lambda i: to_img(torch.from_numpy(d['pic'](i))[None].to(DEV))
    R, drawn = {k: [] for k in ('student_to_camera', 'livePortrait_to_camera', 'still_photo_to_camera', 'student_to_livePortrait')}, []
    teach = []
    for i in idx:
        s, t, real, _ = d['rows'][i]
        a, b, r = put(s), put(t), put(real)
        y = G(a, torch.from_numpy(d['ks'][i:i + 1]).to(DEV), torch.from_numpy(d['kd'][i:i + 1]).to(DEV)).clamp(0, 1)
        for k, (p, q) in dict(zip(R, ((y, r), (b, r), (a, r), (y, b)))).items():
            R[k].append((lp(p * 2 - 1, q * 2 - 1).item(), 10 * math.log10(1 / max(1e-9, F.mse_loss(p, q).item()))))
        small = lambda x: cv2.resize((x[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), (256, 256), interpolation=cv2.INTER_AREA)
        drawn.append(small(y))
        teach.append(small(b))
    out = {k: dict(lpips=round(float(np.mean([x[0] for x in v])), 4), psnr=round(float(np.mean([x[1] for x in v])), 2)) for k, v in R.items()}
    # Does the drawn face do what it was told? Read its motion back.
    want = d['v'][idx]
    for k, im in (('student', drawn), ('livePortrait', teach)):
        v, _ = T.read(im)
        c_ = [np.corrcoef(v[:, 6 + e], want[:, 6 + e])[0, 1] for e in LIPS if want[:, 6 + e].std() > 1e-3]
        out[k + '_read_back'] = dict(head_angle_error_deg=round(float(np.abs(v[:, :3] - want[:, :3]).mean()), 2), lip_correlation=round(float(np.nanmean(c_)), 3))
    look_at(c['ema'], d, idx, f'{OUT}/face_test_examples.jpg')
    G.cpu()
    a, k = torch.rand(1, 3, S, S), torch.rand(1, 21, 3) - 0.5
    f = G.enc(a)
    out['photo_encoder_MB'] = export(G.enc, (a,), f'{OUT}/face_photo.onnx', ['photo'], ['f1', 'f2', 'f3'])
    out['drawer_MB'] = export(G.dec, (a, *f, k, k + 0.02), f'{OUT}/face_draw.onnx', ['photo', 'f1', 'f2', 'f3', 'ks', 'kd'], ['frame'])
    return dict(out, test_pictures=len(idx), test_videos_never_trained_on=True, hours=round(c['hours'], 2), steps=c['it'],
                parameters_M=round(sum(p.numel() for p in G.parameters()) / 1e6, 2))


def test_motion():
    d, net = load('motion'), Motion()
    net.load_state_dict(torch.load(f'{OUT}/motion_best.pt', map_location='cpu', weights_only=True))
    out = motion_scores(net.to(DEV).eval(), d, np.where(d['split'] == 2)[0])

    class Values(nn.Module):
        def __init__(self):
            super().__init__()
            self.n = net

        def forward(self, x):
            v = self.n.values(x)
            return v[:, :69], v[:, 69:]
    out['MB'] = export(Values(), (torch.rand(1, 3, 256, 256),), f'{OUT}/motion_fast.onnx', ['img'], ['motion', 'kp'])
    return dict(out, parameters_M=round(sum(p.numel() for p in net.parameters()) / 1e6, 2))


def test_voice():
    d, out = load('voice'), {}
    idx = np.where(d['split'] == 2)[0]
    for kind in VOICES:
        net = VOICES[kind]()
        net.load_state_dict(torch.load(f'{OUT}/voice_{kind}_best.pt', map_location='cpu', weights_only=True))
        net.to(DEV).eval()
        out[kind] = dict(voice_scores(net, d, idx, kind), with_another_persons_voice=voice_scores(net, d, idx, kind, True)['lip_correlation'])

        class Values(nn.Module):
            def __init__(self):
                super().__init__()
                self.n = net

            def forward(self, a, f):
                return self.n.values(a, f)
        out[kind]['MB'] = export(Values(), (torch.rand(1, 80, net.i.in_features), torch.rand(1, 63) * 0.01), f'{OUT}/voice_{kind}.onnx', ['sound', 'face'], ['move'],
                                 dynamic_axes={'sound': {1: 't'}, 'move': {1: 't'}})
    return out


def main():
    what, job = sys.argv[1], sys.argv[2]
    n = float(sys.argv[3]) if len(sys.argv) > 3 else 0
    if what == 'prepare':
        prepare(job, n or 60)
    elif what == 'train':
        {'face': train_face, 'motion': train_motion, 'voice': train_voice}[job](n or 10)
    else:
        r = {'face': test_face, 'motion': test_motion, 'voice': test_voice}[job]()
        json.dump(r, open(f'{OUT}/{job}_results.json', 'w'), indent=1)
        print(json.dumps(r, indent=1))


if __name__ == '__main__':
    main()
