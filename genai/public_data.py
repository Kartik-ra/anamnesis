# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Public talking-head data (RAVDESS, CC BY-NC-SA 4.0: 24 professional actors, frontal, 720p, emotional speech).

Turns each clip into what Anamnesis sends: a fixed face crop per clip and LivePortrait's 69 motion numbers per frame
at 25 frames/s. Runs on a GPU box (Kaggle / Colab); nothing from the team's own recordings is used.

  motion  : all speech clips of the given actors -> <out>/motion.npz  {clip name: (T, 69) float32}
  calls   : for test actors, one ~30 s "call" per actor (8 emotions of statement 1, one after another, one fixed
            crop) -> <out>/calls/<actor>.npz with the 512x512 frames (uint8) and the motion

usage: python public_data.py motion <ravdess_root> <out> 1-20
       python public_data.py calls  <ravdess_root> <out> 21-24
Livingstone & Russo (2018), PLoS ONE 13(5): e0196391.
"""
import glob
import os
import re
import sys
import time

import cv2
import numpy as np

from lp import LivePortrait

FPS = 25
HERE = os.path.dirname(os.path.abspath(__file__))


def clips(root, actors, pattern=r'01-01-0[1-8]-0[12]-0[12]-0[12]'):
    """Audio-video speech clips (modality 01, vocal channel 01) of the given actors, sorted."""
    out = []
    for p in glob.glob(os.path.join(root, '**', '*.mp4'), recursive=True):
        m = re.match(rf'({pattern})-(\d\d)\.mp4$', os.path.basename(p))
        if m and int(m.group(2)) in actors:
            out.append(p)
    one = {}
    for p in sorted(out):  # the same clip can sit in two folders of a dataset: keep one copy per file name
        one.setdefault(os.path.basename(p), p)
    return [one[k] for k in sorted(one)]


def read(path):
    """Frames resampled to 25 frames/s (nearest earlier frame)."""
    cap = cv2.VideoCapture(path)
    src = cap.get(cv2.CAP_PROP_FPS) or 30
    frames, k = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        while len(frames) <= int(k / src * FPS + 1e-6):
            frames.append(f)
        k += 1
    return frames


class Cropper:
    """The same square crop as extract.py: median face box over the first second, 2.4x the face, raised a little."""

    def __init__(self):
        self.det = cv2.FaceDetectorYN.create(os.path.join(HERE, 'models', 'face_detection_yunet_2023mar.onnx'), '',
                                             (320, 320), 0.8)

    def box(self, frames):
        boxes = []
        for f in frames[:FPS]:
            small = cv2.resize(f, None, fx=0.5, fy=0.5)
            self.det.setInputSize((small.shape[1], small.shape[0]))
            _, r = self.det.detect(small)
            if r is not None and len(r):
                x, y, w, h = max(r[:, :4], key=lambda b: b[2] * b[3]) * 2
                boxes.append((x + w / 2, y + h / 2, w))
        if not boxes:
            return None
        cx, cy, w = np.median(np.array(boxes), axis=0)
        side = int(w * 2.4)
        cy -= 0.06 * side
        H, W = frames[0].shape[:2]
        side = min(side, W, H)
        return int(np.clip(cx - side / 2, 0, W - side)), int(np.clip(cy - side / 2, 0, H - side)), side


def crop(f, b, size):
    x0, y0, s = b
    return cv2.resize(f[y0:y0 + s, x0:x0 + s], (size, size), interpolation=cv2.INTER_AREA)


def motion_of(lp, frames, b):
    return np.array([lp.extract(cv2.cvtColor(crop(f, b, 256), cv2.COLOR_BGR2RGB))[0] for f in frames], np.float32)


def actors_arg(s):
    a, b = s.split('-')
    return set(range(int(a), int(b) + 1))


def main():
    mode, root, out, act = sys.argv[1], sys.argv[2], sys.argv[3], actors_arg(sys.argv[4])
    os.makedirs(out, exist_ok=True)
    lp, cr = LivePortrait(), Cropper()
    t0 = time.time()
    if mode == 'motion':
        paths = clips(root, act)
        print(len(paths), 'clips', flush=True)
        data = {}
        for i, p in enumerate(paths):
            fr = read(p)
            b = cr.box(fr)
            if b is None:
                continue
            data[os.path.basename(p)[:-4]] = motion_of(lp, fr, b)
            if i % 50 == 0:
                n = sum(len(v) for v in data.values())
                print(f'{i}/{len(paths)} clips, {n} frames, {time.time() - t0:.0f} s', flush=True)
        np.savez_compressed(os.path.join(out, 'motion.npz'), **data)
        print('frames', sum(len(v) for v in data.values()), 'clips', len(data))
    else:
        os.makedirs(os.path.join(out, 'calls'), exist_ok=True)
        for a in sorted(act):
            paths = clips(root, {a}, pattern=r'01-01-0[1-8]-01-01-01')  # 8 emotions, statement 1, normal intensity
            frames = [f for p in paths for f in read(p)]
            b = cr.box(frames)
            crops = np.array([crop(f, b, 512) for f in frames], np.uint8)
            mo = motion_of(lp, frames, b)
            np.savez(os.path.join(out, 'calls', f'actor{a:02d}.npz'), frames=crops, motion=mo)
            print(f'actor {a}: {len(paths)} clips, {len(frames)} frames ({len(frames) / FPS:.1f} s), crop {b}', flush=True)


if __name__ == '__main__':
    main()
