# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Stage 1: read a clip, crop the face square (fixed for the whole clip, like a call frame),
extract LivePortrait motion for every frame. Saves crops (512) and motion to <out>/.
usage: python extract.py <video> <out_dir> [seconds] [fps]"""
import os
import sys
import time
import cv2
import numpy as np
from lp import LivePortrait

video, out = sys.argv[1], sys.argv[2]
seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
FPS = float(sys.argv[4]) if len(sys.argv) > 4 else 25
os.makedirs(os.path.join(out, 'orig'), exist_ok=True)



def frames_at(path):
    """Yield frames at exactly FPS, one at a time: the source frame on screen at each tick. A slower source repeats
    frames, a faster one skips some, so the picture always keeps pace with the sound."""
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    sent, k = 0, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        end = (k + 1) / src_fps  # this frame is on screen until `end`
        while sent / FPS < min(end, seconds) - 1e-6:
            yield f
            sent += 1
        k += 1
        if end >= seconds:
            break
    cap.release()


# Face box: median over the first 3 s of a frontal-face detector, then a square of
# 2.4x the face, moved up a little (LivePortrait's own crop convention: scale 2.3, vy -0.125).
det = cv2.FaceDetectorYN.create(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'face_detection_yunet_2023mar.onnx'), '', (320, 320), 0.8)
boxes, shape = [], None
for i, f in enumerate(frames_at(video)):
    shape = f.shape
    if i >= FPS * 3 or (i >= FPS and boxes):  # the first second is enough once a face was found
        break
    small = cv2.resize(f, None, fx=0.5, fy=0.5)
    det.setInputSize((small.shape[1], small.shape[0]))
    _, r = det.detect(small)
    if r is not None and len(r):
        x, y, w, h = max(r[:, :4], key=lambda b: b[2] * b[3]) * 2
        boxes.append((x + w / 2, y + h / 2, w))
if shape is None:
    sys.exit(f'no video frames could be read from {video}')
if not boxes:
    sys.exit(f'no face found in the first 3 s of {video}')
cx, cy, w = np.median(np.array(boxes), axis=0)
side = int(w * 2.4)
cy = cy - 0.06 * side
H, W = shape[:2]
side = min(side, W, H)
x0 = int(np.clip(cx - side / 2, 0, W - side))
y0 = int(np.clip(cy - side / 2, 0, H - side))
print('crop', x0, y0, side)

lp = LivePortrait(encoder_only=True)
vals = []
t0 = time.time()
for i, f in enumerate(frames_at(video)):
    crop = cv2.cvtColor(f[y0:y0 + side, x0:x0 + side], cv2.COLOR_BGR2RGB)
    c512 = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(out, 'orig', f'{i:05d}.png'), cv2.cvtColor(c512, cv2.COLOR_RGB2BGR))
    v, kp = lp.extract(cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA))
    vals.append(v)
vals = np.array(vals)
np.save(os.path.join(out, 'motion.npy'), vals)
print('extract ms/frame', round((time.time() - t0) / len(vals) * 1000))
names = ['pitch', 'yaw', 'roll', 'tx', 'ty', 'scale']
for j, n in enumerate(names):
    print(n, 'min %.3f max %.3f std %.4f' % (vals[:, j].min(), vals[:, j].max(), vals[:, j].std()))
e = vals[:, 6:]
print('exp min %.3f max %.3f, per-channel std median %.4f max %.4f' % (e.min(), e.max(), np.median(e.std(0)), e.std(0).max()))
