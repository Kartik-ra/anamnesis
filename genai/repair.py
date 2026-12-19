"""Repair layer (PTCH): send real pixels only where the generator cannot draw.

LivePortrait knows faces, not hands: a hand in front of the face simply disappears from the generated video
(measured on test clip 1). Keyframe-based generative codecs share this weakness (Gemino, NSDI 2024, points it out);
pixel codecs have the opposite one (everything costs bits). The repair layer combines them:

  sender   : MediaPipe finds the stretches with hands; for each stretch, the region the hands move through is sent as a
             small low-resolution AV1 video (12.5 frames/s, 256 px on the long side, a target bit rate). No hands, no bits.
  receiver : upsamples the patch and pastes only the pixels that differ from the generated frame (difference-gated,
             feathered), so the sharp generated face stays and the real hands appear on top; when the hands cover most
             of the region, the whole region is real (no double heads). The mask costs 0 bits.

usage: python repair.py <run> [kbps=20]   -> <run>/clip.repaired.anam (clip.anam + PTCH), repair.json, scores
"""
import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

import aletheia
import photo

FPS = 25
SIZE = 512


def hand_boxes(frames_dir, T, step=2):
    """Per sampled frame: union box of the detected hands (pixels in the 512 crop) or None."""
    import mediapipe as mp
    out = {}
    for i in range(0, T, step):
        img = cv2.imread(os.path.join(frames_dir, f'{i:05d}.png'))
        aletheia.hands_in(img)  # creates the landmarker
        r = aletheia._hands.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        pts = [(p.x * SIZE, p.y * SIZE) for h in r.hand_landmarks for p in h]
        out[i] = (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)) if pts else None
    return out


def episodes(boxes, T, gap=12, pad=6, margin=0.25):
    """Stretches with hands (gaps under 0.5 s merged, 0.25 s padding) and the union box of each, with a margin."""
    hits = sorted(i for i, b in boxes.items() if b)
    eps = []
    for i in hits:
        if eps and i - eps[-1][1] <= gap:
            eps[-1][1] = i
        else:
            eps.append([i, i])
    out = []
    for s, e in eps:
        bs = [boxes[i] for i in boxes if s <= i <= e and boxes[i]]
        x0, y0 = min(b[0] for b in bs), min(b[1] for b in bs)
        x1, y1 = max(b[2] for b in bs), max(b[3] for b in bs)
        mx, my = (x1 - x0) * margin, (y1 - y0) * margin
        x0, y0 = int(max(0, x0 - mx)) // 16 * 16, int(max(0, y0 - my)) // 16 * 16
        x1, y1 = min(SIZE, int(x1 + mx + 15) // 16 * 16), min(SIZE, int(y1 + my + 15) // 16 * 16)
        out.append({'start': max(0, s - pad), 'end': min(T, e + pad + 1), 'box': [x0, y0, x1, y1]})
    return out


def encode_patch(frames, kbps, long_side=256):
    """Frames (n, h, w, 3) of the region, 12.5 frames/s -> AV1 bytes and the coded size."""
    h, w = frames.shape[1:3]
    s = long_side / max(h, w)
    W, H = max(16, int(w * s) // 2 * 2), max(16, int(h * s) // 2 * 2)
    small = np.array([cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) for f in frames])
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, 'p.ivf')
        base = [photo.FF, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '12.5',
                '-i', '-', '-c:v', 'libaom-av1', '-cpu-used', '4', '-b:v', f'{kbps}k', '-g', '9999', '-pix_fmt', 'yuv420p']
        for p in (1, 2):
            subprocess.run(base + ['-pass', str(p), '-passlogfile', os.path.join(d, 'log')] +
                           (['-f', 'null', os.devnull] if p == 1 else ['-f', 'ivf', out]),
                           input=small.tobytes(), check=True, cwd=d)
        return open(out, 'rb').read(), (W, H)


def decode_patch(data, W, H):
    p = subprocess.run([photo.FF, '-loglevel', 'error', '-f', 'ivf', '-i', '-', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                       input=data, capture_output=True, check=True)
    return np.frombuffer(p.stdout, np.uint8).reshape(-1, H, W, 3)


def paste(gen, patch_up, box):
    """Difference-gated, feathered paste: only where the real region differs from the generated one (the hands)."""
    x0, y0, x1, y1 = box
    g = gen[y0:y1, x0:x1].astype(np.float32)
    p = patch_up.astype(np.float32)
    d = np.abs(cv2.GaussianBlur(p, (0, 0), 4) - cv2.GaussianBlur(g, (0, 0), 4)).mean(2)
    m = (d > 28).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))   # drop thin edge misalignments
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.dilate(m, np.ones((21, 21), np.uint8)).astype(np.float32)
    if m.mean() > 0.3:  # hands cover much of the region: real pixels for all of it, no mixing (avoids double heads)
        m[:] = 1
    m = cv2.GaussianBlur(m, (0, 0), 6)[..., None]
    ramp = np.minimum.reduce(np.meshgrid(np.minimum(np.arange(x1 - x0), np.arange(x1 - x0)[::-1]),
                                         np.minimum(np.arange(y1 - y0), np.arange(y1 - y0)[::-1])))
    m = m * np.clip(ramp / 12.0, 0, 1)[..., None]  # fade out at the box edge
    out = gen.copy()
    out[y0:y1, x0:x1] = np.clip(g * (1 - m) + p * m, 0, 255).astype(np.uint8)
    return out


def main():
    run = sys.argv[1]
    kbps = float(sys.argv[2]) if len(sys.argv) > 2 else 20
    orig, gen = os.path.join(run, 'orig'), os.path.join(run, 'clip.anam.frames')
    T = len(os.listdir(gen))
    eps = episodes(hand_boxes(orig, T), T)
    out_dir = os.path.join(run, 'clip.repaired.frames')
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    for ep in eps:
        x0, y0, x1, y1 = ep['box']
        reg = np.array([cv2.imread(os.path.join(orig, f'{i:05d}.png'))[y0:y1, x0:x1] for i in range(ep['start'], ep['end'], 2)])
        data, (W, H) = encode_patch(reg, kbps)
        ep.update(bytes=len(data) + 20, size=[W, H], data=data)  # 20-byte header: start, end, box, size, length
        total += len(data) + 20
        dec = decode_patch(data, W, H)
        for i in range(ep['start'], ep['end']):
            up = cv2.resize(dec[min(len(dec) - 1, (i - ep['start']) // 2)], (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
            g = cv2.imread(os.path.join(gen, f'{i:05d}.png'))
            cv2.imwrite(os.path.join(out_dir, f'{i:05d}.png'), paste(g, up, ep['box']))
        print(f"hands {ep['start'] / FPS:5.1f}-{ep['end'] / FPS:5.1f} s  box {ep['box']}  {len(data):,} B", flush=True)
    covered = {i for ep in eps for i in range(ep['start'], ep['end'])}
    for i in range(T):  # frames without hands: the generated frame as it is
        if i not in covered:
            cv2.imwrite(os.path.join(out_dir, f'{i:05d}.png'), cv2.imread(os.path.join(gen, f'{i:05d}.png')))
    import anam
    anam.add_chunk(os.path.join(run, 'clip.anam'), os.path.join(run, 'clip.repaired.anam'), b'PTCH', anam.pack_patches(eps))
    for ep in eps:
        del ep['data']
    total += 2 + 8  # count field and chunk header
    dur = T / FPS
    res = {'episodes': eps, 'patch_bytes': total, 'added_kbps_avg': round(total * 8 / dur / 1000, 2),
           'kbps_while_hands': kbps, 'hand_seconds': round(len(covered) / FPS, 1), 'clip_seconds': round(dur, 1)}
    res.update(score(run, sorted(covered)))
    json.dump(res, open(os.path.join(run, 'repair.json'), 'w'), indent=1)
    print({k: v for k, v in res.items() if k != 'episodes'})


def score(run, frames):
    """On the frames with hands: LPIPS to the real frame, and whether a hand detector finds hands at all."""
    import lpips
    import torch
    net = lpips.LPIPS(net='alex', verbose=False).eval()
    rows = {'generated': [], 'repaired': []}
    found = {'real': 0, 'generated': 0, 'repaired': 0}
    sample = frames[::5]
    for i in sample:
        o = cv2.imread(os.path.join(run, 'orig', f'{i:05d}.png'))
        t = lambda x: torch.tensor(x[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
        for k, d in (('generated', 'clip.anam.frames'), ('repaired', 'clip.repaired.frames')):
            g = cv2.imread(os.path.join(run, d, f'{i:05d}.png'))
            with torch.no_grad():
                rows[k].append(float(net(t(o), t(g))))
            found[k] += aletheia.hands_in(g) > 0
        found['real'] += aletheia.hands_in(o) > 0
    n = len(sample)
    return {'lpips_on_hand_frames': {k: round(float(np.mean(v)), 4) for k, v in rows.items()},
            'hands_detected_pct': {k: round(100 * v / n, 1) for k, v in found.items()}, 'scored_frames': n}


if __name__ == '__main__':
    main()
