# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Does blurring the background help? Measured on our own clips, locally.

For each clip the person is segmented in every frame (MediaPipe selfie segmenter, the same model
the live app uses) and the background is blurred. Then:

  1. key photo: JPEG size (quality 80) of the first frame, sharp vs blurred background;
  2. constant quality: H.264 file size at CRF 30, sharp vs blurred (same quality setting);
  3. constant rate: H.264 at a fixed 120 kb/s, PSNR of the person's core (mask > 0.9) against
     each encode's own input, sharp vs blurred (where the saved bits go).

Usage: genai/.venv-audio/Scripts/python.exe genai/blur_bench.py [clips...]
Writes genai/runs/blur_bench.json.
"""
import json
import os
import subprocess
import sys
import tempfile

import cv2
import imageio_ffmpeg
import mediapipe as mp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEG = os.path.join(ROOT, 'live', 'public', 'models', 'selfie_segmenter.tflite')
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SECONDS = 20
W = 640


def read_frames(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    while len(frames) < SECONDS * fps:
        ok, f = cap.read()
        if not ok:
            break
        h = round(f.shape[0] * W / f.shape[1] / 2) * 2
        frames.append(cv2.resize(f, (W, h), interpolation=cv2.INTER_AREA))
    return frames, fps


def masks_for(frames):
    opts = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=SEG), output_confidence_masks=True)
    out = []
    with mp.tasks.vision.ImageSegmenter.create_from_options(opts) as seg:
        for f in frames:
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            m = seg.segment(img).confidence_masks[0].numpy_view().astype(np.float32)
            # Some versions report background confidence: make the person high at the centre.
            if m[m.shape[0] // 2, m.shape[1] // 2] < 0.5:
                m = 1 - m
            out.append(cv2.GaussianBlur(m, (0, 0), 2))
    return out


def blur_bg(f, m, px=16):
    b = cv2.GaussianBlur(f, (0, 0), px)
    a = m[..., None]
    return (f * a + b * (1 - a)).astype(np.uint8)


def encode(frames, fps, args):
    h, w = frames[0].shape[:2]
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, 'o.mp4')
        p = subprocess.Popen([FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                              '-s', f'{w}x{h}', '-r', str(fps), '-i', '-', '-an', '-c:v', 'libx264',
                              '-preset', 'medium', '-pix_fmt', 'yuv420p', *args, out], stdin=subprocess.PIPE)
        for f in frames:
            p.stdin.write(f.tobytes())
        p.stdin.close()
        p.wait()
        size = os.path.getsize(out)
        cap = cv2.VideoCapture(out)
        dec = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            dec.append(f)
        cap.release()
    return size, dec


def person_psnr(ref, dec, masks):
    se, n = 0.0, 0.0
    for r, d, m in zip(ref, dec, masks):
        sel = m > 0.9  # the person's core, away from the blended edge
        diff = (r.astype(np.float32) - d.astype(np.float32))[sel]
        se += float((diff ** 2).sum())
        n += diff.size
    return 10 * np.log10(255 ** 2 / (se / n))


def main():
    clips = sys.argv[1:] or [os.path.join(ROOT, 'live', 'public', 'test', c) for c in ('talk.mp4', 'me.mp4', 'me2.mp4')]
    results = {}
    for path in clips:
        name = os.path.basename(path)
        frames, fps = read_frames(path)
        masks = masks_for(frames)
        blurred = [blur_bg(f, m) for f, m in zip(frames, masks)]
        dur = len(frames) / fps
        r = {'frames': len(frames), 'seconds': round(dur, 1), 'person_area_pct': round(100 * float(np.mean([m.mean() for m in masks])), 1)}
        jp = [len(cv2.imencode('.jpg', x[0], [cv2.IMWRITE_JPEG_QUALITY, 80])[1]) for x in (frames, blurred)]
        r['key_photo_bytes'] = {'sharp': jp[0], 'blurred': jp[1], 'saving_pct': round(100 * (1 - jp[1] / jp[0]), 1)}
        sz = [encode(x, fps, ['-crf', '30'])[0] for x in (frames, blurred)]
        r['h264_crf30_kbps'] = {'sharp': round(sz[0] * 8 / dur / 1000, 1), 'blurred': round(sz[1] * 8 / dur / 1000, 1),
                                'saving_pct': round(100 * (1 - sz[1] / sz[0]), 1)}
        cr = []
        for x in (frames, blurred):
            size, dec = encode(x, fps, ['-b:v', '120k', '-maxrate', '120k', '-bufsize', '240k'])
            cr.append((size * 8 / dur / 1000, person_psnr(x, dec, masks)))  # against its own input
        r['h264_120k_person_psnr_db'] = {'sharp': round(cr[0][1], 2), 'blurred': round(cr[1][1], 2),
                                         'kbps': [round(cr[0][0], 1), round(cr[1][0], 1)]}
        results[name] = r
        print(name, json.dumps(r))
    os.makedirs(os.path.join(ROOT, 'genai', 'runs'), exist_ok=True)
    with open(os.path.join(ROOT, 'genai', 'runs', 'blur_bench.json'), 'w') as f:
        json.dump(results, f, indent=1)


if __name__ == '__main__':
    main()
