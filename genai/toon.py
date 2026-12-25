# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Film-style cartoon portrait of the caller, made on the caller's own device.

A local image model (SD-Turbo, image-to-image) repaints one key photo as an animated-film character while
keeping its layout: the face, eyes and mouth stay where they were, so the same motion numbers that drive the
real face drive the cartoon too. The cartoon then replaces the key photo; nothing else in the codec changes.

usage (audio venv):
    python toon.py image <in.jpg|png> <out.png> [--strength 0.55] [--seed 0] [--hint "..."]
    python toon.py serve [port]      # local helper for the live app: POST a JPEG to /toon, get a PNG back

The helper listens on 127.0.0.1 only. Pictures are processed in memory and never written to disk.
"""
import io
import json
import os
import sys
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

MODEL = 'stabilityai/sd-turbo'
STYLE = ('pixar 3d cartoon character, disney animated movie still, cute stylized cartoon face, big round expressive '
         'eyes, small nose, smooth soft clay skin, stylized glossy hair, soft studio lighting, blurred background, '
         'plain light studio background, render, high detail')
_pipe = None
_fast = None
_seg = None
_busy = threading.Lock()  # one picture at a time; extra requests are refused, not queued


def pipe():
    global _pipe
    if _pipe is None:
        import torch
        from diffusers import AutoPipelineForImage2Image
        torch.set_num_threads(max(1, os.cpu_count() - 2))
        _pipe = AutoPipelineForImage2Image.from_pretrained(MODEL, variant='fp16', torch_dtype=torch.float16)
        _pipe = _pipe.to(torch.float32)  # CPU runs in float32
        _pipe.set_progress_bar_config(disable=True)
    return _pipe


def fast_pipe():
    """The same model with a tiny picture decoder (TAESD, 10 MB): one live cartoon in ~9 s instead of ~35 s
    on a laptop CPU, with almost the same look. Used by the live call; offline videos keep the full decoder."""
    global _fast
    if _fast is None:
        import torch
        from diffusers import AutoencoderTiny, AutoPipelineForImage2Image
        tiny = AutoencoderTiny.from_pretrained('madebyollin/taesd', torch_dtype=torch.float32)
        _fast = AutoPipelineForImage2Image.from_pipe(pipe(), vae=tiny)
        _fast.set_progress_bar_config(disable=True)
    return _fast


SEG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'live', 'public', 'models', 'selfie_segmenter.tflite')


def plain_background(img):
    """Replace the room with a soft plain backdrop (the person kept), so the image model draws only the person
    and the room never reaches the cartoon."""
    import cv2
    import mediapipe as mp
    a = np.array(img.convert('RGB'))
    global _seg
    if _seg is None:  # made once: starting the segmenter costs seconds
        opts = mp.tasks.vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=SEG), output_confidence_masks=True)
        _seg = mp.tasks.vision.ImageSegmenter.create_from_options(opts)
    m = _seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=a)).confidence_masks[0].numpy_view().astype(np.float32)
    if m[m.shape[0] // 2, m.shape[1] // 2] < 0.5:
        m = 1 - m
    m = cv2.GaussianBlur(m, (0, 0), 3)[..., None]
    h = a.shape[0]
    grad = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    bg = (np.array([236, 231, 218], np.float32) * (1 - grad) + np.array([196, 214, 204], np.float32) * grad)
    bg = np.broadcast_to(bg, a.shape)
    return Image.fromarray((a * m + bg * (1 - m)).astype(np.uint8))


def stylise(img, strength=0.62, seed=0, hint='', steps=4, plain=True, fast=False):
    """PIL RGB image -> film-style PIL RGB image of the same size."""
    import torch
    w, h = img.size
    if plain:
        img = plain_background(img)
    # Keep the picture's shape (no squashing): long side 512, both sides a multiple of 8.
    k = 512 / max(w, h)
    x = img.convert('RGB').resize((max(8, round(w * k / 8) * 8), max(8, round(h * k / 8) * 8)), Image.LANCZOS)
    prompt = STYLE + (', ' + hint if hint else '')
    g = torch.Generator().manual_seed(seed)
    out = (fast_pipe() if fast else pipe())(prompt=prompt, image=x, strength=strength, num_inference_steps=steps,
                 guidance_scale=0.0, generator=g).images[0]
    return out.resize((w, h), Image.LANCZOS)


class Handler(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'POST, GET, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, X-Hint')

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        self.send_response(200)
        self._cors()
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps({'ok': True, 'model': MODEL}).encode())

    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0))
        if self.path != '/toon' or n <= 0 or n > 8_000_000:
            self.send_response(400)
            self._cors()
            self.end_headers()
            return
        data = self.rfile.read(n)
        if not _busy.acquire(blocking=False):
            self.send_response(429)
            self._cors()
            self.end_headers()
            return
        try:
            img = Image.open(io.BytesIO(data)).convert('RGB')
            t = time.time()
            out = stylise(img, hint=self.headers.get('X-Hint', '')[:200], steps=2, fast=True)
        finally:
            _busy.release()
        buf = io.BytesIO()
        out.save(buf, 'PNG')
        self.send_response(200)
        self._cors()
        self.send_header('Content-Type', 'image/png')
        self.send_header('X-Seconds', f'{time.time() - t:.1f}')
        self.end_headers()
        self.wfile.write(buf.getvalue())

    def log_message(self, fmt, *args):
        sys.stderr.write('toon: ' + fmt % args + '\n')


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    if sys.argv[1] == 'serve':
        port = int(sys.argv[2]) if len(sys.argv) > 2 else 8790
        fast_pipe()
        stylise(Image.new('RGB', (320, 240), (200, 180, 160)), steps=2, fast=True)  # warm up (first run is slow)
        print(f'toon helper ready on http://127.0.0.1:{port}', flush=True)
        ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()
    elif sys.argv[1] == 'image':
        args = sys.argv[2:]
        opt = {'--strength': 0.62, '--seed': 0, '--hint': ''}
        pos = []
        i = 0
        while i < len(args):
            if args[i] in opt:
                opt[args[i]] = type(opt[args[i]])(args[i + 1])
                i += 2
            else:
                pos.append(args[i])
                i += 1
        t = time.time()
        out = stylise(Image.open(pos[0]), strength=opt['--strength'], seed=opt['--seed'], hint=opt['--hint'])
        out.save(pos[1])
        print(f'{pos[1]} in {time.time() - t:.1f} s')


if __name__ == '__main__':
    main()
