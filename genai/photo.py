# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Key photos as AV1 still pictures.

The generator reads its source photo at 256x256, so a larger photo only spends bytes: 256 px at crf 17 (9.5 kB on the
talking clip) scores the same as the 512 px at crf 28 (13.1 kB) used before. Full colour resolution (4:4:4) matters."""
import os
import subprocess
import tempfile

import cv2
import imageio_ffmpeg
import numpy as np

FF = os.environ.get('ANAM_FFMPEG') or imageio_ffmpeg.get_ffmpeg_exe()  # any ffmpeg with libaom-av1


def encode_still(bgr, crf=17, size=256):
    if bgr.shape[:2] != (size, size):
        bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    h, w = bgr.shape[:2]
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, 'k.ivf')
        subprocess.run([FF, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-i', '-',
                        '-c:v', 'libaom-av1', '-still-picture', '1', '-crf', str(crf), '-cpu-used', '4',
                        '-pix_fmt', 'yuv444p', '-f', 'ivf', out], input=np.ascontiguousarray(bgr).tobytes(), check=True)
        return open(out, 'rb').read()


def decode_still(data):
    p = subprocess.run([FF, '-loglevel', 'error', '-f', 'ivf', '-i', '-', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                       input=data, capture_output=True, check=True)
    side = round((len(p.stdout) / 3) ** 0.5)  # key photos are square
    return np.frombuffer(p.stdout, np.uint8).reshape(side, side, 3).copy()
