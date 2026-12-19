"""Key photos as AV1 still pictures: ~5 kB for a 512x512 photo (JPEG q85 needs ~26 kB)."""
import os
import subprocess
import tempfile

import imageio_ffmpeg
import numpy as np

FF = os.environ.get('ANAM_FFMPEG') or imageio_ffmpeg.get_ffmpeg_exe()  # any ffmpeg with libaom-av1


def encode_still(bgr, crf=28):
    h, w = bgr.shape[:2]
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, 'k.ivf')
        subprocess.run([FF, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-i', '-',
                        '-c:v', 'libaom-av1', '-still-picture', '1', '-crf', str(crf), '-cpu-used', '4',
                        '-pix_fmt', 'yuv444p', '-f', 'ivf', out], input=np.ascontiguousarray(bgr).tobytes(), check=True)
        return open(out, 'rb').read()


def decode_still(data, size=512):
    p = subprocess.run([FF, '-loglevel', 'error', '-f', 'ivf', '-i', '-', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                       input=data, capture_output=True, check=True)
    return np.frombuffer(p.stdout, np.uint8).reshape(size, size, 3).copy()
