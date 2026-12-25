# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Stage 3: the honest comparison video.
Left: the original camera. Middle: Anamnesis (AI-generated from one photo + motion stream).
Right: AV1, the best standard video codec, given the SAME total bytes Anamnesis used
(motion stream + the one photo), in the mode a live call must use: real-time, constant
bitrate, a keyframe every 3 s (so a receiver can join or recover, like Anamnesis's refresh).
usage: python compose.py <run_dir> [--offline] [--anam [--file=clip.v2p.anam] [--ask=<kb/s the kept AV1 file was asked for>]]
  --offline: two-pass, AV1's best case
  --anam: compare against run_dir/clip.anam; AV1 gets all of its non-voice bytes, the soundtrack is the decoded voice"""
import os
import sys
import json
import subprocess
import cv2
import numpy as np
import imageio_ffmpeg

FF = imageio_ffmpeg.get_ffmpeg_exe()
run = sys.argv[1]
fps = 25
use_anam = '--anam' in sys.argv  # compare against a .anam file (photos + motion + voice + words + events)
sound = None
if use_anam:
    import anam
    apath = os.path.join(run, next((x[7:] for x in sys.argv if x.startswith('--file=')), 'clip.anam'))
    a = anam.read(apath)
    n = a['META']['frames']
    dur = n / fps
    total = os.path.getsize(apath)
    voice = len(a.get('VOIC', b''))
    budget = (total - voice) * 8 / dur  # AV1 video gets every byte Anamnesis spent on the picture (and words/events)
    gen_dir = apath + '.frames'
    info = {'frames': n, 'anam_bytes': total, 'anam_voice_bytes': voice, 'anam_bps': total * 8 / dur}
    wav = apath[:-5] + '.decoded.wav'
    sound = wav if os.path.exists(wav) else None
    print(f"Anamnesis: {total / 1000:.1f} kB in all = {total * 8 / dur / 1000:.2f} kb/s; "
          f"picture share {budget / 1000:.2f} kb/s goes to AV1; voice {voice * 8 / dur / 1000:.2f} kb/s")
else:
    info = json.load(open(os.path.join(run, 'info.json')))
    n = info['frames']
    dur = n / fps
    total_bits = info['motion_bps'] * dur + info['source_jpeg_bytes'] * 8
    budget = total_bits / dur  # bits per second AV1 may use: everything Anamnesis sent, photo included
    gen_dir = os.path.join(run, 'gen')
    print(f"Anamnesis: motion {info['motion_bps'] / 1000:.2f} kb/s + photo {info['source_jpeg_bytes'] / 1000:.1f} kB "
          f"= {budget / 1000:.2f} kb/s averaged over {dur:.0f} s")

orig = os.path.join(run, 'orig', '%05d.png')
offline = '--offline' in sys.argv
av1 = os.path.join(run, 'av1_offline.mkv' if offline else 'av1_realtime.mkv')
if not os.path.exists(av1):
    common = [FF, '-y', '-hide_banner', '-loglevel', 'error', '-framerate', str(fps), '-i', orig,
              '-frames:v', str(n), '-c:v', 'libaom-av1', '-b:v', str(int(budget)), '-row-mt', '1', '-pix_fmt', 'yuv420p']
    if offline:
        plog = os.path.join(run, 'av1pass')
        common += ['-cpu-used', '6']
        subprocess.run(common + ['-pass', '1', '-passlogfile', plog, '-f', 'null', 'NUL'], check=True)
        subprocess.run(common + ['-pass', '2', '-passlogfile', plog, av1], check=True)
    else:
        subprocess.run(common + ['-usage', 'realtime', '-cpu-used', '7', '-lag-in-frames', '0',
                                 '-minrate', str(int(budget)), '-maxrate', str(int(budget)), '-bufsize', str(int(2 * budget)),
                                 '-g', str(3 * fps), av1], check=True)
real_av1 = os.path.getsize(av1) * 8 / dur
budget = next((1000 * float(x[6:]) for x in sys.argv if x.startswith('--ask=')), budget)  # an AV1 file kept from an earlier run: what it was asked for
print(f'AV1 file: {real_av1 / 1000:.2f} kb/s')

# Decode AV1 to raw frames.
p = subprocess.run([FF, '-hide_banner', '-loglevel', 'error', '-i', av1, '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                   capture_output=True, check=True)
av1f = np.frombuffer(p.stdout, np.uint8).reshape(-1, 512, 512, 3)

S = 512
out = os.path.join(run, 'comparison_offline.mp4' if offline else 'comparison.mp4')
aud = ['-i', sound, '-map', '0:v', '-map', '1:a', '-c:a', 'aac', '-b:a', '128k', '-shortest'] if sound else []
w = subprocess.Popen([FF, '-y', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                      '-s', f'{3 * S + 40}x{S + 110}', '-r', str(fps), '-i', '-'] + aud + ['-c:v', 'libx264', '-crf', '16',
                      '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
mid = (f"{info['anam_bps'] / 1000:.1f} kb/s all-in, voice included" if use_anam
       else f"{info['motion_bps'] / 1000:.1f} kb/s motion + 1 photo")
labels = [('Original camera', 'not sent', (200, 200, 200)),
          ('Anamnesis (GenAI decoder)', mid, (150, 230, 60)),
          (('AV1, same total bytes' if real_av1 < 1.15 * budget else f'AV1, asked for {budget / 1000:.1f} kb/s'),
           f'{real_av1 / 1000:.1f} kb/s' + (f' used ({real_av1 / budget:.1f}x the bits), ' if real_av1 >= 1.15 * budget else ', ')
           + ('two-pass (offline best case)' if offline else 'real-time call mode'), (60, 140, 255))]


def text(img, s, xy, scale, col, th=1):
    # Outline drawn at the same thickness, shifted by a pixel: a thicker stroke would also be spaced wider and drift.
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 2)):
        cv2.putText(img, s, (xy[0] + dx, xy[1] + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


for i in range(n):
    canvas = np.full((S + 110, 3 * S + 40, 3), 18, np.uint8)
    imgs = [cv2.imread(os.path.join(run, 'orig', f'{i:05d}.png')),
            cv2.imread(os.path.join(gen_dir, f'{i:05d}.png')),
            av1f[min(i, len(av1f) - 1)]]
    for k, im in enumerate(imgs):
        x = 10 + k * (S + 10)
        canvas[70:70 + S, x:x + S] = im
        text(canvas, labels[k][0], (x, 32), 0.8, labels[k][2], 2)
        text(canvas, labels[k][1], (x, 58), 0.6, labels[k][2], 1)
    text(canvas, f'{i / fps:5.1f} s', (10, S + 100), 0.55, (160, 160, 160))
    w.stdin.write(canvas.tobytes())
w.stdin.close()
w.wait()
json.dump({**info, 'av1_bps': real_av1, 'total_budget_bps': budget},
          open(os.path.join(run, 'compare.json' if use_anam else 'info.json'), 'w'), indent=1)
print('wrote', out)
