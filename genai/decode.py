# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Eikon, the semantic decoder: one .anam file -> a playable video with voice and captions.
It opens nothing but the .anam file (and the model weights).

  picture: LivePortrait paints every frame from the current key photo + that frame's 69 motion numbers;
           when a new key photo starts, the old and new paintings are cross-faded over 0.5 s
  voice:   Mimi regenerates the speech waveform from the voice tokens
  words:   become soft captions (.srt inside the mp4)

usage (audio venv):  .venv-audio/Scripts/python decode.py <file.anam> [--frames DIR] [--check N]
  --frames DIR  where generated frames are kept (resumable); default <file>.frames
  --check N     re-generate N random frames and compare with the ones in DIR (proves a cache is genuine)"""
import os
import subprocess
import sys
import time

import cv2
import imageio_ffmpeg
import numpy as np

import anam

FF = imageio_ffmpeg.get_ffmpeg_exe()


def srt(words, path, max_words=7):
    def ts(t):
        return f'{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{int(t % 60):02d},{int(t * 1000 % 1000):03d}'
    lines, cur = [], []
    for w in words:
        if cur and (len(cur) >= max_words or w['t0'] - cur[-1]['t1'] > 0.6):
            lines.append(cur)
            cur = []
        cur.append(w)
    if cur:
        lines.append(cur)
    with open(path, 'w', encoding='utf-8') as f:
        for i, l in enumerate(lines, 1):
            f.write(f"{i}\n{ts(l[0]['t0'])} --> {ts(max(l[-1]['t1'], l[0]['t0'] + 0.8))}\n{' '.join(w['w'] for w in l)}\n\n")

_dis = None


def morph(a, b, t):
    """Blend render a (old key) into render b (new key) at weight t without ghosting:
    dense optical flow pulls each picture onto the other before the blend."""
    global _dis
    if _dis is None:
        _dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ga = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    f_ab = _dis.calc(ga, gb, None)  # a(x) ~ b(x + f_ab)
    f_ba = _dis.calc(gb, ga, None)  # b(x) ~ a(x + f_ba)
    h, w = ga.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    a_t = cv2.remap(a, gx + t * f_ba[..., 0], gy + t * f_ba[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    b_t = cv2.remap(b, gx + (1 - t) * f_ab[..., 0], gy + (1 - t) * f_ab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return (1 - t) * a_t + t * b_t


def main():
    path = sys.argv[1]
    frames_dir = sys.argv[sys.argv.index('--frames') + 1] if '--frames' in sys.argv else path + '.frames'
    check = int(sys.argv[sys.argv.index('--check') + 1]) if '--check' in sys.argv else 0
    a = anam.read(path)
    m = a['META']
    n, fps = m['frames'], m['fps']
    vals = anam.motion_values(a)
    import photo
    prof = {}
    from lp import LivePortrait
    lp = LivePortrait()
    starts, states = [], []
    for f, data in a['PHOT']:
        img = cv2.cvtColor(photo.decode_still(data), cv2.COLOR_BGR2RGB)
        lp.set_source(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA))
        starts.append(f)
        states.append(lp.source_state())
    XF = fps // 2  # cross-fade length in frames

    def paint(i):
        k = max(j for j, f in enumerate(starts) if f <= i)
        lp.use_state(states[k])
        img = lp.render(vals[i]).astype(np.float32)
        if k > 0 and i - starts[k] < XF:
            a_ = (i - starts[k] + 1) / (XF + 1)
            a_ = a_ * a_ * (3 - 2 * a_)  # smoothstep
            lp.use_state(states[k - 1])
            img = morph(lp.render(vals[i]).astype(np.float32), img, a_)
        return np.clip(img + 0.5, 0, 255).astype(np.uint8)
    os.makedirs(frames_dir, exist_ok=True)
    if check:
        rng = np.random.default_rng(0)
        diffs = []
        for i in sorted(rng.choice(n, check, replace=False)):
            cached = cv2.imread(os.path.join(frames_dir, f'{i:05d}.png'))
            fresh = cv2.cvtColor(paint(i), cv2.COLOR_RGB2BGR)
            diffs.append(float(np.abs(cached.astype(int) - fresh).mean()) if cached is not None else -1)
        print('cache check, mean abs pixel difference per frame:', [round(d, 2) for d in diffs])
    t0, done = time.time(), 0
    for i in range(n):
        p = os.path.join(frames_dir, f'{i:05d}.png')
        if not os.path.exists(p):
            cv2.imwrite(p, cv2.cvtColor(paint(i), cv2.COLOR_RGB2BGR))
            done += 1
            if done % 25 == 0:
                el = time.time() - t0
                print(f'{i + 1}/{n} frames, {el / done:.2f} s/frame', flush=True)
    if done:
        prof['video_s_per_frame'] = (time.time() - t0) / done

    out_frames = frames_dir
    if 'PTCH' in a:  # repair layer: real pixels where the generator cannot draw (hands), pasted on the generated frames
        import repair
        out_frames = frames_dir.rstrip('/\\') + '.repaired'
        os.makedirs(out_frames, exist_ok=True)
        eps = {i: e for e in a['PTCH'] for i in range(e['start'], e['end'])}
        dec = {id(e): repair.decode_patch(e['data'], *e['size']) for e in a['PTCH']}
        for i in range(n):
            g = cv2.imread(os.path.join(frames_dir, f'{i:05d}.png'))
            if i in eps:
                e = eps[i]
                x0, y0, x1, y1 = e['box']
                d = dec[id(e)]
                up = cv2.resize(d[min(len(d) - 1, (i - e['start']) // 2)], (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
                g = repair.paste(g, up, e['box'])
            cv2.imwrite(os.path.join(out_frames, f'{i:05d}.png'), g)
        prof['repaired_frames'] = len(eps)
    base = os.path.splitext(path)[0]
    args = [FF, '-y', '-hide_banner', '-loglevel', 'error', '-framerate', str(fps), '-i', os.path.join(out_frames, '%05d.png')]
    maps = ['-map', '0:v']
    if 'VOIC' in a:
        import soundfile as sf
        from audio import Voice
        v = m['voice']
        t = time.time()
        codes = anam.voice_codes(a)
        wav = Voice().decode(codes)[: int(n / fps * v['sr'])]
        prof['voice_decode_s'] = time.time() - t
        sf.write(base + '.decoded.wav', wav, v['sr'])
        args += ['-i', base + '.decoded.wav']
        maps += ['-map', '1:a']
    if 'WORD' in a and a['WORD']['words']:
        srt(a['WORD']['words'], base + '.srt')
        args += ['-i', base + '.srt']
        maps += ['-map', f'{len(maps) // 2}:s']
    out = base + '.decoded.mp4'
    subprocess.run(args + maps + ['-frames:v', str(n), '-c:v', 'libx264', '-crf', '17', '-pix_fmt', 'yuv420p',
                                  '-c:a', 'aac', '-b:a', '128k', '-c:s', 'mov_text', out], check=True)
    print('wrote', out, prof)


if __name__ == '__main__':
    main()
