# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Cut matched segments (original vs Anamnesis) for the blind "which one is real?" test in the app.
usage: python make_blind.py <run_dir>[/file.anam] <start_s> <len_s> [<start_s> <len_s> ...]
writes live/public/blind/<run>_<start>_{a,b}.mp4 and updates live/public/blind/manifest.json
The original segment uses the original camera crop + original sound; the Anamnesis segment uses
only what was decoded from the .anam file (generated frames + regenerated voice)."""
import json
import os
import random
import subprocess
import sys

import imageio_ffmpeg

FF = imageio_ffmpeg.get_ffmpeg_exe()
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'live', 'public', 'blind')
os.makedirs(OUT, exist_ok=True)
run, FILE = os.path.split(sys.argv[1]) if sys.argv[1].endswith('.anam') else (sys.argv[1], 'clip.anam')
name = os.path.basename(os.path.normpath(run))
import anam
anam_bytes = os.path.getsize(os.path.join(run, FILE))
dur_all = anam.read(os.path.join(run, FILE))['META']['frames'] / 25
man_path = os.path.join(OUT, 'manifest.json')
manifest = json.load(open(man_path)) if os.path.exists(man_path) else []
segs = list(map(float, sys.argv[2:]))
for s, d in zip(segs[::2], segs[1::2]):
    pair = {'real': ('orig', 'audio_orig.wav'), 'anam': (FILE + '.frames', FILE[:-5] + '.decoded.wav')}
    files = {}
    for kind, (frames, wav) in pair.items():
        f = f'{name}_{int(s)}_{kind}.mp4'
        wav = os.path.join(run, wav)
        sound = ['-ss', str(s), '-t', str(d), '-i', wav] if os.path.exists(wav) else []  # clip 2 has no sound track
        subprocess.run([FF, '-y', '-hide_banner', '-loglevel', 'error', '-framerate', '25', '-start_number', str(int(s * 25)),
                        '-i', os.path.join(run, frames, '%05d.png'), *sound,
                        '-frames:v', str(int(d * 25)), '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
                        *(['-c:a', 'aac', '-b:a', '96k'] if sound else []), '-movflags', '+faststart', os.path.join(OUT, f)], check=True)
        files[kind] = f
    manifest = [m for m in manifest if m['id'] != f'{name}_{int(s)}']
    manifest.append({'id': f'{name}_{int(s)}', 'real': files['real'], 'anam': files['anam'], 'seconds': d,
                     'anam_kbps': round(anam_bytes * 8 / dur_all / 1000, 2), 'sound': bool(sound)})
    print('segment', s, d, files)
random.shuffle(manifest)
manifest.sort(key=lambda m: not m.get('sound', m['id'].startswith('me_')))  # rounds with sound first, shuffled within
json.dump(manifest, open(man_path, 'w'), indent=1)
