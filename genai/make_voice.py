# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Voice A/B for the app: the original sound, Anamnesis's regenerated voice (Mimi tokens; 2.2 kb/s at 16 codebooks),
and Opus - the codec inside WhatsApp, Zoom and WebRTC calls - at 6 kb/s, its lowest setting (about 2.7x the bits).
usage: python make_voice.py <run_dir> [start_s] [len_s]   -> live/public/voice/<run>_{orig,anam,opus6}.m4a + manifest"""
import json
import os
import subprocess
import sys

import imageio_ffmpeg

FF = imageio_ffmpeg.get_ffmpeg_exe()
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'live', 'public', 'voice')
os.makedirs(OUT, exist_ok=True)
run = sys.argv[1]
name = os.path.basename(os.path.normpath(run))
ss = sys.argv[2] if len(sys.argv) > 2 else '0'
t = sys.argv[3] if len(sys.argv) > 3 else '20'
cut = ['-ss', ss, '-t', t]
deliver = ['-c:a', 'aac', '-b:a', '160k', '-ar', '48000']  # transparent delivery, so only the codec under test is heard
run_ff = lambda args: subprocess.run([FF, '-y', '-hide_banner', '-loglevel', 'error'] + args, check=True)
run_ff(cut + ['-i', os.path.join(run, 'audio_orig.wav')] + deliver + [os.path.join(OUT, f'{name}_orig.m4a')])
run_ff(cut + ['-i', os.path.join(run, 'clip.decoded.wav')] + deliver + [os.path.join(OUT, f'{name}_anam.m4a')])
opus = os.path.join(run, 'opus6.ogg')
run_ff(cut + ['-i', os.path.join(run, 'audio_orig.wav'), '-c:a', 'libopus', '-b:a', '6k', '-application', 'voip', opus])
opus_bps = os.path.getsize(opus) * 8 / float(t)
run_ff(['-i', opus] + deliver + [os.path.join(OUT, f'{name}_opus6.m4a')])
voice_bps = json.load(open(os.path.join(run, 'audio_info.json')))['bps']
man = os.path.join(OUT, 'manifest.json')
m = [x for x in (json.load(open(man)) if os.path.exists(man) else []) if x['id'] != name]
m.append({'id': name, 'orig': f'{name}_orig.m4a', 'anam': f'{name}_anam.m4a', 'opus': f'{name}_opus6.m4a',
          'anam_kbps': round(voice_bps / 1000, 2), 'opus_kbps': round(opus_bps / 1000, 1)})
json.dump(m, open(man, 'w'), indent=1)
print(m[-1])
