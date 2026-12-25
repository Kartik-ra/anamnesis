# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Copy the semantic-ladder videos of a run into the live app, with what each rung costs.
Rates are measured from the .anam's own chunk sizes (lzma/zlib compressed, as stored), averaged over the clip.
usage: python publish_ladder.py <run>[/file.anam]   -> live/public/ladder/{full,voice,words}.mp4 + manifest.json"""
import json
import os
import shutil
import sys

import anam

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'live', 'public', 'ladder')

run, FILE = os.path.split(sys.argv[1]) if sys.argv[1].endswith('.anam') else (sys.argv[1], 'clip.anam')
path = os.path.join(run, FILE)
a = anam.read(path)
m = a['META']
dur = m['frames'] / m['fps']
size = anam.chunk_sizes(path)  # bytes per chunk, header included; their sum is the file size (minus 5)
kb = lambda *tags: round(sum(size.get(t, 0) for t in tags) * 8 / dur / 1000, 2)
photo_kb = round(size.get('PHOT', 0) / 1000, 1)
SAMPLE = 2200  # words rung: 8 s of Mimi voice tokens (16 codebooks), sent once so the receiver can clone the voice
rungs = [
    {'rung': 'full', 'label': 'Everything: photo, motion, voice, words',
     'kbps': kb('META', 'PHOT', 'MOTN', 'VOIC', 'WORD', 'EVNT', 'HASH'),
     'sends': f'key photo ({photo_kb} kB once) + 69 motion numbers per frame + voice tokens + words + events',
     'makes': 'the face painted from the real motion; the voice from its tokens'},
    {'rung': 'voice', 'label': 'No motion: photo, voice, words',
     'kbps': kb('META', 'PHOT', 'VOIC', 'WORD', 'EVNT'),
     'sends': f'key photo ({photo_kb} kB once) + voice tokens + words + events',
     'makes': 'the face motion, invented from the voice (Ditto); the voice from its tokens'},
    {'rung': 'words', 'label': 'Words only: photo, transcript, AI-cloned voice (watermarked)',
     'kbps': round(kb('META', 'PHOT', 'WORD', 'EVNT') + SAMPLE * 8 / dur / 1000, 2), 'once_bytes': SAMPLE,
     'sends': f'key photo ({photo_kb} kB once) + 8 s voice sample (2.2 kB once) + words with their times + events',
     'makes': 'the voice, spoken from the words in a clone of the speaker\'s voice (Chatterbox, watermarked); '
              'the face motion, invented from that speech'},
]
for r in rungs:
    r['kbps_without_photo'] = round(r['kbps'] - (size.get('PHOT', 0) + r.get('once_bytes', 0)) * 8 / dur / 1000, 2)
    r['once'] = 'the one-time photo and voice sample' if r.get('once_bytes') else 'the one-time photo'
os.makedirs(OUT, exist_ok=True)
for r in rungs:
    src = os.path.join(run, f"ladder_{r['rung']}.mp4")
    r['file'] = f"{r['rung']}.mp4"
    shutil.copyfile(src, os.path.join(OUT, r['file']))
json.dump({'clip': os.path.basename(os.path.normpath(run)), 'seconds': round(dur, 2), 'chunk_bytes': size, 'rungs': rungs},
          open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1)
for r in rungs:
    print(f"{r['rung']:6s} {r['kbps']:5.2f} kb/s ({r['kbps_without_photo']:.2f} without the photo)  {r['sends']}")
