# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Do the events survive? (semantic correctness)
The finder that names events for the sender (anam.derive_events: head turns, nods, smiles, raised eyebrows) runs twice:
on the camera frames, and on the frames the decoder painted, which are read again from the pixels. An event is kept
if the other video has the same kind of event at the same time (0.4 s of tolerance).

usage (audio venv): python event_check.py runs/<name> [frames_dir]  -> runs/<name>/event_check.json"""
import json
import os
import sys

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

import anam
from expressions import HERE, NAMES
from lp import LivePortrait

SLACK = 0.4


def landmarker():
    model = os.path.join(HERE, 'models', 'face_landmarker.task')
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model), running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True, num_faces=1))


def read(folder, n, lp=None):
    """Expression scores of every frame and, with lp, the motion numbers."""
    lm, expr, vals = landmarker(), np.full((n, len(NAMES)), np.nan, np.float32), []
    for i in range(n):
        img = cv2.cvtColor(cv2.imread(os.path.join(folder, f'{i:05d}.png')), cv2.COLOR_BGR2RGB)
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=img), i * 40)
        if r.face_blendshapes:
            s = {b.category_name: b.score for b in r.face_blendshapes[0]}
            expr[i] = [np.mean([s[k] for k in ks]) for ks in NAMES.values()]
        if lp:
            vals.append(lp.extract(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA))[0])
    return expr, np.array(vals)


def pair(a, b):
    """Match events of the same kind that overlap in time; each is used once."""
    left, hits = list(b), []
    for e in a:
        near = [x for x in left if x['what'] == e['what'] and x['t0'] < e['t1'] + SLACK and x['t1'] > e['t0'] - SLACK]
        if near:
            best = min(near, key=lambda x: abs(x['t0'] - e['t0']))
            left.remove(best)
            hits.append((e, best))
    return hits, left


def main():
    run = sys.argv[1]
    gen = sys.argv[2] if len(sys.argv) > 2 else os.path.join(run, 'clip.anam.frames')
    motion = np.load(os.path.join(run, 'motion.npy'))
    n = len(motion)
    camera = anam.derive_events(motion, None, expr=read(os.path.join(run, 'orig'), n)[0])
    expr, vals = read(gen, n, LivePortrait())
    rebuilt = anam.derive_events(vals, None, expr=expr)
    hits, extra = pair(camera, rebuilt)
    late = [abs(b['t0'] - a['t0']) for a, b in hits]
    out = {'clip': os.path.basename(os.path.normpath(run)), 'frames': os.path.basename(gen), 'camera_events': len(camera), 'kept': len(hits),
           'missed': len(camera) - len(hits), 'invented': len(extra), 'start_error_s_median': round(float(np.median(late)), 2) if late else None,
           'camera': camera, 'rebuilt': rebuilt}
    json.dump(out, open(os.path.join(run, 'event_check.json'), 'w'), indent=1)
    print({k: v for k, v in out.items() if k not in ('camera', 'rebuilt')})
    print(' camera ', [(e['what'], e['t0'], e['t1']) for e in camera])
    print(' rebuilt', [(e['what'], e['t0'], e['t1']) for e in rebuilt])


if __name__ == '__main__':
    main()
