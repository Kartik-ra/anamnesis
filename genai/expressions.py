# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Facial expression scores on the sender's frames, for the EVNT layer (encoder side only).
MediaPipe Face Landmarker gives 52 ARKit-style blendshape scores (FACS-like action units) per frame.
We keep four that people name when they describe a face: smile, eyebrows raised, eyes closed, mouth open.
usage (audio venv): python expressions.py runs/<name>  -> runs/<name>/expressions.npy (T x 4) + .json (names)"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {'smile': ['mouthSmileLeft', 'mouthSmileRight'], 'brows_up': ['browInnerUp', 'browOuterUpLeft', 'browOuterUpRight'],
         'eyes_closed': ['eyeBlinkLeft', 'eyeBlinkRight'], 'mouth_open': ['jawOpen']}


def main():
    run = sys.argv[1]
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=os.path.join(HERE, 'models', 'face_landmarker.task')),
                                        running_mode=vision.RunningMode.VIDEO, output_face_blendshapes=True, num_faces=1)
    lm = vision.FaceLandmarker.create_from_options(opts)
    files = sorted(os.listdir(os.path.join(run, 'orig')))
    out = np.full((len(files), len(NAMES)), np.nan, np.float32)
    for i, f in enumerate(files):
        img = cv2.cvtColor(cv2.imread(os.path.join(run, 'orig', f)), cv2.COLOR_BGR2RGB)
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=img), int(i * 40))
        if r.face_blendshapes:
            s = {b.category_name: b.score for b in r.face_blendshapes[0]}
            out[i] = [np.mean([s[n] for n in ns]) for ns in NAMES.values()]
    np.save(os.path.join(run, 'expressions.npy'), out)
    json.dump(list(NAMES), open(os.path.join(run, 'expressions.json'), 'w'))
    ok = ~np.isnan(out[:, 0])
    print(f'{ok.mean():.0%} of frames with a face;', {k: round(float(np.nanpercentile(out[:, j], 95)), 2) for j, k in enumerate(NAMES)})


if __name__ == '__main__':
    main()
