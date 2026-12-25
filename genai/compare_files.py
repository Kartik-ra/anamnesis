# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Score several .anam files of the same clip on the same frames, so a codec change is judged on what the viewer sees.
usage (audio venv): python compare_files.py <run_dir> <step> <out.json> <name=file.anam[:folder of frames already painted]> ...
Paints every `step`-th frame of each file and compares it with the camera frame: LPIPS and DISTS (lower is better), PSNR,
face identity, and the head pose and expressions read back from the painted face."""
import json
import os
import sys

import cv2
import numpy as np

import anam
import photo
from bench_public import Metrics
from lp import LivePortrait


def main():
    run, step, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    lp, met = LivePortrait(), Metrics()
    sent = np.load(os.path.join(run, 'motion.npy'))
    idx = np.arange(step // 2, len(sent), step)
    ref = np.array([cv2.imread(os.path.join(run, 'orig', f'{i:05d}.png')) for i in idx])
    res = {'clip': os.path.basename(os.path.normpath(run)), 'frames_scored': len(idx), 'files': {}}
    for spec in sys.argv[4:]:
        name, _, rest = spec.partition('=')
        path, _, cache = rest.partition(':')
        a = anam.read(os.path.join(run, path))
        if cache:
            got = [cv2.imread(os.path.join(run, cache, f'{i:05d}.png')) for i in idx]
        else:
            assert len(a['PHOT']) == 1, 'clips with several key photos: decode the file first and pass its frames'
            img = cv2.cvtColor(photo.decode_still(a['PHOT'][0][1]), cv2.COLOR_BGR2RGB)
            lp.set_source(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA))
            v = anam.motion_values(a)
            got = [cv2.cvtColor(lp.render(v[i]), cv2.COLOR_RGB2BGR) for i in idx]
        back = np.array([lp.extract(cv2.resize(cv2.cvtColor(g, cv2.COLOR_BGR2RGB), (256, 256), interpolation=cv2.INTER_AREA))[0]
                         for g in got])
        size, dur = os.path.getsize(os.path.join(run, path)), a['META']['frames'] / a['META']['fps']
        r = {'bytes': size, 'kbps': size * 8 / dur / 1000, **met(ref, np.array(got), 1),
             'pose_error_deg_median': float(np.median(np.abs(back[:, :3] - sent[idx, :3]))),
             'expression_correlation': float(np.corrcoef(back[:, 6:].ravel(), sent[idx, 6:].ravel())[0, 1])}
        res['files'][name] = {k: round(x, 4) if isinstance(x, float) else x for k, x in r.items()}
        print(name, res['files'][name], flush=True)
        json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
