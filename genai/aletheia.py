# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Aletheia, the verifier: decides WHEN the receiver needs a new key photo, by checking itself.

One key photo cannot know that the hair got messed up, a jacket came off or the light changed.
So the encoder runs the decoder (analysis by synthesis) on 1 frame in `step`, exactly as the receiver
would see it, and compares the head region (face box widened for hair) of the generated frame with
the camera frame, both heavily blurred so that only appearance counts, not tiny misalignments.
When the error stays above a threshold for `hold` seconds while the face is clearly visible
(no hands over it), the most neutral visible frame of the next second becomes a new key photo.
A calm talk keeps 1 photo; a messy one gets a few. Each extra photo costs ~5 kB (AV1 still).

usage: python aletheia.py <run_dir> [threshold=25] [hold_s=1.0] [step=10]   -> run_dir/keys.json"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
det = cv2.FaceDetectorYN.create(os.path.join(HERE, 'models', 'face_detection_yunet_2023mar.onnx'), '', (512, 512), 0.5)


def landmarks(img):
    _, f = det.detect(img)
    if f is None:
        return None, 0.0
    f = f[np.argmax(f[:, 14])]
    return f[4:14].reshape(5, 2), float(f[14])


def head_box(lm, shape):
    """Face box from the eye/mouth landmarks, widened for hair and ears."""
    d = np.linalg.norm(lm[1] - lm[0])  # eye distance
    cx = lm[:, 0].mean()
    eye_y, mouth_y = lm[:2, 1].mean(), lm[3:, 1].mean()
    x0, x1 = int(cx - 1.5 * d), int(cx + 1.5 * d)
    y0, y1 = int(eye_y - 1.8 * d), int(mouth_y + 0.9 * d)
    return max(0, x0), max(0, y0), min(shape[1], x1), min(shape[0], y1)


def blur_small(img):
    return cv2.resize(cv2.GaussianBlur(img, (0, 0), 5), (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)


def error(cam, gen, lm):
    x0, y0, x1, y1 = head_box(lm, cam.shape)
    if x1 - x0 < 40 or y1 - y0 < 40:
        return 0.0
    return float(np.abs(blur_small(cam[y0:y1, x0:x1]) - blur_small(gen[y0:y1, x0:x1])).mean())


def surround(img, lm):
    """The frame with the head blanked out, blurred small: arms, hands, body, room."""
    x0, y0, x1, y1 = head_box(lm, img.shape)
    im = img.copy()
    im[y0:y1, x0:x1] = 128
    return blur_small(im)


def skin_outside_head(img, lm):
    """Share of the frame outside the head that has this person's skin colour (sampled from the face)."""
    x0, y0, x1, y1 = head_box(lm, img.shape)
    c = lm.mean(0).astype(int)
    fw = max(8, int(np.linalg.norm(lm[1] - lm[0])))
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).astype(np.float32)
    face = lab[max(0, c[1] - fw // 2):c[1] + fw // 2, max(0, c[0] - fw // 2):c[0] + fw // 2].reshape(-1, 3)
    mu, sd = face.mean(0), face.std(0) + 3
    m = (np.abs(lab[..., 1] - mu[1]) < 2 * sd[1]) & (np.abs(lab[..., 2] - mu[2]) < 2 * sd[2]) & (np.abs(lab[..., 0] - mu[0]) < 2.5 * sd[0])
    m[y0:y1, x0:x1] = False
    return float(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).mean())


def sharpness(img, lm):
    x0, y0, x1, y1 = head_box(lm, img.shape)
    return float(cv2.Laplacian(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())


_hands = None


def find_hands(img):
    """Landmarks of every hand in the picture."""
    global _hands
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    if _hands is None:
        _hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(HERE, 'models', 'hand_landmarker.task')),
            num_hands=2, min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.4))
    return _hands.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))).hand_landmarks


def hands_in(img):
    return len(find_hands(img))


def plan(run, vals, thr=25.0, hold=1.0, step=10, fps=25, log=print, min_gap=4.0):
    """vals: the motion values AS DECODED by the receiver. Returns key frames and the error trace."""
    from lp import LivePortrait
    import photo
    n = len(vals)
    cam = lambda i: cv2.imread(os.path.join(run, 'orig', f'{i:05d}.png'))
    lms = [landmarks(cam(i)) for i in range(n)]
    visible = np.array([s > 0.85 for _, s in lms])
    neutral = np.abs(vals[:, 6:]).sum(1) + 0.02 * np.abs(vals[:, 1]) + 0.02 * np.abs(vals[:, 0])

    def best_in(a, b, clean=None, limit=None):
        c = [i for i in range(a, min(b, n)) if visible[i]]
        if clean is not None:
            # A key photo is frozen into every frame that follows, so it must not contain hands or raised arms:
            # no hand found, no skin outside the head, and the body/room around the head as in the first key.
            c = [i for i in c if sharpness(cam(i), lms[i][0]) > 0.8 * sharp0  # not motion-blurred
                 and np.abs(surround(cam(i), lms[i][0]) - clean).mean() < limit
                 and skin_outside_head(cam(i), lms[i][0]) < 0.006 and hands_in(cam(i)) == 0]
        return min(c, key=lambda i: neutral[i]) if c else None

    lp = LivePortrait()

    def use(k):
        img = photo.decode_still(photo.encode_still(cam(k)))  # exactly what the receiver gets
        lp.set_source(cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (256, 256), interpolation=cv2.INTER_AREA))

    keys = [best_in(0, 3 * fps)]
    if keys[0] is None:
        raise SystemExit('no clearly visible face in the first 3 s, so there is nothing to use as the key photo')
    use(keys[0])
    clean = surround(cam(keys[0]), lms[keys[0]][0])
    # "sharp" means sharper than this clip's typical frame (camera focus and light differ per clip)
    sharp0 = float(np.median([sharpness(cam(i), lms[i][0]) for i in range(0, n, 5) if visible[i]]))
    trace, above, i = [], 0, keys[0] + step
    while i < n:
        if visible[i]:
            gen = cv2.cvtColor(lp.render(vals[i]), cv2.COLOR_RGB2BGR)
            e = error(cam(i), gen, lms[i][0])
            trace.append((i, round(e, 1)))
            above = above + 1 if e > thr else 0
            if above * step >= hold * fps and i < n - 2 * fps:  # a photo for the last 2 s is not worth its bytes
                k = best_in(i, min(i + 3 * fps, n - 2 * fps), clean, 25.0)
                if k is not None and k > keys[-1] + min_gap * fps:
                    keys.append(k)
                    use(k)
                    log(f'  new key photo at {k / fps:.1f} s (error {e:.0f} > {thr:.0f})')
                    above = 0
                    i = k
        i += step
    return keys, trace


if __name__ == '__main__':
    run = sys.argv[1]
    thr = float(sys.argv[2]) if len(sys.argv) > 2 else 25.0
    hold = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    import codec
    import motion_coder
    vals = codec.dequantize(motion_coder.quantize_track(np.load(os.path.join(run, 'motion.npy'))))  # dead band included
    keys, trace = plan(run, vals, thr, hold, step)
    print('key photos at', [round(k / 25, 1) for k in keys], 's')
    print('error trace:', ' '.join(str(int(e)) for _, e in trace))
    json.dump({'keys': keys, 'threshold': thr, 'hold_s': hold, 'step': step, 'trace': trace},
              open(os.path.join(run, 'keys.json'), 'w'))
