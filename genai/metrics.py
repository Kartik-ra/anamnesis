# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Evaluation, following the competition's framework (section 12 and 14 of the problem statement).

  representation  bytes per layer, kb/s, compression ratio against the camera file
  identity        SFace face-recognition similarity: generated frame vs the real frame at that moment
                  (same person = high); frames below 0.36 (OpenCV's own same-person threshold) are
                  counted as identity glitches
  motion truth    re-read head pose and expression FROM THE GENERATED FRAMES and compare with what the
                  sender actually did: does the painted face really nod, turn and talk like the person?
  continuity      flicker: how much more the generated video changes frame-to-frame than the real one;
                  a jump is a frame whose change is > 4x the clip's typical change and not in the original
  lip sync        mouth opening (re-read from generated frames) vs the loudness of the decoded voice;
                  the delay with the best match, in ms (0 = in sync; people notice beyond ~45 ms early / 125 ms late)
  speech          word error of the decoded voice heard by Whisper, against a hand-typed reference if there is one
                  and against the original transcript (from audio.py)

usage (audio venv): python metrics.py <run_dir> [frames_dir]   -> run_dir/metrics.json
  (frames_dir other than clip.anam.frames -> run_dir/metrics_<frames_dir name>.json, e.g. to score AV1's frames)"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, 'models')


def main():
    run = sys.argv[1]
    gdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(run, 'clip.anam.frames')
    import anam
    a = anam.read(os.path.join(run, 'clip.anam'))
    meta = a['META']
    n, fps = meta['frames'], meta['fps']
    dur = n / fps
    vals = anam.motion_values(a)
    out = {'clip_seconds': dur}

    # representation
    size = os.path.getsize(os.path.join(run, 'clip.anam'))
    out['anam_bytes'] = size
    out['anam_kbps'] = size * 8 / dur / 1000
    out['key_photos'] = len(a['PHOT'])

    det = cv2.FaceDetectorYN.create(os.path.join(M, 'face_detection_yunet_2023mar.onnx'), '', (512, 512), 0.6)
    rec = cv2.FaceRecognizerSF.create(os.path.join(M, 'face_recognition_sface_2021dec.onnx'), '')

    def emb(img):
        _, f = det.detect(img)
        if f is None:
            return None
        return rec.feature(rec.alignCrop(img, f[np.argmax(f[:, 14])]))

    from lp import LivePortrait
    lp = LivePortrait()
    ids, re_vals, d_gen, d_org = [], [], [], []
    prev_g = prev_o = None
    for i in range(n):
        g = cv2.imread(os.path.join(gdir, f'{i:05d}.png'))
        o = cv2.imread(os.path.join(run, 'orig', f'{i:05d}.png'))
        if i % 5 == 0:
            eg, eo = emb(g), emb(o)
            if eg is not None and eo is not None:
                ids.append(rec.match(eg, eo, cv2.FaceRecognizerSF_FR_COSINE))
        v, _ = lp.extract(cv2.resize(cv2.cvtColor(g, cv2.COLOR_BGR2RGB), (256, 256), interpolation=cv2.INTER_AREA))
        re_vals.append(v)
        sg, so = cv2.resize(g, (128, 128)).astype(np.float32), cv2.resize(o, (128, 128)).astype(np.float32)
        if prev_g is not None:
            d_gen.append(np.abs(sg - prev_g).mean())
            d_org.append(np.abs(so - prev_o).mean())
        prev_g, prev_o = sg, so
    re_vals = np.array(re_vals)
    ids = np.array(ids)
    out['identity_similarity_mean'] = float(ids.mean())
    out['identity_similarity_min'] = float(ids.min())
    out['identity_glitch_frames_pct'] = float((ids < 0.363).mean() * 100)

    # does the painted face do what the sender did? (sender truth = the values the sender measured)
    sender = np.load(os.path.join(run, 'motion.npy'))
    pose_err = np.abs(re_vals[:, :3] - sender[:, :3])
    out['pose_error_deg_median'] = [float(x) for x in np.median(pose_err, 0)]  # pitch, yaw, roll
    corr = lambda x, y: float(np.corrcoef(x, y)[0, 1])
    out['expression_correlation'] = corr(re_vals[:, 6:].reshape(-1), sender[:, 6:].reshape(-1))
    out['yaw_correlation'] = corr(re_vals[:, 1], sender[:, 1])
    out['pitch_correlation'] = corr(re_vals[:, 0], sender[:, 0])

    # continuity
    d_gen, d_org = np.array(d_gen), np.array(d_org)
    typical = np.median(d_gen) + 1e-6
    jumps = (d_gen > 4 * typical) & (d_gen > 2 * d_org + 2)
    out['flicker_ratio'] = float(d_gen.mean() / (d_org.mean() + 1e-6))
    out['jump_frames'] = int(jumps.sum())
    out['jump_times_s'] = [round((i + 1) / fps, 2) for i in np.nonzero(jumps)[0]]

    # lip sync: mouth opening of the GENERATED face vs loudness of the DECODED voice
    wav_path = os.path.join(run, 'clip.decoded.wav')
    if os.path.exists(wav_path):
        import soundfile as sf

        def envelope(path):
            wav, sr = sf.read(path, dtype='float32')
            hop = sr // fps
            return 20 * np.log10(np.array([np.sqrt((wav[i * hop:(i + 1) * hop] ** 2).mean() + 1e-12) for i in range(n)]))
        env = envelope(wav_path)
        env_o = envelope(os.path.join(run, 'audio_orig.wav'))
        speaking = env > env.max() - 30
        if speaking.sum() > fps:
            # Which number is "mouth open"? Chosen on the ORIGINAL only: the lip-keypoint coordinate
            # (LivePortrait lip keypoints 6,12,14,17,19,20) that best follows the original loudness.
            dims = [6 + 3 * k + c for k in (6, 12, 14, 17, 19, 20) for c in range(3)]
            d = max(dims, key=lambda d: abs(corr(sender[speaking, d], env_o[speaking])))
            sign = np.sign(corr(sender[speaking, d], env_o[speaking]))
            mouth = lambda v: sign * v[:, d]
            m = mouth(re_vals)
            best = max(range(-8, 9), key=lambda L: corr(np.roll(m, L)[speaking], env[speaking]))
            out['lipsync_offset_ms'] = best * 1000 / fps
            out['lipsync_correlation'] = corr(np.roll(m, best)[speaking], env[speaking])
            mo = mouth(sender)
            out['lipsync_correlation_original'] = corr(mo[speaking], env[speaking])
    ai = os.path.join(run, 'audio_info.json')
    if os.path.exists(ai):
        info = json.load(open(ai))
        for src, name in (('wer_decoded_vs_reference', 'speech_word_error'),  # against what was really said
                          ('wer_decoded', 'speech_word_error_vs_transcript')):
            if info.get(src) is not None:
                out[name] = info[src]
    # Scoring another decoder's frames (e.g. AV1's) must not overwrite the main result.
    default = os.path.normpath(gdir) == os.path.normpath(os.path.join(run, 'clip.anam.frames'))
    name = 'metrics.json' if default else f'metrics_{os.path.basename(os.path.normpath(gdir))}.json'
    out['frames_scored'] = os.path.basename(os.path.normpath(gdir))
    if not default:  # these describe the .anam and its voice, not the other decoder's frames
        for k in ('anam_bytes', 'anam_kbps', 'key_photos', 'speech_word_error', 'lipsync_offset_ms', 'lipsync_correlation'):
            out.pop(k, None)
    json.dump(out, open(os.path.join(run, name), 'w'), indent=1)
    for k, v in out.items():
        print(f'{k:32s} {v}')


if __name__ == '__main__':
    main()
