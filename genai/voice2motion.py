# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Voice -> face motion with Ditto (Ant Group, Apache-2.0): the receiver invents the face motion from the voice.

Ditto's motion model (LMDM, a diffusion transformer) was trained to produce motion in LivePortrait's own motion
space from HuBERT speech features. That is the same 69-number space Anamnesis sends in MOTN, so its output drops
straight into our decoder. Used for the low rungs of the semantic ladder: when no motion is sent, the receiver
generates it from the voice it already has (lips, jaw, head sway, blinks) around the key photo's own pose.

usage (audio venv): python voice2motion.py runs/<name> <voice.wav> <out.npy> [--steps 50] [--seed 0]
"""
import copy
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DITTO = os.path.join(HERE, '..', 'third_party', 'ditto')
sys.path.insert(0, DITTO)


def bin66_to_degree(x):
    x = np.asarray(x, np.float64).reshape(-1, 66)
    p = np.exp(x - x.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return (p * np.arange(66)).sum(1) * 3 - 97.5


def source_info(run):
    """LivePortrait motion of the key photo, as raw network outputs (the decoder computes these from PHOT too)."""
    import cv2
    import json
    from lp import LivePortrait, to_input
    keys = json.load(open(os.path.join(run, 'keys.json')))['keys'] if os.path.exists(os.path.join(run, 'keys.json')) else [0]
    img = cv2.cvtColor(cv2.imread(os.path.join(run, 'orig', f'{keys[0]:05d}.png')), cv2.COLOR_BGR2RGB)
    lp = LivePortrait()
    pitch, yaw, roll, t, exp, scale, kp = lp.motion.run(None, {'img': to_input(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA))})
    return {'pitch': pitch.reshape(1, 66), 'yaw': yaw.reshape(1, 66), 'roll': roll.reshape(1, 66), 't': t.reshape(1, 3),
            'exp': exp.reshape(1, 63), 'scale': scale.reshape(1, 1), 'kp': kp.reshape(1, 63)}


def main():
    run, wav_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    steps = int(sys.argv[sys.argv.index('--steps') + 1]) if '--steps' in sys.argv else 50
    seed = int(sys.argv[sys.argv.index('--seed') + 1]) if '--seed' in sys.argv else 0
    import librosa
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)
    from core.atomic_components.audio2motion import Audio2Motion
    from core.atomic_components.condition_handler import ConditionHandler
    from core.atomic_components.motion_stitch import _mix_s_d_info, _set_eye_blink_idx
    from core.atomic_components.wav2feat import Wav2Feat

    cfg = pickle.load(open(os.path.join(DITTO, 'checkpoints', 'ditto_cfg', 'v0.4_hubert_cfg_pytorch.pkl'), 'rb'))
    root = os.path.join(DITTO, 'checkpoints', 'ditto_pytorch')
    a2m = dict(cfg['audio2motion_cfg'])
    dk = cfg['default_kwargs']
    lmdm_cfg = {'model_path': os.path.join(root, a2m['model_path']), 'device': 'cpu', 'motion_feat_dim': a2m['motion_feat_dim'],
                'audio_feat_dim': a2m['audio_feat_dim'], 'seq_frames': a2m['seq_frames']}
    hub = dict(cfg['base_cfg']['hubert_cfg'], model_path=os.path.join(root, cfg['base_cfg']['hubert_cfg']['model_path']), device='cpu')
    t0 = time.time()
    w2f = Wav2Feat(hub, w2f_type='hubert')
    ch = ConditionHandler(use_emo=a2m['use_emo'], use_sc=a2m['use_sc'], use_eye_open=a2m['use_eye_open'],
                          use_eye_ball=a2m['use_eye_ball'], seq_frames=a2m['seq_frames'])
    ch.setup(None, dk['emo'], eye_f0_mode=dk['eye_f0_mode'], ch_info=dk['ch_info'])
    model = Audio2Motion(lmdm_cfg)
    model.lmdm.model.device = 'cpu'  # Ditto's module defaults to CUDA; this laptop has none
    model.setup(ch.x_s_info_0, overlap_v2=dk['overlap_v2'], fix_kp_cond=dk['fix_kp_cond'], fix_kp_cond_dim=dk['fix_kp_cond_dim'],
                sampling_timesteps=steps, online_mode=False, v_min_max_for_clip=dk['v_min_max_for_clip'], smo_k_d=dk['smo_k_d'])
    t_load = time.time() - t0

    audio, _ = librosa.load(wav_path, sr=16000)
    t0 = time.time()
    feat = w2f.wav2feat(audio)
    t_feat = time.time() - t0
    t0 = time.time()
    cond = ch(feat, 0)
    n, seq, valid = len(cond), model.seq_frames, model.valid_clip_len
    res, i = None, 0
    while i < n:
        c = cond[i:i + seq][None]
        if c.shape[1] < seq:
            c = np.concatenate([c, np.stack([c[:, -1]] * (seq - c.shape[1]), 1)], 1)
        res = model(c, res)
        i += valid
    res = model._smo(res[:, :n], 0, n)
    d_list = model.cvt_fmt(res)
    t_gen = time.time() - t0

    # put the generated motion around the key photo's own pose and expression (Ditto's "relative" mode)
    x_s = source_info(run)
    ref = dk['ch_info']['x_s_info_lst'][0]
    ratio = ref['scale'].item() / x_s['scale'].item()
    use_d = {k: (ratio if k in ('exp', 'pitch', 'yaw', 'roll') else 1) for k in ('exp', 'pitch', 'yaw', 'roll', 't')}
    eye, lip = [11, 13, 15, 16, 18], [6, 12, 14, 17, 19, 20]
    a1 = np.zeros((21, 3), np.float32); a1[lip] = 1
    a2 = np.zeros((21, 3), np.float32); a2[eye] = 1
    a1, a2 = a1.reshape(1, -1), a2.reshape(1, -1)
    fa1, fa2, fa3 = a1 * (1 - a2), (1 - a1) + a1 * a2, a2
    blink = dk.get('delta_eye_arr')
    blink_idx = _set_eye_blink_idx(n, len(blink), dk.get('delta_eye_open_n', 0)) if blink is not None else None
    d0 = copy.deepcopy(d_list[0])
    out = np.zeros((n, 69), np.float32)
    for f, d in enumerate(d_list):
        m = _mix_s_d_info(x_s, copy.deepcopy(d), use_d, d0)
        de = blink[blink_idx[f % len(blink_idx)]][None] if blink is not None else 0
        m['exp'] = m['exp'] * fa1 + x_s['exp'] * fa2 + de * fa3  # lips from the voice, eyes blink, rest from the photo
        out[f, 0] = bin66_to_degree(m['pitch'])[0] + dk['overall_ctrl_info'].get('delta_pitch', 0)
        out[f, 1] = bin66_to_degree(m['yaw'])[0]
        out[f, 2] = bin66_to_degree(m['roll'])[0]
        out[f, 3:5] = np.asarray(m['t']).reshape(-1)[:2]
        out[f, 5] = np.asarray(m['scale']).reshape(-1)[0]
        out[f, 6:] = np.asarray(m['exp']).reshape(-1)
    np.save(out_path, out)
    sec = len(audio) / 16000
    print(f'{n} frames of motion from {sec:.1f} s of voice: load {t_load:.1f} s, HuBERT {t_feat:.1f} s, '
          f'diffusion ({steps} steps) {t_gen:.1f} s  -> {out_path}')


if __name__ == '__main__':
    main()
